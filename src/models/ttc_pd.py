"""Through-The-Cycle (TTC) PD scorecard modeling and long-run calibration."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "credit_score",
    "dti_ratio",
    "ltv",
    "prior_delinquencies",
    "original_term_months",
    "group_lending_flag",
    "business_cycle_count",
]

CATEGORICAL_FEATURES = [
    "collateral_type",
    "income_tier",
    "facility_type",
]


def _prepare_feature_frame(df: pd.DataFrame, point: str = "origination") -> pd.DataFrame:
    """Build canonical feature frame for either origination or current reporting point."""
    suffix = "origination" if point == "origination" else "current"
    out = pd.DataFrame(
        {
            "credit_score": df[f"credit_score_{suffix}"].astype(float),
            "dti_ratio": df["dti_ratio"].astype(float),
            "ltv": df[f"ltv_{suffix}"].astype(float),
            "prior_delinquencies": df[f"prior_delinquencies_{suffix}"].astype(float),
            "original_term_months": df["original_term_months"].astype(float),
            "group_lending_flag": df["group_lending_flag"].astype(float),
            "business_cycle_count": df["business_cycle_count"].astype(float),
            "collateral_type": df["collateral_type"].astype(str),
            "income_tier": df["income_tier"].astype(str),
            "facility_type": df["facility_type"].astype(str),
        },
        index=df.index,
    )
    return out


def _compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov discriminatory statistic between defaults and non-defaults."""
    order = np.argsort(y_prob)
    y_sorted = y_true[order]
    n_pos = max(1, int(y_sorted.sum()))
    n_neg = max(1, int((1 - y_sorted).sum()))
    cdf_pos = np.cumsum(y_sorted) / n_pos
    cdf_neg = np.cumsum(1 - y_sorted) / n_neg
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


@dataclass
class ProductTTCPDModel:
    """Calibrated logistic TTC PD model for a single retail product line."""

    product_line: str
    pipeline: Pipeline
    calibration_shift: float
    long_run_anchor_pd: float
    metrics: dict[str, Any]

    def predict_ttc_pd(self, df: pd.DataFrame, point: str = "current") -> np.ndarray:
        """Predict long-run calibrated 12-month TTC PD at origination or reporting date."""
        features = _prepare_feature_frame(df, point=point)
        raw_prob = np.clip(self.pipeline.predict_proba(features)[:, 1], 1e-6, 1.0 - 1e-6)
        calibrated = expit(logit(raw_prob) + self.calibration_shift)
        return np.clip(calibrated, 0.0005, 0.9995)


class TTCPDModelSuite:
    """Trains, calibrates, and scores TTC PD models across all retail product lines."""

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        self.models: dict[str, ProductTTCPDModel] = {}

    def fit(
        self,
        historical_loans: pd.DataFrame,
        historical_macro: pd.DataFrame,
    ) -> dict[str, dict[str, Any]]:
        """Fit a logistic TTC PD scorecard per product line and anchor to long-run DR."""
        summary_metrics: dict[str, dict[str, Any]] = {}

        for prod, prod_df in historical_loans.groupby("product_line"):
            X = _prepare_feature_frame(prod_df, point="origination")
            y = prod_df["default_12m"].astype(int).to_numpy()

            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=0.25,
                random_state=self.random_seed,
                stratify=y,
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), NUMERIC_FEATURES),
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        CATEGORICAL_FEATURES,
                    ),
                ]
            )
            lr_params = inspect.signature(LogisticRegression.__init__).parameters
            lr_kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": self.random_seed}
            if "alpha" in lr_params:
                lr_kwargs["alpha"] = 1.0 / 1.5
            else:
                lr_kwargs["C"] = 1.5
            clf = Pipeline(
                steps=[
                    ("prep", preprocessor),
                    ("logreg", LogisticRegression(**lr_kwargs)),
                ]
            )
            clf.fit(X_train, y_train)

            val_prob = np.clip(clf.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
            auc = float(roc_auc_score(y_val, val_prob))
            gini = 2.0 * auc - 1.0
            ks = _compute_ks_statistic(y_val, val_prob)
            brier = float(brier_score_loss(y_val, val_prob))

            # Calibrate intercept shift so mean portfolio PD matches long-run historical annual DR
            long_run_anchor = float(historical_macro[f"dr_annual_{prod}"].mean())
            full_raw = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
            full_logits = logit(full_raw)

            def _objective(delta: float) -> float:
                return float(np.mean(expit(full_logits + delta)) - long_run_anchor)

            cal_shift = float(brentq(_objective, -8.0, 8.0))
            calibrated_all = np.clip(expit(full_logits + cal_shift), 0.0005, 0.9995)

            grade_df = pd.DataFrame(
                {
                    "rating_grade": prod_df["rating_grade_origination"].to_numpy(),
                    "ttc_pd": calibrated_all,
                    "observed_default": y,
                }
            )
            grade_table = (
                grade_df.groupby("rating_grade", as_index=False)
                .agg(
                    count=("ttc_pd", "size"),
                    mean_ttc_pd=("ttc_pd", "mean"),
                    observed_dr=("observed_default", "mean"),
                )
                .sort_values("rating_grade")
            )

            metrics = {
                "product_line": prod,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "val_auc": round(auc, 4),
                "val_gini": round(gini, 4),
                "val_ks": round(ks, 4),
                "val_brier": round(brier, 5),
                "sample_default_rate": round(float(y.mean()), 5),
                "long_run_anchor_pd": round(long_run_anchor, 5),
                "calibration_shift_logit": round(cal_shift, 4),
                "grade_summary": grade_table.to_dict(orient="records"),
            }
            self.models[prod] = ProductTTCPDModel(
                product_line=prod,
                pipeline=clf,
                calibration_shift=cal_shift,
                long_run_anchor_pd=long_run_anchor,
                metrics=metrics,
            )
            summary_metrics[prod] = metrics

        return summary_metrics

    def score_portfolio(self, portfolio_df: pd.DataFrame) -> pd.DataFrame:
        """Score reporting portfolio for both Origination and Current Reporting TTC PD."""
        scored = portfolio_df.copy()
        ttc_orig = np.zeros(len(scored), dtype=float)
        ttc_curr = np.zeros(len(scored), dtype=float)

        for prod, model in self.models.items():
            mask = scored["product_line"] == prod
            if mask.any():
                sub = scored.loc[mask]
                ttc_orig[mask] = model.predict_ttc_pd(sub, point="origination")
                ttc_curr[mask] = model.predict_ttc_pd(sub, point="current")

        scored["ttc_pd_origination"] = np.round(ttc_orig, 6)
        scored["ttc_pd_current"] = np.round(ttc_curr, 6)
        return scored
