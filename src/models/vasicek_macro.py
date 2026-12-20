"""Vasicek Single-Factor (ASRF) macroeconomic model and PIT PD term-structure generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.stattools import durbin_watson


def basel_irb_retail_correlation(pd_val: np.ndarray | float, mode: str) -> np.ndarray | float:
    """Compute Basel II/III IRB retail asset correlation (bcbs128 paragraphs 328-330)."""
    pd_clipped = np.clip(pd_val, 0.0003, 0.999)
    if mode == "qrre":
        return np.full_like(pd_clipped, 0.04, dtype=float) if isinstance(pd_val, np.ndarray) else 0.04
    if mode == "residential_mortgage":
        return np.full_like(pd_clipped, 0.15, dtype=float) if isinstance(pd_val, np.ndarray) else 0.15
    # Other retail curve: 0.03 * w + 0.16 * (1 - w)
    w = (1.0 - np.exp(-35.0 * pd_clipped)) / (1.0 - np.exp(-35.0))
    return 0.03 * w + 0.16 * (1.0 - w)


def vasicek_conditional_pd(
    ttc_pd: np.ndarray | float,
    rho: float,
    z_factor: np.ndarray | float,
) -> np.ndarray | float:
    """Map TTC PD to conditional PIT PD under Vasicek single-factor systematic shock Z."""
    pd_safe = np.clip(ttc_pd, 1e-6, 1.0 - 1e-6)
    rho_safe = float(np.clip(rho, 0.005, 0.50))
    arg = (norm.ppf(pd_safe) - np.sqrt(rho_safe) * z_factor) / np.sqrt(1.0 - rho_safe)
    return np.clip(norm.cdf(arg), 1e-6, 0.9999)


def extract_vasicek_z_factor(
    observed_dr: np.ndarray,
    long_run_pd: float,
    rho: float,
) -> np.ndarray:
    """Invert Vasicek formula to extract systematic credit factor Z_t from historical DR_t."""
    dr_safe = np.clip(observed_dr, 1e-5, 0.999)
    pd_safe = float(np.clip(long_run_pd, 1e-5, 0.999))
    rho_safe = float(np.clip(rho, 0.005, 0.50))
    return (norm.ppf(pd_safe) - np.sqrt(1.0 - rho_safe) * norm.ppf(dr_safe)) / np.sqrt(rho_safe)


def estimate_vasicek_rho_mle(observed_dr: np.ndarray) -> float:
    """Estimate Vasicek asset correlation rho via exact Gaussian-probit MLE."""
    y = norm.ppf(np.clip(observed_dr, 1e-5, 0.999))
    var_y = float(np.var(y, ddof=1))
    rho_hat = var_y / (1.0 + var_y)
    return float(np.clip(rho_hat, 0.015, 0.35))


@dataclass
class ProductVasicekMacroModel:
    """Calibrated Vasicek ASRF + OLS macroeconomic satellite model for one product line."""

    product_line: str
    macro_features: list[str]
    rho_empirical: float
    rho_basel_benchmark: float
    long_run_pd_quarterly: float
    long_run_pd_annual: float
    feature_means: pd.Series
    feature_stds: pd.Series
    ols_result: Any
    z_history: pd.DataFrame
    diagnostics: dict[str, Any]

    def predict_z(self, macro_df: pd.DataFrame) -> np.ndarray:
        """Predict systematic credit risk factor Z_{t,s} from macroeconomic variables."""
        X_std = (macro_df[self.macro_features] - self.feature_means) / self.feature_stds
        X_design = sm.add_constant(X_std, has_constant="add")
        return self.ols_result.predict(X_design).to_numpy(dtype=float)


class VasicekMacroSuite:
    """Fits Vasicek ASRF & macro satellite models and generates multi-scenario PIT PD curves."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.models: dict[str, ProductVasicekMacroModel] = {}

    def fit(self, historical_macro: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Estimate rho, extract Z_t, and fit macro satellite regression per product line."""
        diagnostics_all: dict[str, dict[str, Any]] = {}

        for prod, prod_cfg in self.config["product_lines"].items():
            dr_q = historical_macro[f"dr_q_{prod}"].to_numpy(dtype=float)
            dr_ann = historical_macro[f"dr_annual_{prod}"].to_numpy(dtype=float)

            long_run_q = float(np.mean(dr_q))
            long_run_ann = float(np.mean(dr_ann))

            rho_emp = estimate_vasicek_rho_mle(dr_q)
            rho_basel = float(basel_irb_retail_correlation(long_run_ann, prod_cfg["basel_irb_rho_mode"]))

            z_extracted = extract_vasicek_z_factor(dr_q, long_run_q, rho_emp)
            macro_cols = list(prod_cfg["macro_features"])

            X_raw = historical_macro[macro_cols].astype(float)
            means = X_raw.mean()
            stds = X_raw.std(ddof=0).replace(0.0, 1.0)
            X_std = (X_raw - means) / stds
            X_design = sm.add_constant(X_std, has_constant="add")

            ols_res = sm.OLS(z_extracted, X_design).fit()
            z_fitted = ols_res.predict(X_design).to_numpy(dtype=float)
            residuals = z_extracted - z_fitted
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            dw_stat = float(durbin_watson(residuals))

            z_hist_df = pd.DataFrame(
                {
                    "quarter": historical_macro["quarter"],
                    "product_line": prod,
                    "observed_dr_q": dr_q,
                    "observed_dr_annual": dr_ann,
                    "z_extracted": np.round(z_extracted, 5),
                    "z_fitted": np.round(z_fitted, 5),
                    "residual": np.round(residuals, 5),
                }
            )
            if f"true_z_{prod}" in historical_macro.columns:
                z_hist_df["true_z_dgp"] = historical_macro[f"true_z_{prod}"]

            coef_summary = {
                col: {
                    "std_coef": round(float(ols_res.params[col]), 4),
                    "p_value": round(float(ols_res.pvalues[col]), 5),
                }
                for col in ["const"] + macro_cols
            }

            diag = {
                "product_line": prod,
                "long_run_pd_annual": round(long_run_ann, 5),
                "long_run_pd_quarterly": round(long_run_q, 5),
                "rho_vasicek_mle": round(rho_emp, 5),
                "rho_basel_irb_benchmark": round(rho_basel, 5),
                "r_squared": round(float(ols_res.rsquared), 4),
                "adj_r_squared": round(float(ols_res.rsquared_adj), 4),
                "rmse_z": round(rmse, 4),
                "durbin_watson": round(dw_stat, 4),
                "coefficients": coef_summary,
            }

            self.models[prod] = ProductVasicekMacroModel(
                product_line=prod,
                macro_features=macro_cols,
                rho_empirical=rho_emp,
                rho_basel_benchmark=rho_basel,
                long_run_pd_quarterly=long_run_q,
                long_run_pd_annual=long_run_ann,
                feature_means=means,
                feature_stds=stds,
                ols_result=ols_res,
                z_history=z_hist_df,
                diagnostics=diag,
            )
            diagnostics_all[prod] = diag

        return diagnostics_all

    def project_scenario_z(self, scenarios_df: pd.DataFrame) -> pd.DataFrame:
        """Project systematic factor Z_{p,q,s} across all forward quarters and scenarios."""
        rows = []
        for prod, model in self.models.items():
            sub = scenarios_df.copy()
            sub["product_line"] = prod
            sub["z_forecast"] = np.round(model.predict_z(sub), 6)
            sub["rho_used"] = round(model.rho_empirical, 6)
            rows.append(sub)
        return pd.concat(rows, ignore_index=True)

    def build_loan_monthly_hazards_and_12m_pit(
        self,
        portfolio_df: pd.DataFrame,
        z_forecasts_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
        """
        Compute loan-level origination & reporting 12m PIT PDs plus monthly conditional
        hazard matrices (n_loans x max_months) per (product_line, scenario).
        """
        max_months = int(self.config["project"]["max_projection_months"])
        n_quarters_needed = int(np.ceil(max_months / 3.0))
        scenarios_meta = self.config["scenarios"]

        scored = portfolio_df.copy()
        pit_12m_reporting_weighted = np.zeros(len(scored), dtype=float)
        pit_12m_origination = np.zeros(len(scored), dtype=float)
        pit_12m_by_scen: dict[str, np.ndarray] = {s: np.zeros(len(scored), dtype=float) for s in scenarios_meta}

        hazard_cube: dict[tuple[str, str], np.ndarray] = {}

        for prod, model in self.models.items():
            mask = (scored["product_line"] == prod).to_numpy()
            if not np.any(mask):
                continue

            sub = scored.loc[mask]
            ttc_curr_ann = sub["ttc_pd_current"].to_numpy(dtype=float)
            ttc_orig_ann = sub["ttc_pd_origination"].to_numpy(dtype=float)

            ttc_curr_q = 1.0 - np.power(1.0 - ttc_curr_ann, 0.25)
            ttc_orig_q = 1.0 - np.power(1.0 - ttc_orig_ann, 0.25)

            # Origination expected 12m PIT PD evaluated at cycle-neutral baseline (Z=0.0)
            # so SICR measures borrower deterioration against origination expectations
            pit_orig_q = vasicek_conditional_pd(ttc_orig_q, model.rho_empirical, 0.0)
            pit_12m_origination[mask] = 1.0 - np.power(1.0 - pit_orig_q, 4.0)

            prod_z_df = z_forecasts_df[z_forecasts_df["product_line"] == prod]
            weighted_12m_prod = np.zeros(len(sub), dtype=float)

            for scen, scen_cfg in scenarios_meta.items():
                weight = float(scen_cfg["weight"])
                z_q_seq = (
                    prod_z_df[prod_z_df["scenario"] == scen]
                    .sort_values("forecast_quarter_idx")["z_forecast"]
                    .to_numpy(dtype=float)
                )
                if len(z_q_seq) < n_quarters_needed:
                    pad_val = z_q_seq[-1] if len(z_q_seq) > 0 else 0.0
                    z_q_seq = np.pad(z_q_seq, (0, n_quarters_needed - len(z_q_seq)), constant_values=pad_val)
                z_q_seq = z_q_seq[:n_quarters_needed]

                # Conditional quarterly PIT PD matrix: shape (n_sub, n_quarters_needed)
                pit_q_mat = vasicek_conditional_pd(
                    ttc_curr_q[:, None],
                    model.rho_empirical,
                    z_q_seq[None, :],
                )
                # First 4 quarters yield exact 12-month scenario PIT PD
                pit_12m_s = 1.0 - np.prod(1.0 - pit_q_mat[:, :4], axis=1)
                pit_12m_by_scen[scen][mask] = pit_12m_s
                weighted_12m_prod += weight * pit_12m_s

                # Expand quarterly PIT PD into monthly conditional hazards
                h_q = 1.0 - np.power(1.0 - pit_q_mat, 1.0 / 3.0)
                h_monthly = np.repeat(h_q, 3, axis=1)[:, :max_months]
                hazard_cube[(prod, scen)] = h_monthly

            pit_12m_reporting_weighted[mask] = weighted_12m_prod

        scored["pit_pd_12m_origination"] = np.round(np.clip(pit_12m_origination, 0.0005, 0.9999), 6)
        scored["pit_pd_12m_reporting_weighted"] = np.round(np.clip(pit_12m_reporting_weighted, 0.0005, 0.9999), 6)
        for scen in scenarios_meta:
            scored[f"pit_pd_12m_{scen}"] = np.round(np.clip(pit_12m_by_scen[scen], 0.0005, 0.9999), 6)

        return scored, hazard_cube
