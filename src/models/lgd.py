"""Product-specific Loss Given Default (LGD) modeling with macro cyclicality and collateral haircuts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_product_lgd_curves(
    sub_df: pd.DataFrame,
    product_line: str,
    z_quarters: np.ndarray,
    ead_matrix: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """
    Compute monthly scenario LGD matrix (n_loans x max_months) for one product line and scenario.
    z_quarters has length >= ceil(max_months / 3).
    """
    prod_cfg = config["product_lines"][product_line]
    lgd_cfg = prod_cfg["lgd_params"]
    n_loans, max_months = ead_matrix.shape

    z_monthly = np.repeat(z_quarters, 3)[:max_months]  # shape (max_months,)
    eir_annual = sub_df["eir_annual"].to_numpy(dtype=float)[:, None]
    lag_years = float(lgd_cfg["recovery_lag_years"])
    df_lag = np.power(1.0 + eir_annual, -lag_years)  # shape (n_loans, 1)
    lgd_floor = float(lgd_cfg["lgd_floor"])

    if product_line == "security_based_lending":
        haircut_map = prod_cfg["collateral_haircuts"]
        haircuts = np.array(
            [float(haircut_map.get(c, 0.20)) for c in sub_df["collateral_type"]],
            dtype=float,
        )[:, None]
        coll_0 = sub_df["collateral_value_current"].to_numpy(dtype=float)[:, None]
        beta_coll = float(lgd_cfg["collateral_macro_beta"])
        liq_cost = float(lgd_cfg["liquidation_cost_rate"])
        unsec_rec = float(lgd_cfg["unsecured_residual_recovery"])

        # Collateral market value evolves with systematic factor Z (negative Z => collateral haircut/drop)
        coll_value_path = coll_0 * np.exp(beta_coll * z_monthly[None, :])
        net_coll_realizable = np.maximum(0.0, coll_value_path * (1.0 - haircuts - liq_cost))

        ead_safe = np.maximum(ead_matrix, 1.0)
        secured_cov = np.minimum(1.0, net_coll_realizable / ead_safe)
        residual_unsec = np.maximum(0.0, 1.0 - secured_cov)
        total_recovery_pv = (secured_cov + residual_unsec * unsec_rec) * df_lag
        lgd_mat = np.clip(1.0 - total_recovery_pv, lgd_floor, 0.98)
        return np.where(ead_matrix > 0.0, lgd_mat, 0.0)

    # Microfinance & Consumer Finance: Cure-rate + non-cure recovery with Frye-Jacobs macro sensitivity
    base_cure = float(lgd_cfg["base_cure_rate"])
    base_rec = float(lgd_cfg["base_recovery_rate"])
    workout_cost = float(lgd_cfg["workout_cost_rate"])
    beta_fj = float(lgd_cfg["frye_jacobs_beta"])

    if product_line == "microfinance":
        grp = sub_df["group_lending_flag"].to_numpy(dtype=float)
        cycles = sub_df["business_cycle_count"].to_numpy(dtype=float)
        loan_cure = np.clip(base_cure + 0.06 * grp + 0.015 * (cycles - 1.0), 0.05, 0.55)[:, None]
        loan_rec = np.clip(base_rec + 0.05 * grp + 0.012 * (cycles - 1.0), 0.10, 0.70)[:, None]
    else:  # consumer_finance
        coll_types = sub_df["collateral_type"].astype(str).to_numpy()
        ltv_curr = sub_df["ltv_current"].to_numpy(dtype=float)
        scores = sub_df["credit_score_current"].to_numpy(dtype=float)
        is_auto = (coll_types == "auto_durable_goods").astype(float)
        loan_cure = np.clip(base_cure + 0.00025 * (scores - 650.0), 0.05, 0.50)[:, None]
        auto_rec = np.clip(0.72 - 0.28 * ltv_curr, 0.25, 0.75)
        loan_rec = np.where(
            is_auto > 0.5,
            auto_rec,
            np.clip(base_rec + 0.0002 * (scores - 650.0), 0.15, 0.65),
        )[:, None]

    # Macro-conditioned cure and recovery via probit shift
    cure_path = norm.cdf(norm.ppf(np.clip(loan_cure, 0.01, 0.99)) + beta_fj * z_monthly[None, :])
    rec_path = norm.cdf(norm.ppf(np.clip(loan_rec, 0.01, 0.99)) + 0.85 * beta_fj * z_monthly[None, :])

    loss_on_non_cure = np.clip(1.0 - rec_path * df_lag + workout_cost, 0.05, 1.0)
    lgd_mat = np.clip((1.0 - cure_path) * loss_on_non_cure, lgd_floor, 0.98)
    return np.where(ead_matrix > 0.0, lgd_mat, 0.0)


def compute_ttc_and_downturn_lgd(
    portfolio_df: pd.DataFrame,
    ead_12m_or_current: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute long-run neutral LGD (Z=0) and Basel Downturn LGD (Z=-2.33) per loan."""
    ttc_lgd = np.zeros(len(portfolio_df), dtype=float)
    downturn_lgd = np.zeros(len(portfolio_df), dtype=float)

    for prod in config["product_lines"]:
        mask = (portfolio_df["product_line"] == prod).to_numpy()
        if not np.any(mask):
            continue
        sub = portfolio_df.loc[mask]
        ead_col = ead_12m_or_current[mask, None]
        ttc_lgd[mask] = compute_product_lgd_curves(sub, prod, np.array([0.0]), ead_col, config)[:, 0]
        downturn_lgd[mask] = compute_product_lgd_curves(sub, prod, np.array([-2.3263]), ead_col, config)[:, 0]

    return ttc_lgd, downturn_lgd
