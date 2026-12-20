"""IFRS 9 Staging (SICR), EIR discounting, and multi-scenario Expected Credit Loss (ECL) engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.ead import compute_product_ead_matrix
from src.models.lgd import compute_product_lgd_curves, compute_ttc_and_downturn_lgd


GRADE_RANK = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5, "R6": 6}


def classify_ifrs9_stages(
    portfolio_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Apply IFRS 9 Stage 1 / Stage 2 (SICR) / Stage 3 (Credit-Impaired) rules."""
    rules = config["sicr_rules"]
    dpd = portfolio_df["dpd"].to_numpy(dtype=int)
    default_flag = portfolio_df["default_flag"].to_numpy(dtype=int)
    watchlist = portfolio_df["watchlist_flag"].to_numpy(dtype=int)

    orig_rank = portfolio_df["rating_grade_origination"].map(GRADE_RANK).fillna(3).to_numpy(dtype=int)
    curr_rank = portfolio_df["rating_grade_current"].map(GRADE_RANK).fillna(3).to_numpy(dtype=int)
    notch_downgrade = curr_rank - orig_rank

    pd_orig = np.maximum(portfolio_df["pit_pd_12m_origination"].to_numpy(dtype=float), 1e-6)
    pd_curr = portfolio_df["pit_pd_12m_reporting_weighted"].to_numpy(dtype=float)
    pd_ratio = pd_curr / pd_orig
    pd_diff_bps = (pd_curr - pd_orig) * 10000.0

    is_stage3 = (dpd > int(rules["stage3_dpd_threshold"])) | (default_flag == 1)
    is_dpd_30 = dpd > int(rules["stage2_dpd_threshold"])
    is_pd_sicr = (pd_ratio >= float(rules["pd_relative_multiplier_threshold"])) & (
        pd_diff_bps >= float(rules["pd_absolute_increase_bps"])
    )
    is_downgrade = notch_downgrade >= int(rules["rating_notch_downgrade_threshold"])
    is_watchlist = watchlist == 1

    stage = np.ones(len(portfolio_df), dtype=int)
    stage[(~is_stage3) & (is_dpd_30 | is_pd_sicr | is_downgrade | is_watchlist)] = 2
    stage[is_stage3] = 3

    reason = np.full(len(portfolio_df), "Performing", dtype=object)
    reason[(stage == 2) & is_watchlist] = "Watchlist_Flag"
    reason[(stage == 2) & is_downgrade] = "Rating_Downgrade_2Plus"
    reason[(stage == 2) & is_pd_sicr] = "PD_Relative_Increase"
    reason[(stage == 2) & is_dpd_30] = "DPD_30Plus_Backstop"
    reason[stage == 3] = "Stage3_90Plus_DPD_or_Default"

    out = portfolio_df.copy()
    out["rating_notch_downgrade"] = notch_downgrade
    out["pd_sicr_ratio"] = np.round(pd_ratio, 3)
    out["pd_sicr_diff_bps"] = np.round(pd_diff_bps, 1)
    out["ifrs9_stage"] = stage
    out["sicr_trigger"] = reason
    return out


def run_ecl_engine(
    scored_portfolio: pd.DataFrame,
    z_forecasts_df: pd.DataFrame,
    hazard_cube: dict[tuple[str, str], np.ndarray],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compute loan-level scenario ECL and probability-weighted IFRS 9 ECL across all
    three product lines using Vasicek PIT PD hazards, macro-linked LGD, EAD paths,
    and Effective Interest Rate (EIR) monthly discounting.
    """
    max_months = int(config["project"]["max_projection_months"])
    n_quarters_needed = int(np.ceil(max_months / 3.0))
    scenarios_meta = config["scenarios"]

    df = classify_ifrs9_stages(scored_portfolio, config)
    n_total = len(df)

    ead_initial = np.zeros(n_total, dtype=float)
    ecl_12m_weighted = np.zeros(n_total, dtype=float)
    ecl_lifetime_weighted = np.zeros(n_total, dtype=float)
    ecl_ifrs9_weighted = np.zeros(n_total, dtype=float)
    ecl_by_scen = {s: np.zeros(n_total, dtype=float) for s in scenarios_meta}
    lgd_weighted_avg = np.zeros(n_total, dtype=float)
    lifetime_pd_weighted = np.zeros(n_total, dtype=float)

    month_idx = np.arange(1, max_months + 1, dtype=float)[None, :]  # (1, max_months)

    for prod in config["product_lines"]:
        mask = (df["product_line"] == prod).to_numpy()
        if not np.any(mask):
            continue

        sub = df.loc[mask]
        n_sub = len(sub)
        stages = sub["ifrs9_stage"].to_numpy(dtype=int)
        rem_term = np.clip(sub["remaining_term_months"].to_numpy(dtype=int), 1, max_months)

        # Monthly EAD schedule: shape (n_sub, max_months)
        ead_mat = compute_product_ead_matrix(sub, prod, config)
        ead_initial[mask] = ead_mat[:, 0]

        # EIR monthly discounting: DF_m = (1 + r_month)^(-m)
        eir_ann = sub["eir_annual"].to_numpy(dtype=float)[:, None]
        r_month = np.power(1.0 + eir_ann, 1.0 / 12.0) - 1.0
        df_mat = np.power(1.0 + r_month, -month_idx)

        # Remaining maturity masks
        col_indices = np.arange(1, max_months + 1)[None, :]
        mask_lifetime = (col_indices <= rem_term[:, None]).astype(float)
        mask_12m = (col_indices <= np.minimum(12, rem_term)[:, None]).astype(float)

        is_stage3 = (stages == 3)[:, None]
        is_stage1 = (stages == 1)[:, None]

        # For Stage 3 loans, default occurred at t=0: single recovery point at m=1 (DF=1.0)
        df_effective = np.where(is_stage3 & (col_indices == 1), 1.0, df_mat)

        prod_z_df = z_forecasts_df[z_forecasts_df["product_line"] == prod]
        sub_ecl_12m = np.zeros(n_sub, dtype=float)
        sub_ecl_lt = np.zeros(n_sub, dtype=float)
        sub_ecl_ifrs9 = np.zeros(n_sub, dtype=float)
        sub_lgd_w = np.zeros(n_sub, dtype=float)
        sub_lt_pd_w = np.zeros(n_sub, dtype=float)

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

            # Monthly hazards from Vasicek PIT PD
            h_mat = hazard_cube[(prod, scen)]
            # Cumulative survival S(m-1) = prod_{k < m} (1 - h_k)
            one_minus_h = np.clip(1.0 - h_mat, 1e-6, 1.0)
            cum_surv = np.cumprod(one_minus_h, axis=1)
            surv_prev = np.concatenate([np.ones((n_sub, 1)), cum_surv[:, :-1]], axis=1)
            mpd_mat = surv_prev * h_mat

            # Override MPD for Stage 3 defaulted accounts: MPD_1 = 1.0, MPD_{m>1} = 0.0
            mpd_stage3 = np.zeros_like(mpd_mat)
            mpd_stage3[:, 0] = 1.0
            mpd_effective = np.where(is_stage3, mpd_stage3, mpd_mat)

            # Macro-conditioned LGD curves
            lgd_mat = compute_product_lgd_curves(sub, prod, z_q_seq, ead_mat, config)

            # Cashflow loss matrix per period
            loss_cf = mpd_effective * lgd_mat * ead_mat * df_effective

            scen_ecl_12m = np.sum(loss_cf * np.where(is_stage3, 1.0, mask_12m), axis=1)
            scen_ecl_lt = np.sum(loss_cf * np.where(is_stage3, 1.0, mask_lifetime), axis=1)
            scen_ecl_ifrs9 = np.where(is_stage1[:, 0], scen_ecl_12m, scen_ecl_lt)

            ecl_by_scen[scen][mask] = np.round(scen_ecl_ifrs9, 2)
            sub_ecl_12m += weight * scen_ecl_12m
            sub_ecl_lt += weight * scen_ecl_lt
            sub_ecl_ifrs9 += weight * scen_ecl_ifrs9
            sub_lgd_w += weight * lgd_mat[:, 0]
            sub_lt_pd_w += weight * np.sum(mpd_effective * mask_lifetime, axis=1)

        ecl_12m_weighted[mask] = sub_ecl_12m
        ecl_lifetime_weighted[mask] = sub_ecl_lt
        ecl_ifrs9_weighted[mask] = sub_ecl_ifrs9
        lgd_weighted_avg[mask] = sub_lgd_w
        lifetime_pd_weighted[mask] = sub_lt_pd_w

    ttc_lgd, downturn_lgd = compute_ttc_and_downturn_lgd(df, ead_initial, config)

    df["ead_initial"] = np.round(ead_initial, 2)
    df["lgd_ttc"] = np.round(ttc_lgd, 4)
    df["lgd_downturn"] = np.round(downturn_lgd, 4)
    df["lgd_pit_weighted"] = np.round(lgd_weighted_avg, 4)
    df["pit_pd_lifetime_weighted"] = np.round(np.clip(lifetime_pd_weighted, 0.0005, 1.0), 6)
    df["ecl_12m_weighted"] = np.round(ecl_12m_weighted, 2)
    df["ecl_lifetime_weighted"] = np.round(ecl_lifetime_weighted, 2)
    df["ecl_ifrs9_weighted"] = np.round(ecl_ifrs9_weighted, 2)
    df["sicr_ecl_uplift"] = np.round(np.where(df["ifrs9_stage"] == 2, ecl_ifrs9_weighted - ecl_12m_weighted, 0.0), 2)
    for scen in scenarios_meta:
        df[f"ecl_{scen}"] = ecl_by_scen[scen]

    # Portfolio summary metrics
    total_drawn = float(df["drawn_amount"].sum())
    total_ead = float(df["ead_initial"].sum())
    total_ecl = float(df["ecl_ifrs9_weighted"].sum())

    by_product = (
        df.groupby("product_line", as_index=False)
        .agg(
            loan_count=("loan_id", "size"),
            drawn_balance=("drawn_amount", "sum"),
            ead_initial=("ead_initial", "sum"),
            mean_ttc_pd=("ttc_pd_current", "mean"),
            mean_pit_pd_12m=("pit_pd_12m_reporting_weighted", "mean"),
            mean_lgd_pit=("lgd_pit_weighted", "mean"),
            mean_eir=("eir_annual", "mean"),
            ecl_base=("ecl_base", "sum"),
            ecl_upside=("ecl_upside", "sum"),
            ecl_downside=("ecl_downside", "sum"),
            ecl_ifrs9_weighted=("ecl_ifrs9_weighted", "sum"),
            sicr_ecl_uplift=("sicr_ecl_uplift", "sum"),
        )
    )
    by_product["coverage_ratio_ead_pct"] = (by_product["ecl_ifrs9_weighted"] / by_product["ead_initial"]) * 100.0

    by_stage = (
        df.groupby(["product_line", "ifrs9_stage"], as_index=False)
        .agg(
            loan_count=("loan_id", "size"),
            drawn_balance=("drawn_amount", "sum"),
            ead_initial=("ead_initial", "sum"),
            ecl_ifrs9_weighted=("ecl_ifrs9_weighted", "sum"),
        )
    )
    by_stage["coverage_ratio_ead_pct"] = (by_stage["ecl_ifrs9_weighted"] / by_stage["ead_initial"]) * 100.0

    summary = {
        "total_loans": int(n_total),
        "total_drawn_balance": round(total_drawn, 2),
        "total_ead_initial": round(total_ead, 2),
        "total_ecl_weighted": round(total_ecl, 2),
        "portfolio_ecl_coverage_ead_pct": round((total_ecl / max(total_ead, 1.0)) * 100.0, 4),
        "scenario_totals": {
            scen: round(float(df[f"ecl_{scen}"].sum()), 2) for scen in scenarios_meta
        },
        "stage_totals": {
            f"stage_{st}": {
                "count": int((df["ifrs9_stage"] == st).sum()),
                "ecl": round(float(df.loc[df["ifrs9_stage"] == st, "ecl_ifrs9_weighted"].sum()), 2),
                "ead": round(float(df.loc[df["ifrs9_stage"] == st, "ead_initial"].sum()), 2),
            }
            for st in (1, 2, 3)
        },
        "by_product": by_product.to_dict(orient="records"),
        "by_stage": by_stage.to_dict(orient="records"),
    }
    return df, summary
