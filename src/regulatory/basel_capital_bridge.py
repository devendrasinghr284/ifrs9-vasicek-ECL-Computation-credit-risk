"""Basel I, Basel II (Vasicek IRB), Basel III, and BCBS d401 IFRS 9 capital reconciliation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.models.vasicek_macro import basel_irb_retail_correlation


def compute_basel_regulatory_bridge(
    ecl_portfolio: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Reconcile IFRS 9 ECL allowances against Basel I (bcbs04a), Basel II IRB (bcbs128),
    Basel III / Finalisation (bcbs189 & d424), and BCBS d401 transitional arrangements.
    """
    df = ecl_portfolio.copy()
    cap_cfg = config["basel_capital_params"]
    n = len(df)

    ead = df["ead_initial"].to_numpy(dtype=float)
    stages = df["ifrs9_stage"].to_numpy(dtype=int)
    ecl = df["ecl_ifrs9_weighted"].to_numpy(dtype=float)
    is_defaulted = stages == 3

    # 1. Basel I (1988, bcbs04a): static risk-weight buckets
    rw_b1 = np.zeros(n, dtype=float)
    # 2. Basel III Revised SA (d424, Dec 2017): granular retail + collateral CRM
    rw_b3_sa = np.zeros(n, dtype=float)
    # 3. Basel II / III IRB Vasicek parameters
    rho_irb = np.zeros(n, dtype=float)
    pd_irb = np.maximum(df["ttc_pd_current"].to_numpy(dtype=float), 0.0005)
    lgd_irb = df["lgd_downturn"].to_numpy(dtype=float).copy()

    for prod, prod_cfg in config["product_lines"].items():
        mask = (df["product_line"] == prod).to_numpy()
        if not np.any(mask):
            continue
        sub = df.loc[mask]

        rw_b1[mask] = float(prod_cfg["basel_sa_risk_weight_v1"])

        if prod == "security_based_lending":
            # Financial collateral CRM under Basel III SA (d424): net exposure after haircut
            haircuts = sub["collateral_type"].map(prod_cfg["collateral_haircuts"]).fillna(0.20).to_numpy(dtype=float)
            net_coll = np.maximum(0.0, sub["collateral_value_current"].to_numpy(dtype=float) * (1.0 - haircuts))
            unsec_share = np.clip((ead[mask] - net_coll) / np.maximum(ead[mask], 1.0), 0.0, 1.0)
            # Secured portion carries 20%-35% risk weight; residual unsecured carries 75%
            rw_b3_sa[mask] = 0.25 * (1.0 - unsec_share) + 0.75 * unsec_share
            lgd_irb[mask] = np.maximum(lgd_irb[mask], 0.05)  # d424 secured financial/other collateral floor
        elif prod == "microfinance":
            rw_b3_sa[mask] = 0.75  # Regulatory retail 75%
            lgd_irb[mask] = np.maximum(lgd_irb[mask], 0.30)  # d424 unsecured other retail LGD floor = 30%
        else:  # consumer_finance
            is_rev = (sub["facility_type"].astype(str) == "revolving_line").to_numpy()
            # QRRE transactors / revolvers & installment mix
            rw_b3_sa[mask] = np.where(is_rev, 0.55, 0.75)
            # d424 QRRE PD floor 0.10% and unsecured LGD floor 50% vs 30% installment
            pd_irb[mask] = np.where(is_rev, np.maximum(pd_irb[mask], 0.0010), pd_irb[mask])
            lgd_irb[mask] = np.where(is_rev, np.maximum(lgd_irb[mask], 0.50), np.maximum(lgd_irb[mask], 0.30))

        rho_irb[mask] = basel_irb_retail_correlation(pd_irb[mask], prod_cfg["basel_irb_rho_mode"])

    # Basel I RWA (deduct Specific Stage 3 provisions from SA exposure)
    specific_prov = np.where(is_defaulted, ecl, 0.0)
    general_prov = np.where(~is_defaulted, ecl, 0.0)
    ead_net_sp = np.maximum(0.0, ead - specific_prov)

    rwa_basel_1 = ead_net_sp * rw_b1
    # Basel III SA RWA (higher 100%-150% RW on defaulted exposures net of specific provisions)
    rw_b3_sa_adj = np.where(is_defaulted, 1.00, rw_b3_sa)
    rwa_basel_3_sa = ead_net_sp * rw_b3_sa_adj

    # Basel II IRB Vasicek ASRF Capital Requirement K (bcbs128)
    z_999 = norm.ppf(0.999)
    cond_pd_stress = norm.cdf((norm.ppf(np.clip(pd_irb, 1e-5, 0.999)) + np.sqrt(rho_irb) * z_999) / np.sqrt(1.0 - rho_irb))
    k_performing = np.maximum(0.0, lgd_irb * cond_pd_stress - pd_irb * lgd_irb)
    best_est_lgd_s3 = np.clip(ecl / np.maximum(ead, 1.0), 0.0, 1.0)
    k_defaulted = np.maximum(0.0, lgd_irb - best_est_lgd_s3)
    k_irb = np.where(is_defaulted, k_defaulted, k_performing)

    rwa_basel_2_irb = 12.5 * k_irb * ead
    el_basel_irb = np.where(is_defaulted, best_est_lgd_s3 * ead, pd_irb * lgd_irb * ead)

    df["rwa_basel_1"] = np.round(rwa_basel_1, 2)
    df["rwa_basel_2_irb"] = np.round(rwa_basel_2_irb, 2)
    df["rwa_basel_3_sa"] = np.round(rwa_basel_3_sa, 2)
    df["el_basel_irb"] = np.round(el_basel_irb, 2)

    # Portfolio-level aggregates
    tot_rwa_b1 = float(rwa_basel_1.sum())
    tot_rwa_b2_irb = float(rwa_basel_2_irb.sum())
    tot_rwa_b3_sa = float(rwa_basel_3_sa.sum())
    tot_rwa_b3_floored = float(max(tot_rwa_b2_irb, float(cap_cfg["basel_3_output_floor"]) * tot_rwa_b3_sa))

    tot_ecl = float(ecl.sum())
    tot_sp = float(specific_prov.sum())
    tot_gp = float(general_prov.sum())
    tot_el_irb = float(el_basel_irb.sum())

    # IRB EL vs Provisions comparison
    irb_shortfall = max(0.0, tot_el_irb - tot_ecl)
    irb_excess = max(0.0, tot_ecl - tot_el_irb)
    irb_tier2_excess_addback = min(irb_excess, float(cap_cfg["assumed_tier2_excess_cap_irb_rwa"]) * tot_rwa_b2_irb)
    sa_tier2_gp_addback = min(tot_gp, float(cap_cfg["assumed_tier2_excess_cap_sa_rwa"]) * tot_rwa_b3_sa)

    # Capital adequacy & BCBS d401 CET1 transitional impact
    # Baseline pre-IFRS9 incurred-loss proxy = Stage 3 specific provisions
    day1_incremental_ecl = max(0.0, tot_ecl - tot_sp)
    pre_ifrs9_cet1 = float(cap_cfg["assumed_cet1_capital_ratio_start"]) * tot_rwa_b3_floored
    fully_loaded_cet1_sa = pre_ifrs9_cet1 - day1_incremental_ecl
    # Under IRB, pre-IFRS9 already deducted (EL_IRB - SP) from CET1, so incremental CET1 hit is capped
    irb_cet1_deduction_pre = max(0.0, tot_el_irb - tot_sp)
    irb_cet1_deduction_post = irb_shortfall
    irb_net_cet1_impact = max(0.0, day1_incremental_ecl - (irb_cet1_deduction_pre - irb_cet1_deduction_post))
    fully_loaded_cet1_irb = pre_ifrs9_cet1 - irb_net_cet1_impact

    transitional_path = {}
    for yr_label, factor in cap_cfg["bcbs_d401_transitional_schedule"].items():
        add_back_sa = float(factor) * day1_incremental_ecl
        add_back_irb = float(factor) * irb_net_cet1_impact
        transitional_path[yr_label] = {
            "phase_in_factor": float(factor),
            "sa_cet1_ratio_pct": round(((fully_loaded_cet1_sa + add_back_sa) / tot_rwa_b3_floored) * 100.0, 3),
            "irb_cet1_ratio_pct": round(((fully_loaded_cet1_irb + add_back_irb) / tot_rwa_b3_floored) / 1.0 * 100.0, 3),
        }

    b3_min_cet1_req = (
        float(cap_cfg["basel_3_min_cet1_ratio"])
        + float(cap_cfg["basel_3_ccb_ratio"])
        + float(cap_cfg["basel_3_ccyb_ratio"])
    )

    by_product_basel = (
        df.groupby("product_line", as_index=False)
        .agg(
            ead_initial=("ead_initial", "sum"),
            rwa_basel_1=("rwa_basel_1", "sum"),
            rwa_basel_2_irb=("rwa_basel_2_irb", "sum"),
            rwa_basel_3_sa=("rwa_basel_3_sa", "sum"),
            el_basel_irb=("el_basel_irb", "sum"),
            ecl_ifrs9_weighted=("ecl_ifrs9_weighted", "sum"),
        )
    )
    by_product_basel["el_minus_ecl_gap"] = by_product_basel["el_basel_irb"] - by_product_basel["ecl_ifrs9_weighted"]

    summary = {
        "rwa_comparison": {
            "basel_1_rwa": round(tot_rwa_b1, 2),
            "basel_2_irb_rwa": round(tot_rwa_b2_irb, 2),
            "basel_3_revised_sa_rwa": round(tot_rwa_b3_sa, 2),
            "basel_3_output_floor_72_5_rwa": round(float(cap_cfg["basel_3_output_floor"]) * tot_rwa_b3_sa, 2),
            "basel_3_binding_rwa": round(tot_rwa_b3_floored, 2),
            "output_floor_binding": bool(float(cap_cfg["basel_3_output_floor"]) * tot_rwa_b3_sa > tot_rwa_b2_irb),
        },
        "capital_requirements": {
            "basel_1_min_total_capital_8pct": round(tot_rwa_b1 * float(cap_cfg["basel_1_min_total_ratio"]), 2),
            "basel_2_irb_min_total_capital_8pct": round(tot_rwa_b2_irb * float(cap_cfg["basel_2_min_total_ratio"]), 2),
            "basel_3_cet1_plus_buffers_8pct": round(tot_rwa_b3_floored * b3_min_cet1_req, 2),
            "basel_3_total_capital_incl_buffers_11_5pct": round(tot_rwa_b3_floored * (0.08 + float(cap_cfg["basel_3_ccb_ratio"]) + float(cap_cfg["basel_3_ccyb_ratio"])), 2),
        },
        "ifrs9_vs_basel_provisions": {
            "ifrs9_total_ecl": round(tot_ecl, 2),
            "ifrs9_stage1_2_general_proxy": round(tot_gp, 2),
            "ifrs9_stage3_specific_proxy": round(tot_sp, 2),
            "basel_2_irb_1yr_el": round(tot_el_irb, 2),
            "irb_el_shortfall_deducted_from_cet1": round(irb_shortfall, 2),
            "irb_el_excess": round(irb_excess, 2),
            "irb_tier2_excess_eligible": round(irb_tier2_excess_addback, 2),
            "sa_tier2_general_prov_eligible": round(sa_tier2_gp_addback, 2),
        },
        "bcbs_d401_cet1_impact": {
            "starting_pre_ifrs9_cet1_ratio_pct": round(float(cap_cfg["assumed_cet1_capital_ratio_start"]) * 100.0, 3),
            "fully_loaded_sa_cet1_ratio_pct": round((fully_loaded_cet1_sa / tot_rwa_b3_floored) * 100.0, 3),
            "fully_loaded_irb_cet1_ratio_pct": round((fully_loaded_cet1_irb / tot_rwa_b3_floored) * 100.0, 3),
            "day1_incremental_ecl_stage1_2": round(day1_incremental_ecl, 2),
            "transitional_schedule": transitional_path,
        },
        "by_product": by_product_basel.to_dict(orient="records"),
    }
    return df, summary
