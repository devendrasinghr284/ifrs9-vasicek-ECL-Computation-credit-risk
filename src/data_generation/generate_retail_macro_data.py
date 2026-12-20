"""Synthetic data generation for IFRS 9 ECL & Vasicek retail credit risk modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from scipy.stats import norm


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML model configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _score_to_grade(credit_score: np.ndarray) -> np.ndarray:
    """Map credit score to internal 6-tier rating scale (R1=prime .. R6=high risk)."""
    bins = [-np.inf, 560, 610, 655, 700, 750, np.inf]
    labels = ["R6", "R5", "R4", "R3", "R2", "R1"]
    return pd.cut(credit_score, bins=bins, labels=labels).astype(str).to_numpy()


def generate_historical_macro_and_defaults(
    rng: np.random.Generator,
    n_quarters: int = 40,
) -> pd.DataFrame:
    """Generate 40 quarters (2017Q1-2026Q4) of macro series and Vasicek default rates."""
    quarters = pd.period_range(start="2017Q1", periods=n_quarters, freq="Q")
    t = np.arange(n_quarters, dtype=float)

    # Realistic multi-cycle macroeconomic dynamics including a sharp 2020 shock and 2022-23 tightening
    gdp_base = 3.0 + 1.1 * np.sin(2 * np.pi * t / 20.0)
    shock_2020 = -7.2 * np.exp(-0.5 * ((t - 13.5) / 1.1) ** 2)
    rebound_2021 = 3.4 * np.exp(-0.5 * ((t - 17.0) / 1.4) ** 2)
    slowdown_2023 = -1.6 * np.exp(-0.5 * ((t - 26.0) / 2.0) ** 2)
    gdp_growth_yoy = gdp_base + shock_2020 + rebound_2021 + slowdown_2023 + rng.normal(0, 0.35, n_quarters)

    unemployment_rate = (
        5.0
        - 0.35 * (gdp_growth_yoy - 3.0)
        + 1.8 * np.exp(-0.5 * ((t - 14.5) / 1.8) ** 2)
        + rng.normal(0, 0.18, n_quarters)
    )
    unemployment_rate = np.clip(unemployment_rate, 3.2, 10.5)
    unemployment_rate_chg = np.diff(unemployment_rate, prepend=unemployment_rate[0] - 0.05)

    cpi_inflation_yoy = (
        2.5
        + 4.4 * np.exp(-0.5 * ((t - 22.5) / 3.0) ** 2)
        - 0.8 * np.exp(-0.5 * ((t - 14.0) / 1.5) ** 2)
        + rng.normal(0, 0.25, n_quarters)
    )
    cpi_inflation_yoy = np.clip(cpi_inflation_yoy, 0.5, 8.8)

    policy_interest_rate = (
        2.25
        - 1.5 * np.exp(-0.5 * ((t - 14.5) / 2.5) ** 2)
        + 3.3 * np.exp(-0.5 * ((t - 25.0) / 4.0) ** 2)
        + rng.normal(0, 0.12, n_quarters)
    )
    policy_interest_rate = np.clip(policy_interest_rate, 0.25, 6.50)

    equity_market_return_yoy = (
        7.5
        + 3.4 * (gdp_growth_yoy - 3.0)
        - 2.2 * (policy_interest_rate - 2.5)
        - 18.0 * np.exp(-0.5 * ((t - 13.0) / 1.0) ** 2)
        + 14.0 * np.exp(-0.5 * ((t - 17.5) / 1.3) ** 2)
        + rng.normal(0, 2.8, n_quarters)
    )

    df = pd.DataFrame(
        {
            "quarter": [str(q) for q in quarters],
            "quarter_date": [q.end_time.strftime("%Y-%m-%d") for q in quarters],
            "gdp_growth_yoy": np.round(gdp_growth_yoy, 4),
            "unemployment_rate": np.round(unemployment_rate, 4),
            "unemployment_rate_chg": np.round(unemployment_rate_chg, 4),
            "cpi_inflation_yoy": np.round(cpi_inflation_yoy, 4),
            "policy_interest_rate": np.round(policy_interest_rate, 4),
            "equity_market_return_yoy": np.round(equity_market_return_yoy, 4),
        }
    )

    # Product-specific true systematic Vasicek factors Z_{p,t} and observed default rates
    # Positive Z => benign conditions => lower default rate
    z_specs = {
        "security_based_lending": {
            "ttc_pd_annual": 0.0125,
            "rho": 0.125,
            "n_loans_per_q": 2400,
            "z_raw": (
                0.22 * (df["gdp_growth_yoy"] - 2.9)
                + 0.048 * (df["equity_market_return_yoy"] - 6.5)
                - 0.18 * (df["policy_interest_rate"] - 2.7)
                - 0.52 * df["unemployment_rate_chg"]
                + rng.normal(0, 0.28, n_quarters)
            ),
            "base_lgd": 0.18,
            "lgd_z_sens": -0.045,
        },
        "microfinance": {
            "ttc_pd_annual": 0.0480,
            "rho": 0.055,
            "n_loans_per_q": 4400,
            "z_raw": (
                0.26 * (df["gdp_growth_yoy"] - 2.9)
                - 0.24 * (df["cpi_inflation_yoy"] - 3.3)
                - 0.65 * df["unemployment_rate_chg"]
                - 0.16 * (df["policy_interest_rate"] - 2.7)
                + rng.normal(0, 0.30, n_quarters)
            ),
            "base_lgd": 0.56,
            "lgd_z_sens": -0.060,
        },
        "consumer_finance": {
            "ttc_pd_annual": 0.0290,
            "rho": 0.082,
            "n_loans_per_q": 3900,
            "z_raw": (
                0.28 * (df["gdp_growth_yoy"] - 2.9)
                - 0.72 * df["unemployment_rate_chg"]
                - 0.22 * (df["policy_interest_rate"] - 2.7)
                - 0.15 * (df["cpi_inflation_yoy"] - 3.3)
                + rng.normal(0, 0.26, n_quarters)
            ),
            "base_lgd": 0.45,
            "lgd_z_sens": -0.055,
        },
    }

    for prod, spec in z_specs.items():
        z_std = (spec["z_raw"] - np.mean(spec["z_raw"])) / np.std(spec["z_raw"])
        # Convert annual TTC PD to quarterly hazard for quarterly default observation
        ttc_q = 1.0 - (1.0 - spec["ttc_pd_annual"]) ** 0.25
        rho = spec["rho"]
        cond_pd_q = norm.cdf((norm.ppf(ttc_q) - np.sqrt(rho) * z_std) / np.sqrt(1.0 - rho))
        n_obs = np.full(n_quarters, spec["n_loans_per_q"], dtype=int)
        defaults = rng.binomial(n=n_obs, p=cond_pd_q)
        dr_q = np.clip(defaults / n_obs, 1e-4, 0.50)
        # Annualized equivalent default rate for reporting clarity
        dr_ann = 1.0 - (1.0 - dr_q) ** 4
        lgd_obs = np.clip(
            spec["base_lgd"] + spec["lgd_z_sens"] * z_std + rng.normal(0, 0.015, n_quarters),
            0.03,
            0.90,
        )

        df[f"true_z_{prod}"] = np.round(z_std, 6)
        df[f"active_loans_{prod}"] = n_obs
        df[f"defaults_q_{prod}"] = defaults
        df[f"dr_q_{prod}"] = np.round(dr_q, 6)
        df[f"dr_annual_{prod}"] = np.round(dr_ann, 6)
        df[f"observed_lgd_{prod}"] = np.round(lgd_obs, 4)

    return df


def generate_macro_scenarios_forecast(
    hist_macro: pd.DataFrame,
    n_quarters: int = 20,
) -> pd.DataFrame:
    """Generate 20-quarter Base (50%), Upside (25%), and Downside (25%) macro forecasts."""
    quarters = pd.period_range(start="2027Q1", periods=n_quarters, freq="Q")
    t = np.arange(1, n_quarters + 1, dtype=float)

    scenarios_meta = [
        ("base", 0.50),
        ("upside", 0.25),
        ("downside", 0.25),
    ]

    last_hist_row = hist_macro.iloc[-1]
    mean_gdp = float(hist_macro["gdp_growth_yoy"].mean())
    mean_unemp = float(hist_macro["unemployment_rate"].mean())
    mean_cpi = float(hist_macro["cpi_inflation_yoy"].mean())
    mean_rate = float(hist_macro["policy_interest_rate"].mean())
    mean_eq = float(hist_macro["equity_market_return_yoy"].mean())

    rows: list[dict[str, Any]] = []
    start_unemp = float(last_hist_row["unemployment_rate"])
    start_rate = float(last_hist_row["policy_interest_rate"])
    start_cpi = float(last_hist_row["cpi_inflation_yoy"])

    for scen, weight in scenarios_meta:
        prev_u = start_unemp
        for idx, q in enumerate(quarters):
            step = t[idx]
            decay = np.exp(-0.25 * (step - 1.0))
            if scen == "base":
                gdp = mean_gdp + 0.10 * np.sin(step / 3.0)
                unemp = mean_unemp + (start_unemp - mean_unemp) * decay
                cpi = mean_cpi + (start_cpi - mean_cpi) * decay
                rate = mean_rate + (start_rate - mean_rate) * decay
                eq_ret = mean_eq + 0.6 * np.sin(step / 4.0)
            elif scen == "upside":
                gdp = (mean_gdp + 1.4) * np.exp(-0.12 * (step - 1.0)) + (mean_gdp + 0.3) * (1 - np.exp(-0.12 * (step - 1.0)))
                unemp = (mean_unemp - 1.0) + (start_unemp - (mean_unemp - 1.0)) * np.exp(-0.30 * step)
                cpi = (mean_cpi - 0.8) + (start_cpi - (mean_cpi - 0.8)) * np.exp(-0.32 * step)
                rate = (mean_rate - 0.5) + (start_rate - (mean_rate - 0.5)) * np.exp(-0.25 * step)
                eq_ret = (mean_eq + 9.0) * np.exp(-0.15 * (step - 1.0)) + (mean_eq + 2.0) * (1 - np.exp(-0.15 * (step - 1.0)))
            else:  # downside: realistic 1-in-12 severe recession shock (Z ~ -2.0 at trough) then mean reversion
                shock = np.exp(-0.5 * ((step - 3.0) / 2.2) ** 2)
                gdp = mean_gdp - 4.0 * shock
                unemp = mean_unemp + 2.1 * shock
                cpi = mean_cpi + 1.9 * np.exp(-0.5 * ((step - 2.5) / 2.2) ** 2)
                rate = mean_rate + 1.4 * np.exp(-0.5 * ((step - 2.0) / 2.0) ** 2)
                eq_ret = mean_eq - 21.0 * np.exp(-0.5 * ((step - 2.5) / 1.9) ** 2)

            u_chg = unemp - prev_u
            prev_u = unemp
            rows.append(
                {
                    "scenario": scen,
                    "scenario_weight": weight,
                    "forecast_quarter_idx": int(step),
                    "quarter": str(q),
                    "quarter_date": q.end_time.strftime("%Y-%m-%d"),
                    "gdp_growth_yoy": round(float(gdp), 4),
                    "unemployment_rate": round(float(unemp), 4),
                    "unemployment_rate_chg": round(float(u_chg), 4),
                    "cpi_inflation_yoy": round(float(cpi), 4),
                    "policy_interest_rate": round(float(rate), 4),
                    "equity_market_return_yoy": round(float(eq_ret), 4),
                }
            )
    return pd.DataFrame(rows)


def _simulate_product_loans(
    rng: np.random.Generator,
    product_line: str,
    n_loans: int,
    config: dict[str, Any],
    is_reporting: bool,
) -> pd.DataFrame:
    """Simulate realistic loan-level records for one retail product line."""
    prod_cfg = config["product_lines"][product_line]
    ids = [f"{product_line[:3].upper()}_{'REP' if is_reporting else 'HIST'}_{i+1:05d}" for i in range(n_loans)]

    if product_line == "security_based_lending":
        credit_score_orig = np.clip(rng.normal(722, 48, n_loans), 520, 850).round(0)
        dti_ratio = np.clip(rng.beta(2.4, 5.2, n_loans) * 0.70, 0.08, 0.65)
        coll_types = rng.choice(
            list(prod_cfg["collateral_haircuts"].keys()),
            size=n_loans,
            p=[0.14, 0.24, 0.28, 0.22, 0.12],
        )
        credit_limit = np.round(rng.lognormal(mean=10.8, sigma=0.65, size=n_loans), -2)
        credit_limit = np.clip(credit_limit, 10_000.0, 450_000.0)
        facility_type = rng.choice(["term_sbl", "revolving_margin"], size=n_loans, p=[0.62, 0.38])
        utilization = np.where(facility_type == "revolving_margin", rng.uniform(0.35, 0.96, n_loans), 1.0)
        drawn_amount = np.round(credit_limit * utilization, 2)
        ltv_orig = np.clip(rng.normal(0.58, 0.13, n_loans), 0.22, 0.88)
        collateral_value_orig = np.round(drawn_amount / ltv_orig, 2)
        eir_annual = np.clip(0.062 + 0.00018 * (760 - credit_score_orig) + 0.025 * ltv_orig + rng.normal(0, 0.005, n_loans), 0.055, 0.145)
        original_term_months = rng.choice([24, 36, 48, 60], size=n_loans, p=[0.20, 0.35, 0.25, 0.20])
        group_lending_flag = np.zeros(n_loans, dtype=int)
        business_cycle_count = np.ones(n_loans, dtype=int)
        base_intercept = -4.25

    elif product_line == "microfinance":
        credit_score_orig = np.clip(rng.normal(608, 52, n_loans), 440, 790).round(0)
        dti_ratio = np.clip(rng.beta(3.0, 3.8, n_loans) * 0.78, 0.12, 0.75)
        coll_types = rng.choice(["none_group_guarantee", "none_individual"], size=n_loans, p=[0.64, 0.36])
        credit_limit = np.round(rng.lognormal(mean=7.75, sigma=0.55, size=n_loans), -1)
        credit_limit = np.clip(credit_limit, 400.0, 15_000.0)
        facility_type = np.full(n_loans, "term_installment")
        drawn_amount = credit_limit.copy()
        ltv_orig = np.zeros(n_loans)
        collateral_value_orig = np.zeros(n_loans)
        group_lending_flag = (coll_types == "none_group_guarantee").astype(int)
        business_cycle_count = rng.choice([1, 2, 3, 4, 5], size=n_loans, p=[0.30, 0.26, 0.20, 0.14, 0.10])
        eir_annual = np.clip(0.24 - 0.012 * (business_cycle_count - 1) - 0.015 * group_lending_flag + rng.normal(0, 0.022, n_loans), 0.15, 0.34)
        original_term_months = rng.choice([12, 18, 24, 36], size=n_loans, p=[0.32, 0.30, 0.26, 0.12])
        base_intercept = -2.85

    else:  # consumer_finance
        credit_score_orig = np.clip(rng.normal(666, 55, n_loans), 480, 830).round(0)
        dti_ratio = np.clip(rng.beta(2.7, 4.3, n_loans) * 0.74, 0.10, 0.70)
        coll_types = rng.choice(
            ["unsecured_personal", "auto_durable_goods", "revolving_card_line"],
            size=n_loans,
            p=[0.50, 0.26, 0.24],
        )
        facility_type = np.where(coll_types == "revolving_card_line", "revolving_line", "term_installment")
        credit_limit = np.round(rng.lognormal(mean=9.35, sigma=0.62, size=n_loans), -2)
        credit_limit = np.clip(credit_limit, 1_500.0, 85_000.0)
        utilization = np.where(facility_type == "revolving_line", rng.uniform(0.20, 0.94, n_loans), 1.0)
        drawn_amount = np.round(credit_limit * utilization, 2)
        ltv_orig = np.where(coll_types == "auto_durable_goods", np.clip(rng.normal(0.76, 0.12, n_loans), 0.35, 0.98), 0.0)
        collateral_value_orig = np.where(ltv_orig > 0, np.round(drawn_amount / np.maximum(ltv_orig, 0.01), 2), 0.0)
        eir_annual = np.where(
            coll_types == "auto_durable_goods",
            np.clip(0.105 + 0.00022 * (720 - credit_score_orig) + rng.normal(0, 0.01, n_loans), 0.075, 0.18),
            np.clip(0.165 + 0.00032 * (720 - credit_score_orig) + rng.normal(0, 0.015, n_loans), 0.10, 0.26),
        )
        original_term_months = rng.choice([12, 24, 36, 48, 60], size=n_loans, p=[0.12, 0.28, 0.32, 0.18, 0.10])
        group_lending_flag = np.zeros(n_loans, dtype=int)
        business_cycle_count = np.ones(n_loans, dtype=int)
        base_intercept = -3.45

    loan_age_months = rng.integers(1, np.maximum(2, original_term_months - 2), size=n_loans)
    remaining_term_months = np.maximum(1, original_term_months - loan_age_months)
    prior_delinquencies_orig = rng.poisson(lam=np.where(credit_score_orig < 600, 0.55, 0.15), size=n_loans)
    income_tier = rng.choice(["low", "middle", "affluent"], size=n_loans, p=[0.30, 0.50, 0.20])

    # Reporting-date migration (score drift, collateral revaluation, delinquencies)
    if is_reporting:
        drift_regime = rng.choice(["stable", "improved", "deteriorated", "severe_stress"], size=n_loans, p=[0.78, 0.10, 0.09, 0.03])
        score_delta = np.select(
            [drift_regime == "stable", drift_regime == "improved", drift_regime == "deteriorated", drift_regime == "severe_stress"],
            [
                rng.normal(0, 10, n_loans),
                rng.normal(24, 10, n_loans),
                rng.normal(-55, 16, n_loans),
                rng.normal(-120, 22, n_loans),
            ],
        )
        credit_score_current = np.clip(credit_score_orig + score_delta, 400, 850).round(0)
        prior_delinquencies_curr = prior_delinquencies_orig + np.where(drift_regime == "deteriorated", rng.integers(1, 3, n_loans), 0)
        prior_delinquencies_curr = prior_delinquencies_curr + np.where(drift_regime == "severe_stress", rng.integers(2, 5, n_loans), 0)
        dpd = np.select(
            [drift_regime == "stable", drift_regime == "improved", drift_regime == "deteriorated", drift_regime == "severe_stress"],
            [
                np.where(rng.random(n_loans) < 0.04, rng.integers(1, 20, n_loans), 0),
                np.zeros(n_loans, dtype=int),
                np.where(rng.random(n_loans) < 0.42, rng.integers(31, 78, n_loans), rng.integers(0, 29, n_loans)),
                np.where(rng.random(n_loans) < 0.72, rng.integers(91, 180, n_loans), rng.integers(45, 90, n_loans)),
            ],
        )
        watchlist_flag = ((drift_regime == "deteriorated") & (rng.random(n_loans) < 0.30)).astype(int)
        default_flag = (dpd > 90).astype(int)

        # Collateral value change for SBL / Auto
        coll_shock = np.where(drift_regime == "severe_stress", rng.uniform(0.70, 0.88, n_loans), rng.normal(1.02, 0.08, n_loans))
        collateral_value_current = np.where(collateral_value_orig > 0, np.round(collateral_value_orig * coll_shock, 2), 0.0)
        # Current amortized balance approximation
        amort_factor = np.where(
            np.isin(facility_type, ["revolving_margin", "revolving_line"]),
            1.0,
            np.clip(remaining_term_months / original_term_months, 0.12, 0.98),
        )
        current_drawn = np.round(drawn_amount * amort_factor, 2)
        ltv_current = np.round(
            np.divide(current_drawn, collateral_value_current, out=np.zeros_like(current_drawn), where=collateral_value_current > 0),
            4,
        )
    else:
        credit_score_current = credit_score_orig.copy()
        prior_delinquencies_curr = prior_delinquencies_orig.copy()
        dpd = np.zeros(n_loans, dtype=int)
        watchlist_flag = np.zeros(n_loans, dtype=int)
        default_flag = np.zeros(n_loans, dtype=int)
        collateral_value_current = collateral_value_orig.copy()
        current_drawn = drawn_amount.copy()
        ltv_current = ltv_orig.copy()

    # True latent log-odds for 12-month TTC default probability
    logit_pd = (
        base_intercept
        - 0.0145 * (credit_score_orig - 650.0)
        + 2.35 * (dti_ratio - 0.35)
        + 1.65 * np.maximum(0.0, ltv_orig - 0.55)
        + 0.48 * prior_delinquencies_orig
        - 0.35 * group_lending_flag
        - 0.16 * (business_cycle_count - 1)
        + np.where(income_tier == "low", 0.25, np.where(income_tier == "affluent", -0.22, 0.0))
    )
    true_ttc_pd = expit(logit_pd)
    default_12m = rng.binomial(1, true_ttc_pd)

    # Realized LGD for historical training validation
    haircut_map = config["product_lines"]["security_based_lending"]["collateral_haircuts"]
    haircuts = np.array([haircut_map.get(c, 0.0) for c in coll_types])
    if product_line == "security_based_lending":
        eff_recovery = np.minimum(1.0, (1.0 - haircuts) / np.maximum(ltv_orig, 0.10)) * 0.94
        mean_lgd = np.clip(1.0 - eff_recovery + 0.03, 0.04, 0.78)
    elif product_line == "microfinance":
        mean_lgd = np.clip(0.58 - 0.07 * group_lending_flag - 0.02 * (business_cycle_count - 1), 0.30, 0.85)
    else:
        mean_lgd = np.where(coll_types == "auto_durable_goods", 0.32 + 0.12 * ltv_orig, 0.52 - 0.0002 * (credit_score_orig - 650))
    realized_lgd = np.where(default_12m == 1, np.clip(mean_lgd + rng.normal(0, 0.08, n_loans), 0.02, 0.98), np.nan)

    orig_years = rng.integers(2022, 2027, size=n_loans)
    orig_quarters = [f"{y}Q{q}" for y, q in zip(orig_years, rng.integers(1, 5, size=n_loans))]

    return pd.DataFrame(
        {
            "loan_id": ids,
            "product_line": product_line,
            "facility_type": facility_type,
            "collateral_type": coll_types,
            "origination_quarter": orig_quarters,
            "credit_score_origination": credit_score_orig,
            "credit_score_current": credit_score_current,
            "rating_grade_origination": _score_to_grade(credit_score_orig),
            "rating_grade_current": _score_to_grade(credit_score_current),
            "dti_ratio": np.round(dti_ratio, 4),
            "ltv_origination": np.round(ltv_orig, 4),
            "ltv_current": np.round(ltv_current, 4),
            "collateral_value_origination": collateral_value_orig,
            "collateral_value_current": collateral_value_current,
            "credit_limit": credit_limit,
            "drawn_amount": current_drawn,
            "eir_annual": np.round(eir_annual, 5),
            "original_term_months": original_term_months,
            "loan_age_months": loan_age_months,
            "remaining_term_months": remaining_term_months,
            "prior_delinquencies_origination": prior_delinquencies_orig,
            "prior_delinquencies_current": prior_delinquencies_curr,
            "group_lending_flag": group_lending_flag,
            "business_cycle_count": business_cycle_count,
            "income_tier": income_tier,
            "dpd": dpd,
            "watchlist_flag": watchlist_flag,
            "default_flag": default_flag,
            "default_12m": default_12m,
            "realized_lgd": np.round(realized_lgd, 4),
        }
    )


def generate_all_datasets(project_root: Path) -> dict[str, Path]:
    """Generate and persist all raw datasets under data/raw/."""
    config = load_config(project_root / "config" / "model_config.yaml")
    seed = int(config["project"]["random_seed"])
    rng = np.random.default_rng(seed)

    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    hist_macro = generate_historical_macro_and_defaults(
        rng=rng,
        n_quarters=int(config["project"]["historical_quarters"]),
    )
    hist_macro_path = raw_dir / "historical_macro_and_defaults.csv"
    hist_macro.to_csv(hist_macro_path, index=False)

    scenarios_df = generate_macro_scenarios_forecast(
        hist_macro=hist_macro,
        n_quarters=int(config["project"]["forecast_horizon_quarters"]),
    )
    scenarios_path = raw_dir / "macro_scenarios_forecast.csv"
    scenarios_df.to_csv(scenarios_path, index=False)

    hist_frames = []
    rep_frames = []
    for prod, prod_cfg in config["product_lines"].items():
        n_rep = int(prod_cfg["portfolio_size"])
        n_hist = max(4000, int(n_rep * 1.5))
        hist_frames.append(_simulate_product_loans(rng, prod, n_hist, config, is_reporting=False))
        rep_frames.append(_simulate_product_loans(rng, prod, n_rep, config, is_reporting=True))

    hist_loans = pd.concat(hist_frames, ignore_index=True)
    rep_loans = pd.concat(rep_frames, ignore_index=True)

    hist_loans_path = raw_dir / "historical_origination_training_loans.csv"
    rep_loans_path = raw_dir / "reporting_portfolio_loans.csv"
    hist_loans.to_csv(hist_loans_path, index=False)
    rep_loans.to_csv(rep_loans_path, index=False)

    return {
        "historical_macro": hist_macro_path,
        "macro_scenarios": scenarios_path,
        "historical_loans": hist_loans_path,
        "reporting_loans": rep_loans_path,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    paths = generate_all_datasets(root)
    for k, p in paths.items():
        print(f"Generated {k}: {p}")
