"""Automated unit and integration test suite for the IFRS 9 ECL Vasicek & Basel engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_generation.generate_retail_macro_data import load_config
from src.models.ead import compute_product_ead_matrix
from src.models.ecl_engine import classify_ifrs9_stages
from src.models.lgd import compute_product_lgd_curves
from src.models.vasicek_macro import (
    basel_irb_retail_correlation,
    extract_vasicek_z_factor,
    vasicek_conditional_pd,
)
from scripts.run_pipeline import run_end_to_end_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_vasicek_inverse_roundtrip() -> None:
    ttc_pd = 0.03
    rho = 0.09
    dr_obs = np.array([0.015, 0.028, 0.055, 0.092])
    z_hat = extract_vasicek_z_factor(dr_obs, ttc_pd, rho)
    dr_reconstructed = vasicek_conditional_pd(ttc_pd, rho, z_hat)
    assert np.allclose(dr_obs, dr_reconstructed, atol=1e-7)


def test_vasicek_monotonicity_in_z() -> None:
    ttc_pd = np.array([0.01, 0.03, 0.06])
    pd_downside = vasicek_conditional_pd(ttc_pd, rho=0.10, z_factor=-2.0)
    pd_neutral = vasicek_conditional_pd(ttc_pd, rho=0.10, z_factor=0.0)
    pd_upside = vasicek_conditional_pd(ttc_pd, rho=0.10, z_factor=2.0)
    assert np.all(pd_downside > pd_neutral)
    assert np.all(pd_neutral > pd_upside)


def test_basel_irb_retail_correlation_bounds() -> None:
    assert basel_irb_retail_correlation(0.02, "qrre") == pytest.approx(0.04)
    assert basel_irb_retail_correlation(0.02, "residential_mortgage") == pytest.approx(0.15)
    rhos = basel_irb_retail_correlation(np.array([0.001, 0.02, 0.15]), "other_retail")
    assert rhos[0] > rhos[1] > rhos[2]
    assert np.all((rhos >= 0.03) & (rhos <= 0.16))


def test_sicr_staging_rules() -> None:
    config = load_config(PROJECT_ROOT / "config" / "model_config.yaml")
    sample = pd.DataFrame(
        {
            "dpd": [0, 35, 95, 5, 0],
            "default_flag": [0, 0, 1, 0, 0],
            "watchlist_flag": [0, 0, 0, 0, 0],
            "rating_grade_origination": ["R2", "R2", "R3", "R2", "R2"],
            "rating_grade_current": ["R2", "R2", "R6", "R2", "R4"],
            "pit_pd_12m_origination": [0.010, 0.010, 0.020, 0.010, 0.010],
            "pit_pd_12m_reporting_weighted": [0.012, 0.011, 0.120, 0.025, 0.014],
        }
    )
    staged = classify_ifrs9_stages(sample, config)
    assert staged["ifrs9_stage"].tolist() == [1, 2, 3, 2, 2]


def test_sbl_lgd_macro_and_ltv_sensitivity() -> None:
    config = load_config(PROJECT_ROOT / "config" / "model_config.yaml")
    sub = pd.DataFrame(
        {
            "collateral_type": ["blue_chip_equities", "sovereign_bonds"],
            "collateral_value_current": [100_000.0, 150_000.0],
            "eir_annual": [0.08, 0.07],
        }
    )
    ead_mat = np.full((2, 6), 80_000.0)
    lgd_down = compute_product_lgd_curves(sub, "security_based_lending", np.array([-2.2, -2.0]), ead_mat, config)
    lgd_up = compute_product_lgd_curves(sub, "security_based_lending", np.array([1.8, 1.8]), ead_mat, config)
    assert np.all(lgd_down >= lgd_up)
    assert np.all((lgd_down >= 0.02) & (lgd_down <= 0.98))


def test_ead_amortization_declines_for_term_loans() -> None:
    config = load_config(PROJECT_ROOT / "config" / "model_config.yaml")
    sub = pd.DataFrame(
        {
            "drawn_amount": [12_000.0, 5_000.0],
            "credit_limit": [12_000.0, 5_000.0],
            "eir_annual": [0.18, 0.22],
            "remaining_term_months": [12, 12],
            "facility_type": ["term_installment", "term_installment"],
            "dpd": [0, 110],
            "default_flag": [0, 1],
        }
    )
    ead_mat = compute_product_ead_matrix(sub, "microfinance", config)
    # Performing amortizing loan declines monotonically over 12 months and hits 0 after maturity
    assert np.all(np.diff(ead_mat[0, :12]) < 0.0)
    assert ead_mat[0, 12] == 0.0
    # Defaulted Stage 3 loan carries current drawn balance at month 1 only
    assert ead_mat[1, 0] == pytest.approx(5_000.0)
    assert ead_mat[1, 1] == 0.0


def test_end_to_end_pipeline_integration(tmp_path: Path) -> None:
    results = run_end_to_end_pipeline(PROJECT_ROOT, regenerate_data=True)
    ecl_sum = results["ecl_summary"]
    basel_sum = results["basel_summary"]

    assert ecl_sum["total_loans"] == 11_000
    assert len(ecl_sum["by_product"]) == 3
    scen_tot = ecl_sum["scenario_totals"]
    assert scen_tot["downside"] > scen_tot["base"] > scen_tot["upside"]

    rwa = basel_sum["rwa_comparison"]
    assert rwa["basel_1_rwa"] > 0
    assert rwa["basel_2_irb_rwa"] > 0
    assert rwa["basel_3_binding_rwa"] >= rwa["basel_2_irb_rwa"]

    assert Path(results["outputs"]["html_dashboard"]).exists()
    assert Path(results["outputs"]["markdown_report"]).exists()
    assert Path(results["outputs"]["json_summary"]).exists()
    for fig_path in results["outputs"]["figures"].values():
        assert Path(fig_path).exists() and Path(fig_path).stat().st_size > 10_000
