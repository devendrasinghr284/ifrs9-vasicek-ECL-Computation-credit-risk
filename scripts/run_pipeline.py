"""End-to-end orchestration runner for the IFRS 9 ECL Vasicek & Basel Regulatory Engine."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_generation.generate_retail_macro_data import generate_all_datasets, load_config
from src.models.ecl_engine import run_ecl_engine
from src.models.ttc_pd import TTCPDModelSuite
from src.models.vasicek_macro import VasicekMacroSuite
from src.regulatory.basel_capital_bridge import compute_basel_regulatory_bridge
from src.reporting.generate_reports import generate_figures, write_markdown_and_html_reports


def run_end_to_end_pipeline(project_root: Path, regenerate_data: bool = True) -> dict[str, Any]:
    """Execute the complete IFRS 9 ECL + Vasicek + Basel I/II/III pipeline."""
    config = load_config(project_root / "config" / "model_config.yaml")
    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not (raw_dir / "reporting_portfolio_loans.csv").exists():
        generate_all_datasets(project_root)

    hist_macro = pd.read_csv(raw_dir / "historical_macro_and_defaults.csv")
    scenarios_df = pd.read_csv(raw_dir / "macro_scenarios_forecast.csv")
    hist_loans = pd.read_csv(raw_dir / "historical_origination_training_loans.csv")
    rep_loans = pd.read_csv(raw_dir / "reporting_portfolio_loans.csv")

    # 1. Fit & calibrate TTC PD scorecards
    ttc_suite = TTCPDModelSuite(random_seed=int(config["project"]["random_seed"]))
    ttc_metrics = ttc_suite.fit(hist_loans, hist_macro)
    rep_scored = ttc_suite.score_portfolio(rep_loans)

    # 2. Fit Vasicek ASRF + macro satellite regressions and project scenario PIT PD term structures
    vasicek_suite = VasicekMacroSuite(config)
    vasicek_diag = vasicek_suite.fit(hist_macro)
    z_history_df = pd.concat([m.z_history for m in vasicek_suite.models.values()], ignore_index=True)
    z_forecasts_df = vasicek_suite.project_scenario_z(scenarios_df)
    rep_pit, hazard_cube = vasicek_suite.build_loan_monthly_hazards_and_12m_pit(
        rep_scored, z_forecasts_df
    )

    # 3. Run LGD, EAD, EIR discounting, SICR staging, and probability-weighted ECL engine
    ecl_portfolio, ecl_summary = run_ecl_engine(rep_pit, z_forecasts_df, hazard_cube, config)

    # 4. Run Basel I, Basel II (Vasicek IRB), Basel III (d424), and BCBS d401 reconciliation
    full_portfolio, basel_summary = compute_basel_regulatory_bridge(ecl_portfolio, config)

    # Persist processed tables
    z_history_df.to_csv(proc_dir / "vasicek_z_history.csv", index=False)
    z_forecasts_df.to_csv(proc_dir / "vasicek_z_forecasts.csv", index=False)
    full_portfolio.to_csv(proc_dir / "scored_ecl_portfolio.csv", index=False)

    # 5. Generate plots & executive reports
    figures = generate_figures(
        z_history_df=z_history_df,
        z_forecasts_df=z_forecasts_df,
        ecl_portfolio=full_portfolio,
        vasicek_diag=vasicek_diag,
        ecl_summary=ecl_summary,
        basel_summary=basel_summary,
        figures_dir=project_root / "outputs" / "figures",
    )
    json_path, md_path, html_path = write_markdown_and_html_reports(
        ttc_metrics=ttc_metrics,
        vasicek_diag=vasicek_diag,
        ecl_summary=ecl_summary,
        basel_summary=basel_summary,
        figures=figures,
        reports_dir=project_root / "outputs" / "reports",
    )

    return {
        "ttc_metrics": ttc_metrics,
        "vasicek_diag": vasicek_diag,
        "ecl_summary": ecl_summary,
        "basel_summary": basel_summary,
        "outputs": {
            "scored_portfolio_csv": proc_dir / "scored_ecl_portfolio.csv",
            "json_summary": json_path,
            "markdown_report": md_path,
            "html_dashboard": html_path,
            "figures": figures,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IFRS 9 ECL Vasicek retail pipeline.")
    parser.add_argument("--no-regen", action="store_true", help="Reuse existing CSVs under data/raw/")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    results = run_end_to_end_pipeline(root, regenerate_data=not args.no_regen)

    ecl_sum = results["ecl_summary"]
    basel_sum = results["basel_summary"]
    print("\n=== IFRS 9 ECL & VASICEK PIPELINE COMPLETE ===")
    print(f"Total Loans: {ecl_sum['total_loans']:,}")
    print(f"Total EAD: ${ecl_sum['total_ead_initial']:,.2f}")
    print(f"Weighted IFRS 9 ECL: ${ecl_sum['total_ecl_weighted']:,.2f} ({ecl_sum['portfolio_ecl_coverage_ead_pct']:.2f}%)")
    print(f"Basel I RWA: ${basel_sum['rwa_comparison']['basel_1_rwa']:,.2f}")
    print(f"Basel II Vasicek IRB RWA: ${basel_sum['rwa_comparison']['basel_2_irb_rwa']:,.2f}")
    print(f"Basel III Binding RWA: ${basel_sum['rwa_comparison']['basel_3_binding_rwa']:,.2f}")
    print(f"HTML Dashboard: {results['outputs']['html_dashboard']}")


if __name__ == "__main__":
    main()
