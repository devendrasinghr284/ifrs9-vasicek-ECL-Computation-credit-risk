"""Visualization, Markdown summary, and interactive HTML executive dashboard generator."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.vasicek_macro import vasicek_conditional_pd


PRODUCT_LABELS = {
    "security_based_lending": "Security-Based Lending",
    "microfinance": "Microfinance",
    "consumer_finance": "Consumer Finance",
}

PRODUCT_COLORS = {
    "security_based_lending": "#1f77b4",
    "microfinance": "#d95f02",
    "consumer_finance": "#2ca02c",
}


def _encode_image_b64(img_path: Path) -> str:
    """Encode PNG file as base64 data URI for standalone HTML dashboard."""
    return base64.b64encode(img_path.read_bytes()).decode("ascii")


def generate_figures(
    z_history_df: pd.DataFrame,
    z_forecasts_df: pd.DataFrame,
    ecl_portfolio: pd.DataFrame,
    vasicek_diag: dict[str, Any],
    ecl_summary: dict[str, Any],
    basel_summary: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Path]:
    """Create 4 analytical charts summarizing Vasicek macro dynamics, ECL, and Basel impact."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1: Historical Vasicek Z_t vs Macro Satellite Fit + Scenario Projections
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, (prod, label) in zip(axes, PRODUCT_LABELS.items()):
        hist_sub = z_history_df[z_history_df["product_line"] == prod].reset_index(drop=True)
        fc_sub = z_forecasts_df[z_forecasts_df["product_line"] == prod]
        x_hist = np.arange(len(hist_sub))
        ax.plot(x_hist, hist_sub["z_extracted"], label="Extracted Vasicek Z_t", color="#1b263b", lw=1.8)
        ax.plot(x_hist, hist_sub["z_fitted"], label=f"Macro Fit (R²={vasicek_diag[prod]['r_squared']:.2f})", color="#0077b6", ls="--", lw=1.6)

        last_x = x_hist[-1]
        last_z = float(hist_sub["z_fitted"].iloc[-1])
        scen_styles = {"base": ("#2b9348", "-"), "upside": ("#0096c7", ":"), "downside": ("#d62828", "-.")}
        for scen, (col, ls) in scen_styles.items():
            s_df = fc_sub[fc_sub["scenario"] == scen].sort_values("forecast_quarter_idx")
            x_fc = np.concatenate([[last_x], last_x + s_df["forecast_quarter_idx"].to_numpy()])
            y_fc = np.concatenate([[last_z], s_df["z_forecast"].to_numpy()])
            ax.plot(x_fc, y_fc, label=f"Fcst {scen.title()}", color=col, ls=ls, lw=1.7)

        ax.axvline(last_x, color="#6c757d", ls=":", lw=1.0)
        ax.axhline(0.0, color="#adb5bd", lw=0.9)
        ax.set_ylim(-4.0, 4.2)
        ax.set_title(f"{label}\n(MLE ρ = {vasicek_diag[prod]['rho_vasicek_mle']:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Quarter Index (Hist -> 5Y Fcst)")
        if ax is axes[0]:
            ax.set_ylabel("Systematic Credit Factor Z (std. dev.)")
        ax.legend(fontsize=7.2, loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle("Vasicek Single-Factor Systematic Credit Index (Z_t): Historical Calibration & Macro Scenarios", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig1_path = figures_dir / "fig1_vasicek_z_and_macro.png"
    fig.savefig(fig1_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Annualized PIT PD Term Structures across Scenarios vs TTC PD
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (prod, label) in zip(axes, PRODUCT_LABELS.items()):
        diag = vasicek_diag[prod]
        ttc_ann = float(diag["long_run_pd_annual"])
        ttc_q = 1.0 - (1.0 - ttc_ann) ** 0.25
        rho = float(diag["rho_vasicek_mle"])
        fc_sub = z_forecasts_df[z_forecasts_df["product_line"] == prod]

        for scen, col in [("upside", "#0096c7"), ("base", "#2b9348"), ("downside", "#d62828")]:
            s_df = fc_sub[fc_sub["scenario"] == scen].sort_values("forecast_quarter_idx")
            z_vals = s_df["z_forecast"].to_numpy()
            pit_q = vasicek_conditional_pd(ttc_q, rho, z_vals)
            pit_ann = (1.0 - np.power(1.0 - pit_q, 4.0)) * 100.0
            ax.plot(s_df["forecast_quarter_idx"], pit_ann, label=f"{scen.title()} PIT PD", color=col, lw=2.0)

        ax.axhline(ttc_ann * 100.0, color="#212529", ls="--", lw=1.4, label=f"TTC PD ({ttc_ann*100:.2f}%)")
        ax.set_title(f"{label} PIT PD Path", fontsize=11, fontweight="bold")
        ax.set_xlabel("Forecast Quarter (1-20)")
        ax.set_ylabel("Annualized PD (%)")
        ax.legend(fontsize=8)

    fig.suptitle("Vasicek Point-in-Time (PIT) Annualized PD Term Structures vs. Through-The-Cycle (TTC) PD", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig2_path = figures_dir / "fig2_pit_pd_term_structures.png"
    fig.savefig(fig2_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: IFRS 9 ECL by Product Line, Stage, and Scenario
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))
    by_stage = pd.DataFrame(ecl_summary["by_stage"])
    prods = list(PRODUCT_LABELS.keys())
    x = np.arange(len(prods))
    bottoms = np.zeros(len(prods))
    stage_colors = {1: "#2a9d8f", 2: "#e9c46a", 3: "#e76f51"}
    for st in (1, 2, 3):
        vals = []
        for p in prods:
            match = by_stage[(by_stage["product_line"] == p) & (by_stage["ifrs9_stage"] == st)]
            vals.append(float(match["ecl_ifrs9_weighted"].sum()) / 1e6)
        ax1.bar(x, vals, bottom=bottoms, label=f"Stage {st}", color=stage_colors[st], width=0.55)
        bottoms += np.array(vals)
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRODUCT_LABELS[p] for p in prods], fontsize=9.5)
    ax1.set_ylabel("Probability-Weighted ECL ($ Millions)")
    ax1.set_title("IFRS 9 ECL by Product Line & Stage", fontsize=11, fontweight="bold")
    ax1.legend()

    by_prod = pd.DataFrame(ecl_summary["by_product"]).set_index("product_line").loc[prods]
    width = 0.2
    scen_cols = [("ecl_upside", "Upside", "#0096c7"), ("ecl_base", "Base", "#2b9348"), ("ecl_ifrs9_weighted", "Weighted ECL", "#1d3557"), ("ecl_downside", "Downside", "#d62828")]
    for idx, (col, lbl, clr) in enumerate(scen_cols):
        ax2.bar(x + (idx - 1.5) * width, by_prod[col].to_numpy() / 1e6, width=width, label=lbl, color=clr)
    ax2.set_xticks(x)
    ax2.set_xticklabels([PRODUCT_LABELS[p] for p in prods], fontsize=9.5)
    ax2.set_ylabel("ECL ($ Millions)")
    ax2.set_title("Scenario Sensitivity: Upside vs. Base vs. Weighted vs. Downside", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)

    fig.suptitle("IFRS 9 Expected Credit Loss (ECL) Portfolio Attribution", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig3_path = figures_dir / "fig3_ecl_by_product_and_stage.png"
    fig.savefig(fig3_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Basel I vs II vs III RWA & BCBS d401 CET1 Transitional Path
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))
    rwa_comp = basel_summary["rwa_comparison"]
    rwa_labels = ["Basel I\n(1988 SA)", "Basel II\n(Vasicek IRB)", "Basel III\n(Revised SA)", "Basel III\n(72.5% Floor)", "Basel III\n(Binding RWA)"]
    rwa_vals = [
        rwa_comp["basel_1_rwa"] / 1e6,
        rwa_comp["basel_2_irb_rwa"] / 1e6,
        rwa_comp["basel_3_revised_sa_rwa"] / 1e6,
        rwa_comp["basel_3_output_floor_72_5_rwa"] / 1e6,
        rwa_comp["basel_3_binding_rwa"] / 1e6,
    ]
    bar_colors = ["#6c757d", "#1f77b4", "#2a9d8f", "#e9c46a", "#d62828"]
    ax1.bar(rwa_labels, rwa_vals, color=bar_colors, width=0.58)
    ax1.set_ylabel("Risk-Weighted Assets ($ Millions)")
    ax1.set_title("Regulatory RWA Comparison: Basel I vs. II (IRB) vs. III", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8.5)

    d401 = basel_summary["bcbs_d401_cet1_impact"]
    sched = d401["transitional_schedule"]
    yrs = list(sched.keys()) + ["Fully Loaded"]
    sa_ratios = [sched[y]["sa_cet1_ratio_pct"] for y in sched] + [d401["fully_loaded_sa_cet1_ratio_pct"]]
    irb_ratios = [sched[y]["irb_cet1_ratio_pct"] for y in sched] + [d401["fully_loaded_irb_cet1_ratio_pct"]]
    ax2.plot(yrs, sa_ratios, marker="o", lw=2.2, color="#e76f51", label="Standardised Approach CET1 %")
    ax2.plot(yrs, irb_ratios, marker="s", lw=2.2, color="#1d3557", label="IRB Approach CET1 %")
    ax2.axhline(d401["starting_pre_ifrs9_cet1_ratio_pct"], color="#2b9348", ls="--", lw=1.3, label="Pre-IFRS 9 CET1 %")
    ax2.set_ylabel("CET1 Capital Ratio (%)")
    ax2.set_title("BCBS d401 IFRS 9 5-Year Transitional CET1 Phase-In", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Basel I / II / III Capital Adequacy & BCBS d401 IFRS 9 Provision Impact", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig4_path = figures_dir / "fig4_basel_capital_reconciliation.png"
    fig.savefig(fig4_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "fig1": fig1_path,
        "fig2": fig2_path,
        "fig3": fig3_path,
        "fig4": fig4_path,
    }


def write_markdown_and_html_reports(
    ttc_metrics: dict[str, Any],
    vasicek_diag: dict[str, Any],
    ecl_summary: dict[str, Any],
    basel_summary: dict[str, Any],
    figures: dict[str, Path],
    reports_dir: Path,
) -> tuple[Path, Path, Path]:
    """Generate JSON summary, Markdown report, and standalone HTML executive dashboard."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    full_payload = {
        "ttc_pd_validation": ttc_metrics,
        "vasicek_macro_diagnostics": vasicek_diag,
        "ifrs9_ecl_summary": ecl_summary,
        "basel_regulatory_bridge": basel_summary,
    }
    json_path = reports_dir / "model_summary.json"
    json_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")

    # Markdown Executive Report
    lines = [
        "# IFRS 9 Expected Credit Loss (ECL) & Vasicek Macroeconomic Risk Report",
        "",
        "## 1. Executive Portfolio Summary",
        f"- **Total Reporting Accounts:** {ecl_summary['total_loans']:,}",
        f"- **Total Drawn Balance:** ${ecl_summary['total_drawn_balance']:,.2f}",
        f"- **Total Initial EAD:** ${ecl_summary['total_ead_initial']:,.2f}",
        f"- **Probability-Weighted IFRS 9 ECL:** ${ecl_summary['total_ecl_weighted']:,.2f} (**{ecl_summary['portfolio_ecl_coverage_ead_pct']:.2f}%** of EAD)",
        f"- **Scenario ECL Totals:** Upside = ${ecl_summary['scenario_totals']['upside']:,.2f} | Base = ${ecl_summary['scenario_totals']['base']:,.2f} | Downside = ${ecl_summary['scenario_totals']['downside']:,.2f}",
        "",
        "## 2. TTC PD Scorecard Validation & Vasicek Macro Calibration",
        "| Product Line | Val AUC | Val Gini | Val KS | Long-Run TTC PD | MLE Vasicek ρ | Basel IRB ρ | Macro Satellite R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for prod, label in PRODUCT_LABELS.items():
        tm = ttc_metrics[prod]
        vm = vasicek_diag[prod]
        lines.append(
            f"| {label} | {tm['val_auc']:.4f} | {tm['val_gini']:.4f} | {tm['val_ks']:.4f} | "
            f"{vm['long_run_pd_annual']*100:.2f}% | {vm['rho_vasicek_mle']:.4f} | {vm['rho_basel_irb_benchmark']:.4f} | {vm['r_squared']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. IFRS 9 ECL Attribution by Product Line",
        "| Product Line | Loans | EAD ($) | Mean TTC PD | Mean 12m PIT PD | Mean PIT LGD | Mean EIR | Weighted ECL ($) | Coverage % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in ecl_summary["by_product"]:
        p = row["product_line"]
        lines.append(
            f"| {PRODUCT_LABELS[p]} | {row['loan_count']:,} | ${row['ead_initial']:,.2f} | "
            f"{row['mean_ttc_pd']*100:.2f}% | {row['mean_pit_pd_12m']*100:.2f}% | {row['mean_lgd_pit']*100:.2f}% | "
            f"{row['mean_eir']*100:.2f}% | ${row['ecl_ifrs9_weighted']:,.2f} | {row['coverage_ratio_ead_pct']:.2f}% |"
        )

    rwa = basel_summary["rwa_comparison"]
    prov = basel_summary["ifrs9_vs_basel_provisions"]
    d401 = basel_summary["bcbs_d401_cet1_impact"]
    lines.extend([
        "",
        "## 4. Basel I / II / III & BCBS d401 IFRS 9 Capital Reconciliation",
        f"- **Basel I RWA (`bcbs04a`):** ${rwa['basel_1_rwa']:,.2f}",
        f"- **Basel II Vasicek IRB RWA (`bcbs128`):** ${rwa['basel_2_irb_rwa']:,.2f}",
        f"- **Basel III Revised SA RWA (`d424`):** ${rwa['basel_3_revised_sa_rwa']:,.2f}",
        f"- **Basel III 72.5% Output Floor RWA (`d424`):** ${rwa['basel_3_output_floor_72_5_rwa']:,.2f} (Binding: {rwa['output_floor_binding']})",
        f"- **Basel II/III IRB 1-Year Expected Loss vs. Total IFRS 9 ECL:** IRB EL = ${prov['basel_2_irb_1yr_el']:,.2f} vs. ECL = ${prov['ifrs9_total_ecl']:,.2f} (CET1 Shortfall Deduction = ${prov['irb_el_shortfall_deducted_from_cet1']:,.2f})",
        f"- **BCBS `d401` CET1 Ratio Impact:** Pre-IFRS 9 = {d401['starting_pre_ifrs9_cet1_ratio_pct']:.2f}% -> Fully Loaded SA = {d401['fully_loaded_sa_cet1_ratio_pct']:.2f}% | Fully Loaded IRB = {d401['fully_loaded_irb_cet1_ratio_pct']:.2f}%",
    ])

    md_path = reports_dir / "executive_ecl_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Standalone Interactive HTML Dashboard
    b64_imgs = {k: _encode_image_b64(v) for k, v in figures.items()}
    product_rows_html = ""
    for row in ecl_summary["by_product"]:
        p = row["product_line"]
        product_rows_html += (
            f"<tr><td>{PRODUCT_LABELS[p]}</td><td>{row['loan_count']:,}</td>"
            f"<td>${row['ead_initial']:,.0f}</td><td>{row['mean_ttc_pd']*100:.2f}%</td>"
            f"<td>{row['mean_pit_pd_12m']*100:.2f}%</td><td>{row['mean_lgd_pit']*100:.2f}%</td>"
            f"<td>{row['mean_eir']*100:.2f}%</td><td><strong>${row['ecl_ifrs9_weighted']:,.0f}</strong></td>"
            f"<td>{row['coverage_ratio_ead_pct']:.2f}%</td></tr>"
        )

    stage_rows_html = ""
    for row in ecl_summary["by_stage"]:
        p = row["product_line"]
        stage_rows_html += (
            f"<tr data-product='{p}'><td>{PRODUCT_LABELS[p]}</td><td>Stage {row['ifrs9_stage']}</td>"
            f"<td>{row['loan_count']:,}</td><td>${row['ead_initial']:,.0f}</td>"
            f"<td>${row['ecl_ifrs9_weighted']:,.0f}</td><td>{row['coverage_ratio_ead_pct']:.2f}%</td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>IFRS 9 ECL &amp; Vasicek Retail Risk Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #f4f7fb; color: #1d2d44; }}
  header {{ background: linear-gradient(135deg, #0d1b2a, #1b3a4b); color: #fff; padding: 28px 40px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  header p {{ margin: 0; opacity: 0.85; font-size: 14px; }}
  main {{ max-width: 1280px; margin: 24px auto; padding: 0 24px 48px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .kpi {{ background: #fff; border-radius: 10px; padding: 18px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); border-left: 4px solid #1b3a4b; }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; color: #5c677d; letter-spacing: 0.04em; }}
  .kpi .value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .card {{ background: #fff; border-radius: 10px; padding: 22px; margin-bottom: 22px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .card h2 {{ margin-top: 0; font-size: 18px; border-bottom: 1px solid #e9ecef; padding-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 10px 12px; text-align: right; border-bottom: 1px solid #edf2f7; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab-btn {{ border: 1px solid #cbd5e1; background: #fff; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; color: #334155; }}
  .tab-btn.active {{ background: #1b3a4b; color: #fff; border-color: #1b3a4b; }}
  img.chart {{ width: 100%; border-radius: 6px; margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>IFRS 9 Expected Credit Loss (ECL) &amp; Vasicek Macro Risk Engine</h1>
  <p>Retail Portfolios: Security-Based Lending | Microfinance | Consumer Finance — Integrated with Basel I, II (IRB), III &amp; BCBS d350/d401</p>
</header>
<main>
  <div class="kpi-grid">
    <div class="kpi"><div class="label">Total Active Loans</div><div class="value">{ecl_summary['total_loans']:,}</div></div>
    <div class="kpi"><div class="label">Total Exposure at Default (EAD)</div><div class="value">${ecl_summary['total_ead_initial']/1e6:.2f}M</div></div>
    <div class="kpi"><div class="label">Weighted IFRS 9 ECL</div><div class="value">${ecl_summary['total_ecl_weighted']/1e6:.2f}M</div></div>
    <div class="kpi"><div class="label">Portfolio ECL Coverage (EAD)</div><div class="value">{ecl_summary['portfolio_ecl_coverage_ead_pct']:.2f}%</div></div>
    <div class="kpi"><div class="label">Basel III Binding RWA</div><div class="value">${rwa['basel_3_binding_rwa']/1e6:.2f}M</div></div>
  </div>

  <div class="card">
    <h2>1. Portfolio ECL Attribution by Retail Product Line</h2>
    <table>
      <thead><tr><th>Product Line</th><th>Loans</th><th>EAD</th><th>TTC PD</th><th>12m PIT PD</th><th>PIT LGD</th><th>Mean EIR</th><th>Weighted ECL</th><th>Coverage</th></tr></thead>
      <tbody>{product_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>2. IFRS 9 Stage 1 / 2 / 3 Breakdown (Filter by Product Line)</h2>
    <div class="tabs">
      <button class="tab-btn active" onclick="filterStage('all', this)">All Products</button>
      <button class="tab-btn" onclick="filterStage('security_based_lending', this)">Security-Based Lending</button>
      <button class="tab-btn" onclick="filterStage('microfinance', this)">Microfinance</button>
      <button class="tab-btn" onclick="filterStage('consumer_finance', this)">Consumer Finance</button>
    </div>
    <table>
      <thead><tr><th>Product Line</th><th>IFRS 9 Stage</th><th>Loans</th><th>EAD</th><th>Weighted ECL</th><th>Coverage</th></tr></thead>
      <tbody id="stageTable">{stage_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>3. Vasicek Systematic Credit Factor &amp; Macroeconomic Calibration</h2>
    <img class="chart" src="data:image/png;base64,{b64_imgs['fig1']}" alt="Vasicek Z factor" />
    <img class="chart" src="data:image/png;base64,{b64_imgs['fig2']}" alt="PIT PD term structures" />
  </div>

  <div class="card">
    <h2>4. ECL Scenario Sensitivity &amp; Basel I / II / III Capital Reconciliation (BCBS d401)</h2>
    <img class="chart" src="data:image/png;base64,{b64_imgs['fig3']}" alt="ECL by stage and scenario" />
    <img class="chart" src="data:image/png;base64,{b64_imgs['fig4']}" alt="Basel reconciliation" />
  </div>
</main>
<script>
function filterStage(prod, btn) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#stageTable tr').forEach(row => {{
    row.style.display = (prod === 'all' || row.dataset.product === prod) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    html_path = reports_dir / "ifrs9_ecl_dashboard.html"
    html_path.write_text(html, encoding="utf-8")

    return json_path, md_path, html_path
