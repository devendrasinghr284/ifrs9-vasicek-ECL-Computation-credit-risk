# IFRS 9 Expected Credit Loss (ECL) Prediction Engine — Vasicek Macro Model & Basel I/II/III Regulatory Bridge

An end-to-end credit risk modeling project implementing **IFRS 9 Expected Credit Loss (ECL)** estimation across three retail lending product lines—**Security-Based Lending (SBL)**, **Microfinance**, and **Consumer Finance**—coupled with the **Vasicek Asymptotic Single Risk Factor (ASRF)** macroeconomic model and **Basel Committee on Banking Supervision (BCBS)** regulatory frameworks (**Basel I, Basel II, Basel III, and BCBS IFRS 9 Guidance `d350` / `d401`**).

---

## Core Methodology & Architecture

1. **Through-The-Cycle PD (`src/models/ttc_pd.py`)**
   - Trains product-specific logistic PD scorecards (`credit_score`, `dti_ratio`, `ltv`, `prior_delinquencies`, `collateral_type`, `facility_type`, `income_tier`, `group_lending_flag`, `business_cycle_count`) and anchors them via log-odds intercept calibration to long-run cyclical default rates.
   - Scores both **Origination TTC PD** and **Current Reporting TTC PD** for SICR evaluation.

2. **Vasicek Single-Factor Macroeconomic Model & PIT PD (`src/models/vasicek_macro.py`)**
   - Estimates empirical asset correlation $\hat{\rho}_p$ via Gaussian-Probit MLE (and compares against Basel II IRB retail correlations).
   - Extracts historical systematic risk factor $Z_{p,t}$ from quarterly default rates:
     $$Z_{p,t} = \frac{\Phi^{-1}(PD_{p,\text{TTC}}) - \sqrt{1-\rho_p}\,\Phi^{-1}(DR_{p,t})}{\sqrt{\rho_p}}$$
   - Fits OLS macroeconomic satellite regressions ($Z_{p,t} \sim \text{GDP growth, unemployment change, inflation, policy rate, equity returns}$) and projects $Z_{p,q,s}$ under **Base (50%)**, **Upside (25%)**, and **Downside (25%)** scenarios.
   - Maps TTC PD to conditional **Point-in-Time (PIT) PD term structures** and monthly survival/marginal default probabilities ($MPD_{i,m,s}$).

3. **LGD, EAD & EIR Discounted ECL Engine (`src/models/lgd.py`, `ead.py`, `ecl_engine.py`)**
   - **LGD:** Collateral-haircut & macro-stressed LTV recovery model for **Security-Based Lending**; Frye-Jacobs macro-sensitive cure + recovery workout model for **Microfinance** and **Consumer Finance**.
   - **EAD:** Level-payment annuity amortization schedules for term installment loans; Drawn + CCF $\times$ Undrawn exposure for revolving/margin facilities.
   - **Discount Rate (EIR):** Monthly discounting via loan-level Effective Interest Rate ($DF_{i,m} = (1 + r_{i,\text{month}})^{-m}$).
   - **IFRS 9 Staging (SICR):** Automated Stage 1 (12-month ECL), Stage 2 (Lifetime ECL via 30+ DPD, relative/absolute PIT PD jump, $\ge 2$ notch downgrade, or watchlist), and Stage 3 (90+ DPD / default).

4. **Basel I, Basel II, Basel III & BCBS IFRS 9 Regulatory Papers (`regulatory_papers/` & `src/regulatory/basel_capital_bridge.py`)**
   - Full regulatory library covering `bcbs04a` (Basel I), `bcbs128` (Basel II Comprehensive + Vasicek IRB), `bcbs189` & `d424` (Basel III + 72.5% output floor), `d350` (BCBS IFRS 9 ECL 11 Supervisory Principles), and `d385` / `d401` / `d432` (IFRS 9 capital treatment & 5-year CET1 phase-in).
   - Live capital reconciliation computing RWA, IRB 1-Year EL vs. IFRS 9 ECL shortfall/excess, and `d401` transitional CET1 ratios.

---

## Project Structure

```text
ifrs9_ecl_vasicek_project/
├── config/model_config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── regulatory_papers/
│   ├── README.md
│   ├── basel_1_capital_accord_1988.md
│   ├── basel_2_comprehensive_irb_2006.md
│   ├── basel_3_resilient_banking_2010_2017.md
│   ├── bcbs_ifrs9_ecl_guidance_d350.md
│   ├── bcbs_ifrs9_regulatory_treatment_d401.md
│   └── download_official_bis_pdfs.ps1
├── src/
│   ├── data_generation/generate_retail_macro_data.py
│   ├── models/{ttc_pd,vasicek_macro,lgd,ead,ecl_engine}.py
│   ├── regulatory/basel_capital_bridge.py
│   └── reporting/generate_reports.py
├── scripts/run_pipeline.py
├── tests/test_ifrs9_vasicek_pipeline.py
└── outputs/{figures,reports}/
```

---

## Quick Start

```powershell
# 1. Install dependencies (if not already synced)
uv sync --python 3.12

# 2. (Optional) Download official BCBS PDFs from bis.org
.\regulatory_papers\download_official_bis_pdfs.ps1

# 3. Run the end-to-end IFRS 9 ECL + Vasicek + Basel pipeline
.\.venv\Scripts\python.exe scripts\run_pipeline.py

# 4. Run automated unit & integration tests
.\.venv\Scripts\python.exe -m pytest -v
```
