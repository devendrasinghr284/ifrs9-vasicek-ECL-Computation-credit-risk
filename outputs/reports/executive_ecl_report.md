# IFRS 9 Expected Credit Loss (ECL) & Vasicek Macroeconomic Risk Report

## 1. Executive Portfolio Summary
- **Total Reporting Accounts:** 11,000
- **Total Drawn Balance:** $125,088,813.87
- **Total Initial EAD:** $143,227,806.81
- **Probability-Weighted IFRS 9 ECL:** $2,122,568.54 (**1.48%** of EAD)
- **Scenario ECL Totals:** Upside = $945,869.23 | Base = $1,260,803.26 | Downside = $5,022,798.94

## 2. TTC PD Scorecard Validation & Vasicek Macro Calibration
| Product Line | Val AUC | Val Gini | Val KS | Long-Run TTC PD | MLE Vasicek ρ | Basel IRB ρ | Macro Satellite R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Security-Based Lending | 0.7197 | 0.4393 | 0.5007 | 1.44% | 0.1593 | 0.1085 | 0.8072 |
| Microfinance | 0.7960 | 0.5921 | 0.4551 | 4.80% | 0.0613 | 0.0542 | 0.7932 |
| Consumer Finance | 0.7692 | 0.5384 | 0.4492 | 3.09% | 0.0992 | 0.0400 | 0.9008 |

## 3. IFRS 9 ECL Attribution by Product Line
| Product Line | Loans | EAD ($) | Mean TTC PD | Mean 12m PIT PD | Mean PIT LGD | Mean EIR | Weighted ECL ($) | Coverage % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Consumer Finance | 4,000 | $35,357,709.21 | 4.28% | 5.13% | 57.65% | 16.49% | $1,335,656.84 | 3.78% |
| Microfinance | 4,500 | $6,850,744.18 | 7.27% | 7.95% | 57.20% | 21.31% | $264,222.39 | 3.86% |
| Security-Based Lending | 2,500 | $101,019,353.42 | 3.64% | 3.60% | 8.09% | 8.34% | $522,689.31 | 0.52% |

## 4. Basel I / II / III & BCBS d401 IFRS 9 Capital Reconciliation
- **Basel I RWA (`bcbs04a`):** $92,080,658.80
- **Basel II Vasicek IRB RWA (`bcbs128`):** $51,183,420.69
- **Basel III Revised SA RWA (`d424`):** $57,660,236.86
- **Basel III 72.5% Output Floor RWA (`d424`):** $41,803,671.73 (Binding: False)
- **Basel II/III IRB 1-Year Expected Loss vs. Total IFRS 9 ECL:** IRB EL = $2,685,060.08 vs. ECL = $2,122,568.54 (CET1 Shortfall Deduction = $562,491.54)
- **BCBS `d401` CET1 Ratio Impact:** Pre-IFRS 9 = 13.50% -> Fully Loaded SA = 10.77% | Fully Loaded IRB = 13.50%