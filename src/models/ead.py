"""Exposure at Default (EAD) amortization schedule and Credit Conversion Factor (CCF) engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_product_ead_matrix(
    sub_df: pd.DataFrame,
    product_line: str,
    config: dict[str, Any],
) -> np.ndarray:
    """
    Build monthly EAD path (n_loans x max_months) over remaining maturity.
    - Term installment loans follow exact level-payment annuity amortization.
    - Revolving / margin lines include drawn balance + CCF * undrawn limit.
    - Defaulted accounts (dpd > 90 or default_flag == 1) hold current drawn exposure in m=1.
    """
    max_months = int(config["project"]["max_projection_months"])
    ead_cfg = config["product_lines"][product_line]["ead_params"]
    ccf = float(ead_cfg["revolving_ccf"])
    accrued_months = float(ead_cfg["accrued_interest_months"])

    n_loans = len(sub_df)
    ead_mat = np.zeros((n_loans, max_months), dtype=float)

    drawn = sub_df["drawn_amount"].to_numpy(dtype=float)
    limit = sub_df["credit_limit"].to_numpy(dtype=float)
    eir_annual = sub_df["eir_annual"].to_numpy(dtype=float)
    r_month = np.power(1.0 + eir_annual, 1.0 / 12.0) - 1.0
    rem_term = np.clip(sub_df["remaining_term_months"].to_numpy(dtype=int), 1, max_months)
    facility_type = sub_df["facility_type"].astype(str).to_numpy()
    is_revolving = np.isin(facility_type, ["revolving_margin", "revolving_line"])
    is_defaulted = (sub_df["dpd"].to_numpy(dtype=int) > int(config["sicr_rules"]["stage3_dpd_threshold"])) | (
        sub_df["default_flag"].to_numpy(dtype=int) == 1
    )

    undrawn = np.maximum(0.0, limit - drawn)
    interest_buffer_factor = 1.0 + r_month * accrued_months

    for i in range(n_loans):
        horizon = int(rem_term[i])
        if is_defaulted[i]:
            ead_mat[i, 0] = drawn[i]
            continue

        if is_revolving[i]:
            rev_ead = (drawn[i] + ccf * undrawn[i]) * interest_buffer_factor[i]
            ead_mat[i, :horizon] = rev_ead
        else:
            rm = float(r_month[i])
            bal = float(drawn[i])
            if rm > 1e-8:
                pmt = bal * (rm / (1.0 - np.power(1.0 + rm, -horizon)))
            else:
                pmt = bal / horizon

            for m in range(horizon):
                ead_mat[i, m] = max(0.0, bal * interest_buffer_factor[i])
                bal = max(0.0, bal * (1.0 + rm) - pmt)

    return ead_mat
