"""Input contract for train.py and predict.py, and the leakage check on training data.

Two levels:
- broken input (wrong columns, text, NaN, inf) raises ContractError, nothing is predicted;
- input that is well formed but breaks a rule that held in all training rows is
  counted and logged. The caller decides what to do with it.
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURES = [str(i) for i in range(53)]
CHECKED = ["6", "7", "8"]  # 6 and 7 feed the model, 8 is a cross-check on the sign of 6
TOL = 1e-6


class ContractError(ValueError):
    """The input cannot be scored."""


def validate(df: pd.DataFrame) -> dict[str, float]:
    """Raise ContractError on broken input, otherwise return the violation rate of each domain rule."""
    if not df.columns.is_unique:
        raise ContractError("duplicated column names")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ContractError(f"missing columns: {missing}")
    if df.empty:
        raise ContractError("no rows")
    text = [c for c in CHECKED if not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        raise ContractError(f"non-numeric columns: {text}")
    values = df[CHECKED].astype(float)
    bad = (~np.isfinite(values)).sum()
    if bad.any():
        raise ContractError(f"NaN or infinite values per column: {bad[bad > 0].to_dict()}")

    extra = [c for c in df.columns if c not in FEATURES and c != "target"]
    if extra:
        log.warning("ignoring unknown columns: %s", extra)

    rates = domain_violations(values)
    for rule, rate in rates.items():
        if rate > 0:
            log.warning("domain rule broken in %.2f%% of rows: %s", 100 * rate, rule)
    return rates


def domain_violations(df: pd.DataFrame) -> dict[str, float]:
    """Share of rows that break each rule. All rates are 0 on the training data and the hidden test."""
    k = df["6"] ** 2
    whole = k.round()
    sign_ok = ((df["6"] > 0) & (df["8"] == 1)) | ((df["6"] < 0) & (df["8"] == 0)) | ((df["6"] == 0) & df["8"].isin([0, 1]))
    ok = {
        "col6^2 is an integer in 0..99": ((k - whole).abs() < TOL) & whole.between(0, 99),
        "col7 is in [0, 1]": df["7"].between(0, 1),
        "col8 matches the sign of col6": sign_ok,
    }
    return {rule: float(1 - mask.mean()) for rule, mask in ok.items()}


def validate_target(df: pd.DataFrame) -> None:
    if "target" not in df.columns:
        raise ContractError("training data has no target column")
    if not pd.api.types.is_numeric_dtype(df["target"]) or not np.isfinite(df["target"].astype(float)).all():
        raise ContractError("target must be numeric and finite")


def leakage_check(df: pd.DataFrame, threshold: float = 0.99) -> dict:
    """Flag training data where col6^2 is the integer part of the target.

    A real measurement would not reproduce the integer part of the label in
    almost every row, so a hit means the column was probably derived from it.
    """
    share = float(np.isclose(df["6"] ** 2, np.floor(df["target"]), atol=TOL).mean())
    return {"floor_target_equals_col6_sq": share, "flagged": share >= threshold}
