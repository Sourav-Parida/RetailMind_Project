"""Shared Day 21 helper: load transactions."""

from pathlib import Path

import pandas as pd


def load_transactions(path):
    """Read Online Retail II transactions; each row is an invoice line, not live stock."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Online Retail II file not found: {path}")
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    data = pd.concat(sheets.values(), ignore_index=True)
    data.columns = [str(c).strip().lower().replace(" ", "") for c in data.columns]
    missing = {"invoice", "stockcode", "description", "quantity", "invoicedate"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = data.fillna("")
    data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce").fillna(0)
    return data
