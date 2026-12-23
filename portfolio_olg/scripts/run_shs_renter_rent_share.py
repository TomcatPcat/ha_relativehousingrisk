"""Backward-compatible entry point — prefer run_shs_housing_payment_shares.py."""

from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "run_shs_housing_payment_shares.py"),
        run_name="__main__",
    )
