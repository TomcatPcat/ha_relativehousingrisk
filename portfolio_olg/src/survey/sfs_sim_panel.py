"""Build a long SFS household panel for simulation initial conditions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from .sfs_age_impute import AgeImputer, DEFAULT_TRAIN_YEARS
from .sfs_income import add_income_measures, harmonize_mie_age_band
from .units import (
    DEFAULT_NUMERAIRE_YEAR,
    DEFAULT_PRICE_BASE_YEAR,
    IncomeNumeraire,
    income_numeraire_from_sfs,
    scale_columns_to_model_units,
)
from .weighted import wquantile

# Slim simulation-facing identity
_IDENTITY_COLS = (
    "famid",
    "year",
    "weight",
    "age",
    "agegrp",
    "agegrp_scheme",
    "age_hat",
    "age_imputed",
    "age_impute_method",
    "age_band",
    "owner",
)

# Survey state (scaled to model units when model_units=True)
_STATE_COLS = (
    "housing_net",
    "financial_net",
    "inc_net",
    "inc_gross",
    "nw",
    "debt_mort_princ_res_val",
    "debt_mort_oth_real_est_val",
    "housing_debt",
)

_MODEL_SCALE_COLS = (
    "housing_net",
    "financial_net",
    "inc_net",
    "inc_gross",
    "nw",
    "debt_mort_princ_res_val",
    "debt_mort_oth_real_est_val",
    "housing_debt",
)


def wealth_grid_max_from_panel(
    panel: pd.DataFrame,
    *,
    q: float = 0.95,
    buffer: float = 1.05,
    m_col: str = "m",
    h_col: str = "h",
    weight_col: str = "weight",
) -> dict:
    """
    Suggest ``m_max`` / ``h_max`` covering above weighted wealth quantiles.

    Returns empirical quantiles and ceiled grid maxima
    ``ceil(quantile * buffer)`` so the top grid node sits above the target.
    """
    if m_col not in panel.columns or h_col not in panel.columns:
        raise KeyError(f"panel needs '{m_col}' and '{h_col}'")
    if weight_col in panel.columns:
        w = pd.to_numeric(panel[weight_col], errors="coerce").to_numpy(dtype=float)
    else:
        w = np.ones(len(panel), dtype=float)
    m = pd.to_numeric(panel[m_col], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(panel[h_col], errors="coerce").to_numpy(dtype=float)
    m_q = float(wquantile(m, w, q))
    h_q = float(wquantile(h, w, q))
    if not np.isfinite(m_q) or not np.isfinite(h_q):
        raise ValueError("could not compute finite wealth quantiles")
    m_max = float(math.ceil(m_q * buffer))
    h_max = float(math.ceil(h_q * buffer))
    return {
        "q": float(q),
        "buffer": float(buffer),
        "m_q": m_q,
        "h_q": h_q,
        "m_max": m_max,
        "h_max": h_max,
    }


def income_to_i_z(
    income: np.ndarray,
    z_grid: np.ndarray,
) -> np.ndarray:
    """Map scaled labor income onto nearest Rouwenhorst ``z`` index."""
    y = np.asarray(income, dtype=float).ravel()
    z = np.asarray(z_grid, dtype=float).ravel()
    if z.size == 0:
        raise ValueError("z_grid is empty")
    i_z = np.empty(y.size, dtype=int)
    z_mean_idx = int(np.argmin(np.abs(z - 1.0)))
    for i, yi in enumerate(y):
        if not np.isfinite(yi) or yi <= 0:
            i_z[i] = z_mean_idx
        else:
            i_z[i] = int(np.argmin(np.abs(z - yi)))
    return i_z


def _stationary_draw(Pi: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw indices from the stationary distribution of a Markov matrix."""
    Pi = np.asarray(Pi, dtype=float)
    # Left eigenvector for eigenvalue 1
    w, v = np.linalg.eig(Pi.T)
    k = int(np.argmin(np.abs(w - 1.0)))
    dist = np.real(v[:, k])
    dist = np.maximum(dist, 0.0)
    s = dist.sum()
    if s <= 0:
        dist = np.ones(Pi.shape[0]) / Pi.shape[0]
    else:
        dist = dist / s
    return rng.choice(Pi.shape[0], size=n, p=dist)


def build_sfs_sim_panel(
    df: pd.DataFrame,
    *,
    age_imputer: Optional[AgeImputer] = None,
    train_years: Sequence[int] = DEFAULT_TRAIN_YEARS,
    age_grid: Optional[np.ndarray] = None,
    z_grid: Optional[np.ndarray] = None,
    Pi_r: Optional[np.ndarray] = None,
    random_state: int = 0,
    numeraire: Optional[IncomeNumeraire] = None,
    numeraire_year: int = DEFAULT_NUMERAIRE_YEAR,
    price_base_year: int = DEFAULT_PRICE_BASE_YEAR,
    model_units: bool = True,
    post_tax_income: bool = True,
) -> pd.DataFrame:
    """
    One-row-per-household panel mapped into model primitives.

    Concept map
    -----------
    - ``m`` ← ``financial_net``
    - ``h`` ← ``housing_net``
    - income for ``i_z`` ← ``inc_net`` if ``post_tax_income`` else ``inc_gross``
      (market / before-tax)

    Expects ``df`` from :func:`load_sfs` in ``price_base_year`` CAD. With
    ``model_units``, dollar columns are divided by mean 2019 ``inc_net``.
    """
    work = df.copy()
    if "age_band" not in work.columns:
        work = add_income_measures(work) if "inc_net_hh" not in work.columns else work
        if "age_band" not in work.columns:
            work["age_band"] = harmonize_mie_age_band(work)

    if age_imputer is None:
        age_imputer = AgeImputer(train_years=tuple(train_years), random_state=random_state)
        age_imputer.fit(work)
    work = age_imputer.transform(work, rng=np.random.default_rng(random_state))

    if "age_band" not in work.columns or work["age_band"].isna().any():
        tmp = work.copy()
        if "age" in tmp.columns:
            tmp["age"] = tmp["age"].where(tmp["age"].notna(), tmp["age_hat"])
        else:
            tmp["age"] = tmp["age_hat"]
        work["age_band"] = harmonize_mie_age_band(tmp)

    income_col = "inc_net" if post_tax_income else "inc_gross"
    if income_col not in work.columns:
        raise KeyError(
            f"post_tax_income={post_tax_income} requires column '{income_col}'"
        )

    if numeraire is None and model_units:
        numeraire = income_numeraire_from_sfs(
            work,
            year=numeraire_year,
            price_base_year=price_base_year,
        )

    if model_units and numeraire is not None:
        work = scale_columns_to_model_units(
            work,
            [c for c in _MODEL_SCALE_COLS if c in work.columns],
            numeraire,
            suffix_cad="_cad2019",
        )

    cols = [c for c in _IDENTITY_COLS + _STATE_COLS if c in work.columns]
    for c in _MODEL_SCALE_COLS:
        cad = f"{c}_cad2019"
        if cad in work.columns:
            cols.append(cad)
    seen = set()
    ordered = []
    for c in cols:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    panel = work[ordered].copy()

    # Concept map into model primitives (clip at 0 for grid feasibility)
    fin = pd.to_numeric(panel["financial_net"], errors="coerce")
    hou = pd.to_numeric(panel["housing_net"], errors="coerce")
    panel["m"] = fin.clip(lower=0.0)
    panel["h"] = hou.clip(lower=0.0)
    panel["income_for_z"] = pd.to_numeric(panel[income_col], errors="coerce")
    panel["post_tax_income"] = bool(post_tax_income)

    if z_grid is not None:
        panel["i_z"] = income_to_i_z(panel["income_for_z"].to_numpy(), z_grid)
    else:
        panel["i_z"] = pd.Series(pd.NA, index=panel.index, dtype="Int64")

    rng = np.random.default_rng(random_state)
    if Pi_r is not None:
        panel["i_r"] = _stationary_draw(Pi_r, len(panel), rng)
    else:
        panel["i_r"] = pd.Series(pd.NA, index=panel.index, dtype="Int64")

    if age_grid is not None:
        ages = pd.to_numeric(panel["age_hat"], errors="coerce").to_numpy()
        grid = np.asarray(age_grid, dtype=float)
        t_age = np.full(len(panel), -1, dtype=int)
        ok = np.isfinite(ages)
        if ok.any() and grid.size:
            for i in np.where(ok)[0]:
                t_age[i] = int(np.argmin(np.abs(grid - ages[i])))
        panel["t_age"] = t_age
        panel.loc[~ok, "t_age"] = pd.NA
    else:
        panel["t_age"] = pd.Series(pd.NA, index=panel.index, dtype="Int64")

    if numeraire is not None:
        panel.attrs["income_numeraire"] = numeraire.to_dict()
        panel.attrs["price_base_year"] = int(price_base_year)
        panel.attrs["units"] = "mean_inc_net" if model_units else f"{price_base_year}_CAD"
    panel.attrs["post_tax_income"] = bool(post_tax_income)
    panel.attrs["concept_map"] = {
        "m": "financial_net",
        "h": "housing_net",
        "income_for_z": income_col,
    }

    return panel.reset_index(drop=True)


def export_sfs_sim_panel(
    panel: pd.DataFrame,
    out_dir: Union[str, Path],
    *,
    parquet_name: str = "sfs_sim_panel.parquet",
    csv_sample_name: str = "sfs_sim_panel_sample.csv",
    sample_n: int = 500,
    numeraire: Optional[IncomeNumeraire] = None,
) -> dict:
    """Write parquet + small CSV sample (+ numeraire JSON); return paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / parquet_name
    csv_path = out_dir / csv_sample_name
    try:
        panel.to_parquet(parquet_path, index=False)
    except (ImportError, ValueError) as exc:
        parquet_path = out_dir / parquet_name.replace(".parquet", ".csv")
        panel.to_csv(parquet_path, index=False)
        parquet_note = f"parquet unavailable ({exc}); wrote CSV instead"
    else:
        parquet_note = "ok"
    panel.head(sample_n).to_csv(csv_path, index=False)

    num_path = None
    meta = numeraire or (
        IncomeNumeraire(**panel.attrs["income_numeraire"])
        if isinstance(panel.attrs.get("income_numeraire"), dict)
        else None
    )
    if meta is not None:
        num_path = meta.save(out_dir / "sfs_income_numeraire.json")

    return {
        "panel": str(parquet_path),
        "sample": str(csv_path),
        "numeraire": str(num_path) if num_path else None,
        "n": len(panel),
        "parquet_status": parquet_note,
    }
