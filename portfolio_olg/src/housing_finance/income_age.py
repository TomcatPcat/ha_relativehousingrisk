"""Deterministic age component of labor income.

Default profile is the SFS 11283 Deaton–Paxson log net-income age effect,
pinned so g(25) = 0. Pass an explicit length-T array on
``HousingFinanceParams.age_income_profile`` to override (zeros restore a flat profile).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

# Annual ages 25..80: columns age, g, exp_g, log_level.
_SFS_NET_INCOME_CSV = (
    Path(__file__).resolve().parents[2] / "params" / "age_income_profile_sfs11283.csv"
)


def inc_age_deterministic(age: float) -> float:
    """
    Deterministic log-income age component g(age).

    Fallback when the SFS profile file is missing. Otherwise the model uses
    ``sfs_net_income_g``.

    Total log income: log y = g(age) + log z.
    """
    return 0.0


def sfs_net_income_g(ages: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """
    Interpolate SFS 11283 net-income log age effects onto ``ages``.

    Stored g is g(age) - g(25) on integer ages 25 through 80 (2019 CAD,
    Deaton–Paxson, degree-3 polynomial). Ages outside that range keep the
    endpoint value.
    """
    ages = np.asarray(ages, dtype=float).ravel()
    if not _SFS_NET_INCOME_CSV.is_file():
        raise FileNotFoundError(
            f"SFS net-income age profile not found: {_SFS_NET_INCOME_CSV}"
        )
    table = np.loadtxt(_SFS_NET_INCOME_CSV, delimiter=",", skiprows=1)
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError(f"unexpected profile table shape {table.shape}")
    return np.interp(ages, table[:, 0], table[:, 1]).astype(float)


def build_age_income_log_profile(
    ages: np.ndarray,
    profile: Optional[Union[np.ndarray, Sequence[float]]] = None,
) -> np.ndarray:
    """
    Log age factors g(age) of length T.

    If ``profile`` is given, it must have length T and is interpreted as
    **log** income age effects g_t (not levels). If it is omitted, use the
    SFS net-income profile interpolated onto ``ages``.
    """
    ages = np.asarray(ages, dtype=float).ravel()
    T = ages.size
    if profile is None:
        try:
            return sfs_net_income_g(ages)
        except FileNotFoundError:
            return np.array([inc_age_deterministic(float(a)) for a in ages], dtype=float)
    g = np.asarray(profile, dtype=float).ravel()
    if g.size != T:
        raise ValueError(f"age_income_profile length {g.size} != T={T}")
    return g


def build_age_income_factors(
    ages: np.ndarray,
    profile: Optional[Union[np.ndarray, Sequence[float]]] = None,
) -> np.ndarray:
    """Multiplicative factors exp(g(age)) so that y = factor * z."""
    g = build_age_income_log_profile(ages, profile=profile)
    return np.exp(g)
