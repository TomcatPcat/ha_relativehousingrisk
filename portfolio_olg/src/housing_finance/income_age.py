"""Deterministic age component of labor income.

Default profile is the SFS 11283 Deaton–Paxson net-income level for the
1990–1995 cohort in 2019, converted to model units by the 2019 all-household
mean after-tax income. Pass an explicit length-T array on
``HousingFinanceParams.age_income_profile`` to override with log age effects
(zeros restore a flat profile at the old age-25 pin).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

# Annual ages 25..80: columns age, g, exp_g, log_level, income_cad.
_SFS_NET_INCOME_CSV = (
    Path(__file__).resolve().parents[2] / "params" / "age_income_profile_sfs11283.csv"
)
# 1990–1995 cohort, age about 25 in 2019, plus the 2019 year effect.
# log_level is the APC prediction at the average cohort and a zero year effect.
INCOME_COHORT_2019 = "1990-1995"
INCOME_YEAR_2019 = 2019


def inc_age_deterministic(age: float) -> float:
    """
    Deterministic log-income age component g(age).

    Fallback when the SFS profile file is missing. Otherwise the model uses
    ``sfs_net_income_g``.

    Total log income: log y = g(age) + log z.
    """
    return 0.0


def sfs_net_income_cad(ages: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """
    Interpolate the 2019 young-cohort net-income level, in 2019 CAD.

    ``income_cad`` is the APC age profile shifted to the 1990–1995 cohort and
    the 2019 year effect. Ages outside 25–80 keep the endpoint value.
    """
    ages = np.asarray(ages, dtype=float).ravel()
    if not _SFS_NET_INCOME_CSV.is_file():
        raise FileNotFoundError(
            f"SFS net-income age profile not found: {_SFS_NET_INCOME_CSV}"
        )
    table = np.genfromtxt(_SFS_NET_INCOME_CSV, delimiter=",", names=True)
    if "income_cad" not in (table.dtype.names or ()):
        raise ValueError("SFS income profile missing income_cad")
    return np.interp(ages, table["age"], table["income_cad"]).astype(float)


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
    *,
    numeraire: Optional[float] = None,
) -> np.ndarray:
    """
    Annual income scale so that y = factor * z.

    With no override, the factor is the 2019 young-cohort dollar profile
    divided by ``numeraire``. An explicit ``profile`` is still a log age
    effect, and the factor is exp(g).
    """
    if profile is None:
        from .rent import INCOME_NUMERAIRE_2019

        scale = float(INCOME_NUMERAIRE_2019 if numeraire is None else numeraire)
        try:
            return sfs_net_income_cad(ages) / scale
        except FileNotFoundError:
            return np.ones(np.asarray(ages).size, dtype=float)
    g = build_age_income_log_profile(ages, profile=profile)
    return np.exp(g)
