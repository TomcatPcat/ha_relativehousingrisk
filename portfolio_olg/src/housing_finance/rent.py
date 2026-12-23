"""Renter rent as a function of age and annual income.

The rule is the 2019 SHS weighted log fit on renters with after-tax income
at least 10,000 CAD and rent share at most 1:

    log(rent_CAD) = a(age band) + 0.363 * log(income_CAD)

Rent is an annual flow. The household budget charges that flow times the
model period length. There is no rental-size choice and no extra state.
"""

from __future__ import annotations

from typing import Union

import numpy as np

# Weighted mean 2019 SFS after-tax income, the model numeraire.
INCOME_NUMERAIRE_2019 = 74667.0378594892

# Weighted least squares on 2019 SHS renters, CAD.
RENT_ELASTICITY = 0.36307753964665795
RENT_LOG_INTERCEPT_CAD = {
    "<30": 5.480633993761644,
    "30-39": 5.495831497591869,
    "40-54": 5.314085998872479,
    "55-64": 5.195256439986464,
    "65-74": 5.265071427123695,
    "75+": 5.3865683832524995,
}

# Consumption assigned when rent cannot be paid.
DEATH_CONSUMPTION = 1e-12


def shs_age_band(age: float) -> str:
    """Map a chronological age onto the SHS reference-person age band."""
    if age < 30.0:
        return "<30"
    if age < 40.0:
        return "30-39"
    if age < 55.0:
        return "40-54"
    if age < 65.0:
        return "55-64"
    if age < 75.0:
        return "65-74"
    return "75+"


def annual_rent(
    age: float,
    y_annual: Union[float, np.ndarray],
    *,
    numeraire: float = INCOME_NUMERAIRE_2019,
) -> Union[float, np.ndarray]:
    """
    Annual rent in model units.

    ``y_annual`` is annual after-tax income in model units. The SHS fit is
    in 2019 CAD, so income is converted with ``numeraire`` and rent is
    converted back.
    """
    y = np.maximum(np.asarray(y_annual, dtype=float), 1e-8)
    y_cad = y * float(numeraire)
    intercept = RENT_LOG_INTERCEPT_CAD[shs_age_band(float(age))]
    rent_cad = np.exp(intercept + RENT_ELASTICITY * np.log(y_cad))
    rent = rent_cad / float(numeraire)
    if np.isscalar(y_annual) or (isinstance(y_annual, np.ndarray) and y_annual.ndim == 0):
        return float(rent)
    return rent


def period_rent(
    age: float,
    y_annual: Union[float, np.ndarray],
    period_years: float,
    *,
    numeraire: float = INCOME_NUMERAIRE_2019,
) -> Union[float, np.ndarray]:
    """Rent charged over one model period."""
    scale = float(period_years) if period_years and period_years > 0.0 else 1.0
    rent = annual_rent(age, y_annual, numeraire=numeraire)
    return rent * scale


def rent_by_income_grid(
    age: float,
    y_age_factor: float,
    z_grid: np.ndarray,
    period_years: float,
    *,
    numeraire: float = INCOME_NUMERAIRE_2019,
) -> np.ndarray:
    """Period rent at one age for each income state."""
    y = float(y_age_factor) * np.asarray(z_grid, dtype=float)
    return np.asarray(
        period_rent(age, y, period_years, numeraire=numeraire),
        dtype=float,
    )
