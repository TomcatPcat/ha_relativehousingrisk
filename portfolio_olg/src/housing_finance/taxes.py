"""Return taxes on financial and housing gross returns.

``HousingFinanceParams.tau`` remains the **housing adjustment transaction cost**.
``tau_m`` / ``tau_h`` tax the **excess** financial / housing return:

    R_net = 1 + (R - 1) * (1 - tau_·(…))

Both are callables (or scalars / None→0). State-dependent capital-gains /
primary-residence / mortgage rules are deferred — see project todos.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]
TaxRateFn = Callable[..., ArrayLike]


def zero_return_tax(**_kwargs: Any) -> float:
    """Default: no tax on financial or housing returns."""
    return 0.0


def resolve_tax_fn(fn: Optional[Union[TaxRateFn, float, int]]) -> TaxRateFn:
    """Normalize None / scalar / callable into a tax-rate function."""
    if fn is None:
        return zero_return_tax
    if callable(fn):
        return fn  # type: ignore[return-value]
    rate = float(fn)

    def _const(**_kwargs: Any) -> float:
        return rate

    return _const


def after_tax_gross_return(R: ArrayLike, tau: ArrayLike) -> np.ndarray:
    """
    After-tax gross return when ``tau`` taxes the excess return ``R - 1``.

    ``R_net = 1 + (R - 1) * (1 - tau)``.
    """
    R_arr = np.asarray(R, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)
    return 1.0 + (R_arr - 1.0) * (1.0 - tau_arr)


def effective_return_grids(
    Rf: np.ndarray,
    Rh: np.ndarray,
    tau_m: Optional[Union[TaxRateFn, float]] = None,
    tau_h: Optional[Union[TaxRateFn, float]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build after-tax ``Rf``, ``Rh`` grids for DP / simulation.

    Tax callables are evaluated per return-state index with
    ``asset``, ``i_r``, and ``R`` kwargs (wealth/mortgage args reserved).
    """
    tm = resolve_tax_fn(tau_m)
    th = resolve_tax_fn(tau_h)
    Rf = np.asarray(Rf, dtype=float).ravel()
    Rh = np.asarray(Rh, dtype=float).ravel()
    Rf_net = np.empty_like(Rf)
    Rh_net = np.empty_like(Rh)
    for i in range(Rf.size):
        tau_i = float(tm(asset="m", i_r=i, R=float(Rf[i])))
        Rf_net[i] = float(after_tax_gross_return(Rf[i], tau_i))
    for i in range(Rh.size):
        tau_i = float(th(asset="h", i_r=i, R=float(Rh[i])))
        Rh_net[i] = float(after_tax_gross_return(Rh[i], tau_i))
    return Rf_net, Rh_net
