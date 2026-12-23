"""Housing + financial life-cycle model (ConSav-style namespaces, Numba VFI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional, Sequence, Union

import numpy as np

from ..age_grid import (
    chronological_ages,
    compound_ar1_annual_to_period,
    period_years,
    scale_beta_annual_to_period,
    scale_delta_annual_to_period,
    scale_return_params_to_period,
)
from ..returns_ca import CanadaReturnParams, JointReturnChain, discretize_canada_returns
from . import solve as solve_mod
from .income_age import build_age_income_factors, sfs_net_income_g
from .mortgage import DEFAULT_LTV_GRID
from .rent import INCOME_NUMERAIRE_2019, rent_by_income_grid
from .taxes import effective_return_grids, resolve_tax_fn, zero_return_tax


def _rouwenhorst_income(rho: float, sigma: float, n: int) -> tuple:
    from ..ar1_returns import RouwenhorstAR1, _stationary_dist

    ar = RouwenhorstAR1(rho=rho, sigma=sigma, n=n)
    x, Pi = ar.discretize()
    z = np.exp(x)
    dist = _stationary_dist(Pi)
    z = z / float(dist @ z)
    return z, Pi


@dataclass
class HousingFinanceParams:
    """
    Life-cycle parameters.

    ``T`` periods always span chronological ages ``[age_min, age_max]`` with
    equal spacing. Annual placeholders (``beta``, ``delta``, income AR(1),
    ``returns``) are compounded to the model period length
    ``(age_max - age_min) / (T - 1)`` years inside ``HousingFinanceModel``.
    """

    # Ages 25 through 80 in one-year steps.
    T: int = 56
    age_min: float = 25.0
    age_max: float = 80.0
    # Annual placeholders (compounded to period frequency in the model)
    beta: float = 0.96
    alpha: float = 0.7
    rho: float = 2.0
    h_ubar: float = 0.05
    tau: float = 0.06
    # Fixed transaction cost and minimum owned house, in mean-2019-income units.
    # 5,000 CAD and 150,000 CAD at the 2019 mean after-tax income of 74,667 CAD.
    tau_fixed: float = 0.0670
    h_min: float = 2.009
    delta: float = 0.02
    # Mortgage contract. Rates are annual placeholders.
    r_mortgage: float = 0.05
    r_high_ltv_spread: float = 0.02
    ltv_max: float = 0.95
    ltv_premium: float = 0.80
    payoff_age: float = 60.0
    max_amort_years: float = 25.0
    # Starter payment screen on current after-tax income.
    pti_max: float = 0.40
    # Annual tax on the value of the occupied house. Scaled by period length.
    housing_tax: float = 0.01
    ltv_grid: Optional[Union[np.ndarray, Sequence[float]]] = None
    # Wealth grids: defaults cover above weighted SFS p95 of financial /
    # housing net worth in mean-2019-income units (~m≈20.7, h≈13.1).
    Nm: int = 28
    Nh: int = 20
    m_max: float = 22.0
    h_max: float = 14.0
    Nz: int = 3
    rho_z: float = 0.9
    sigma_z: float = 0.15
    returns: CanadaReturnParams = field(default_factory=CanadaReturnParams)
    n_c: int = 12
    simN: int = 2_000
    sim_seed: int = 1
    # Log age-income profile g_t of length T.
    # None → SFS 11283 net-income g(age), interpolated onto the model ages.
    age_income_profile: Optional[Union[np.ndarray, Sequence[float]]] = None
    # De Nardi warm-glow bequest (phi=0 → consume all at terminal age)
    bequest_phi: float = 0.0
    bequest_k: float = 1e-4
    # Tax on excess financial / housing returns (callable or scalar; default 0).
    # Signature: tau_*(*, asset, i_r, R, **kwargs) -> rate in [0, 1].
    # Distinct from ``tau`` (housing adjustment transaction cost).
    tau_m: object = None
    tau_h: object = None


class HousingFinanceModel:
    """Life-cycle PE model with liquid financial wealth and housing in utility."""

    def __init__(
        self,
        params: Optional[HousingFinanceParams] = None,
        return_chain: Optional[JointReturnChain] = None,
        *,
        scale_annual_to_period: bool = True,
    ):
        self.par = params or HousingFinanceParams()
        par = self.par
        self.ages = chronological_ages(par.T, par.age_min, par.age_max)
        self.period_years = (
            period_years(par.T, par.age_min, par.age_max) if par.T >= 2 else 0.0
        )
        self.scale_annual_to_period = scale_annual_to_period

        dy = self.period_years if (scale_annual_to_period and par.T >= 2) else 1.0
        self.beta_period = (
            scale_beta_annual_to_period(par.beta, dy) if scale_annual_to_period else par.beta
        )
        self.delta_period = (
            scale_delta_annual_to_period(par.delta, dy)
            if scale_annual_to_period
            else par.delta
        )
        if scale_annual_to_period and par.T >= 2:
            self.rho_z_period, self.sigma_z_period = compound_ar1_annual_to_period(
                par.rho_z, par.sigma_z, dy
            )
            period_returns = scale_return_params_to_period(par.returns, dy)
        else:
            self.rho_z_period, self.sigma_z_period = par.rho_z, par.sigma_z
            period_returns = par.returns

        self.returns_period = period_returns
        self.return_chain = return_chain or discretize_canada_returns(period_returns)
        self.sol = SimpleNamespace()
        self.sim = SimpleNamespace()
        self._build_grids()

    def _build_grids(self) -> None:
        par = self.par
        self.grid_m = par.m_max * (np.linspace(0, 1, par.Nm) ** 1.5)
        # Keep nodes below h_min so inherited houses and later depreciation
        # remain on the state grid. New purchases still require h >= h_min.
        self.grid_h = par.h_max * (np.linspace(0, 1, par.Nh) ** 1.5)
        if par.ltv_grid is None:
            self.grid_ltv = np.asarray(DEFAULT_LTV_GRID, dtype=float)
        else:
            self.grid_ltv = np.asarray(par.ltv_grid, dtype=float)
        self.z_grid, self.Pi_z = _rouwenhorst_income(
            self.rho_z_period, self.sigma_z_period, par.Nz
        )
        self.Rf_pretax = np.asarray(self.return_chain.Rf, dtype=float).copy()
        self.Rh_pretax = np.asarray(self.return_chain.Rh, dtype=float).copy()
        self.tau_m_fn = resolve_tax_fn(getattr(par, "tau_m", None))
        self.tau_h_fn = resolve_tax_fn(getattr(par, "tau_h", None))
        self.Rf, self.Rh = effective_return_grids(
            self.Rf_pretax,
            self.Rh_pretax,
            self.tau_m_fn,
            self.tau_h_fn,
        )
        self.Pi_r = self.return_chain.Pi
        profile = par.age_income_profile
        if profile is None:
            profile = sfs_net_income_g(self.ages)
        self.y_age_factor = build_age_income_factors(self.ages, profile=profile)
        self.g_age = np.log(np.maximum(self.y_age_factor, 1e-300))
        # Annual income scale stays in y_age_factor. The budget receives that
        # annual flow times the model period length.
        self.income_period_scale = (
            float(self.period_years)
            if (self.scale_annual_to_period and par.T >= 2)
            else 1.0
        )
        self.y_period_factor = self.y_age_factor * self.income_period_scale
        # Annual housing-tax rate, scaled to the model period like rent.
        self.housing_tax_period = float(par.housing_tax) * float(
            self.income_period_scale
        )
        # Period rent at each age and income state. Charged only when h_end = 0.
        self.rent_period = np.vstack(
            [
                rent_by_income_grid(
                    float(self.ages[t]),
                    float(self.y_age_factor[t]),
                    self.z_grid,
                    self.income_period_scale,
                    numeraire=INCOME_NUMERAIRE_2019,
                )
                for t in range(par.T)
            ]
        )

    def solve(self) -> None:
        par = self.par
        T = par.T
        nl = int(self.grid_ltv.size)
        shape = (T, par.Nm, par.Nh, nl, par.Nz, self.Rf.size)
        V = np.zeros(shape)
        c_pol = np.zeros(shape)
        h_pol = np.zeros(shape)
        ltv_pol = np.zeros(shape)
        adj_pol = np.zeros(shape)
        die_pol = np.zeros(shape)

        Vt, ct, ht, lt, at, dt = solve_mod.solve_terminal(
            self.grid_m,
            self.grid_h,
            self.grid_ltv,
            self.z_grid,
            self.Rf,
            self.Rh,
            par.alpha,
            par.rho,
            par.h_ubar,
            par.tau,
            par.tau_fixed,
            par.n_c,
            par.bequest_phi,
            par.bequest_k,
            self.rent_period[T - 1],
            float(self.housing_tax_period),
            par.r_mortgage,
            float(self.period_years) if self.period_years > 0.0 else 1.0,
        )
        V[T - 1] = Vt
        c_pol[T - 1] = ct
        h_pol[T - 1] = ht
        ltv_pol[T - 1] = lt
        adj_pol[T - 1] = at
        die_pol[T - 1] = dt

        for t in range(T - 2, -1, -1):
            Vt, ct, ht, lt, at, dt = solve_mod.solve_period(
                V[t + 1],
                self.grid_m,
                self.grid_h,
                self.grid_ltv,
                self.z_grid,
                self.Pi_z,
                self.Rf,
                self.Rh,
                self.Pi_r,
                self.beta_period,
                par.alpha,
                par.rho,
                par.h_ubar,
                par.tau,
                par.tau_fixed,
                par.h_min,
                self.delta_period,
                par.n_c,
                float(self.y_age_factor[t]),
                float(self.y_period_factor[t + 1]),
                float(self.ages[t]),
                float(self.period_years),
                par.r_mortgage,
                par.r_high_ltv_spread,
                par.ltv_max,
                par.ltv_premium,
                par.payoff_age,
                par.max_amort_years,
                par.pti_max,
                self.rent_period[t],
                float(self.housing_tax_period),
                float(self.y_period_factor[t]),
            )
            V[t] = Vt
            c_pol[t] = ct
            h_pol[t] = ht
            ltv_pol[t] = lt
            adj_pol[t] = at
            die_pol[t] = dt

        self.sol.V = V
        self.sol.c = c_pol
        self.sol.h_end = h_pol
        self.sol.ltv_end = ltv_pol
        self.sol.adj = adj_pol
        self.sol.die = die_pol

    def simulate(
        self,
        wealth_vol_kappa: float = 0.0,
        wealth_vol_norm: float = 5.0,
        *,
        initial=None,
        distribution=None,
        seed=None,
        n=None,
    ) -> None:
        from .simulate import simulate_cohort

        if not hasattr(self.sol, "c"):
            raise RuntimeError("Call solve() before simulate()")
        out = simulate_cohort(
            self,
            initial=initial,
            distribution=distribution,
            seed=seed,
            n=n,
            wealth_vol_kappa=wealth_vol_kappa,
            wealth_vol_norm=wealth_vol_norm,
        )
        for k, v in out.items():
            setattr(self.sim, k, v)
        self.sim.ages = self.ages.copy()
        self.sim.period_years = self.period_years

    def simulate_panel(
        self,
        n_periods: int,
        *,
        initial=None,
        distribution=None,
        on_terminal: str = "replace_young",
        seed=None,
        n=None,
        wealth_vol_kappa: float = 0.0,
        wealth_vol_norm: float = 5.0,
    ) -> None:
        from .simulate import simulate_panel

        if not hasattr(self.sol, "c"):
            raise RuntimeError("Call solve() before simulate_panel()")
        out = simulate_panel(
            self,
            n_periods=n_periods,
            initial=initial,
            distribution=distribution,
            on_terminal=on_terminal,  # type: ignore[arg-type]
            seed=seed,
            n=n,
            wealth_vol_kappa=wealth_vol_kappa,
            wealth_vol_norm=wealth_vol_norm,
        )
        self.sim.panel = SimpleNamespace(
            **{k: v for k, v in out.items() if not isinstance(v, str)}
        )
        self.sim.panel_on_terminal = out.get("on_terminal")
