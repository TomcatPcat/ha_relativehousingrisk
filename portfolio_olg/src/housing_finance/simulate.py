"""Simulate housing-finance cohorts and mixed-age panels."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Literal, Optional, Union

import numpy as np

from .initial import InitialDistribution, InitialSample
from .mortgage import (
    amort_years,
    balance_from_ltv,
    contract_rate,
    ltv_from_balance,
    period_loan_update,
    purchase_cash_need,
    sale_cash,
)
from .rent import DEATH_CONSUMPTION

if TYPE_CHECKING:
    from .model import HousingFinanceModel

OnTerminal = Literal["replace_young", "exit"]


def _nearest_index(grid: np.ndarray, x: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(grid, x)
    idx = np.clip(idx, 1, grid.size - 1)
    left = grid[idx - 1]
    right = grid[idx]
    pick_left = np.abs(x - left) <= np.abs(x - right)
    return np.where(pick_left, idx - 1, idx)


def _resolve_initial(
    model: "HousingFinanceModel",
    *,
    n: int,
    initial: Optional[InitialSample],
    distribution: Optional[InitialDistribution],
    rng: np.random.Generator,
    force_young: bool,
    mixed_ages: bool,
) -> InitialSample:
    par = model.par
    Nz = par.Nz
    Nr = int(model.Rf.size)
    if initial is not None:
        sample = initial.copy()
        if sample.N != n:
            raise ValueError(f"initial sample N={sample.N} != requested n={n}")
        if force_young or sample.t_age is None:
            sample.t_age = np.zeros(n, dtype=int)
        sample.validate_bounds(Nz=Nz, Nr=Nr, T=par.T)
        return sample
    dist = distribution or InitialDistribution(mixed_ages=mixed_ages)
    if force_young:
        dist = replace(dist, mixed_ages=False)
    sample = dist.draw(n, rng, Nz=Nz, Nr=Nr, T=par.T)
    sample.validate_bounds(Nz=Nz, Nr=Nr, T=par.T)
    return sample


def _draw_next_states(
    i_z: np.ndarray,
    i_r: np.ndarray,
    Pi_z_cdf: np.ndarray,
    Pi_r_cdf: np.ndarray,
    rng: np.random.Generator,
) -> tuple:
    N = i_z.size
    u_z = rng.random(N)
    u_r = rng.random(N)
    i_zp = np.empty(N, dtype=int)
    i_rp = np.empty(N, dtype=int)
    for i in range(N):
        i_zp[i] = int(np.searchsorted(Pi_z_cdf[i_z[i]], u_z[i]))
        i_rp[i] = int(np.searchsorted(Pi_r_cdf[i_r[i]], u_r[i]))
    return i_zp, i_rp


def _labor_income(
    model: "HousingFinanceModel",
    t_age: np.ndarray,
    i_z: np.ndarray,
) -> np.ndarray:
    """Annual y = exp(g(age)) * z at each agent's life-cycle index."""
    factors = getattr(model, "y_age_factor", None)
    if factors is None:
        return model.z_grid[i_z]
    t_idx = np.clip(np.asarray(t_age, dtype=int), 0, factors.size - 1)
    return factors[t_idx] * model.z_grid[i_z]


def _period_labor_income(
    model: "HousingFinanceModel",
    t_age: np.ndarray,
    i_z: np.ndarray,
) -> np.ndarray:
    """Labor income received over one model period."""
    scale = float(getattr(model, "income_period_scale", 1.0))
    return _labor_income(model, t_age, i_z) * scale


def _labor_income_next(
    model: "HousingFinanceModel",
    t_age_next: np.ndarray,
    i_zp: np.ndarray,
) -> np.ndarray:
    return _labor_income(model, t_age_next, i_zp)


def _cash_on_hand(
    model: "HousingFinanceModel",
    m_assets: np.ndarray,
    t_age: np.ndarray,
    i_z: np.ndarray,
) -> np.ndarray:
    """First-period cash-on-hand: initial liquid wealth plus period labor income."""
    return np.asarray(m_assets, dtype=float) + _period_labor_income(model, t_age, i_z)


def _policies_at_ages(
    model: "HousingFinanceModel",
    t_age: np.ndarray,
    m: np.ndarray,
    h: np.ndarray,
    ltv: np.ndarray,
    i_z: np.ndarray,
    i_r: np.ndarray,
    alive: np.ndarray,
) -> tuple:
    """Look up c, h_end, adj for heterogeneous life-cycle ages."""
    N = m.size
    i_m = _nearest_index(model.grid_m, m)
    i_h = _nearest_index(model.grid_h, h)
    i_l = _nearest_index(model.grid_ltv, ltv)
    c = np.zeros(N)
    h_end = np.zeros(N)
    ltv_end = np.zeros(N)
    adj = np.zeros(N)
    die = np.zeros(N)
    die_pol = getattr(model.sol, "die", None)
    for i in range(N):
        if not alive[i]:
            continue
        t = int(t_age[i])
        c[i] = model.sol.c[t, i_m[i], i_h[i], i_l[i], i_z[i], i_r[i]]
        h_end[i] = model.sol.h_end[t, i_m[i], i_h[i], i_l[i], i_z[i], i_r[i]]
        ltv_end[i] = model.sol.ltv_end[t, i_m[i], i_h[i], i_l[i], i_z[i], i_r[i]]
        adj[i] = model.sol.adj[t, i_m[i], i_h[i], i_l[i], i_z[i], i_r[i]]
        if die_pol is not None:
            die[i] = die_pol[t, i_m[i], i_h[i], i_l[i], i_z[i], i_r[i]]
    return c, h_end, ltv_end, adj, die


def _keep_payment(
    model: "HousingFinanceModel",
    age: float,
    h: float,
    ltv: float,
) -> float:
    par = model.par
    balance = balance_from_ltv(ltv, h)
    rate = contract_rate(
        ltv, par.r_mortgage, par.r_high_ltv_spread, par.ltv_premium
    )
    horizon = amort_years(age, par.payoff_age, par.max_amort_years)
    pay, _b_end, _pay_annual = period_loan_update(
        balance, rate, horizon, model.period_years
    )
    return float(pay)


def _period_rent(
    model: "HousingFinanceModel",
    t_age: np.ndarray,
    i_z: np.ndarray,
) -> np.ndarray:
    """Period rent for each agent at the current age and income state."""
    rent = getattr(model, "rent_period", None)
    N = np.asarray(t_age).size
    if rent is None:
        return np.zeros(N, dtype=float)
    t_idx = np.clip(np.asarray(t_age, dtype=int), 0, rent.shape[0] - 1)
    z_idx = np.clip(np.asarray(i_z, dtype=int), 0, rent.shape[1] - 1)
    return np.asarray(rent[t_idx, z_idx], dtype=float)


def _liquid_saving(
    model: "HousingFinanceModel",
    t_age: np.ndarray,
    m: np.ndarray,
    h: np.ndarray,
    ltv: np.ndarray,
    c: np.ndarray,
    h_end: np.ndarray,
    ltv_end: np.ndarray,
    adj: np.ndarray,
    alive: np.ndarray,
    die: Optional[np.ndarray] = None,
    rent: Optional[np.ndarray] = None,
) -> np.ndarray:
    par = model.par
    N = m.size
    a = np.zeros(N)
    died = np.zeros(N, dtype=bool) if die is None else np.asarray(die) > 0.5
    rent_due = np.zeros(N) if rent is None else np.asarray(rent, dtype=float)
    for i in range(N):
        if not alive[i] or died[i]:
            continue
        rent_i = rent_due[i] if h_end[i] <= 1e-14 else 0.0
        tax_rate = float(getattr(model, "housing_tax_period", 0.0))
        tax_i = tax_rate * h_end[i] if h_end[i] > 1e-14 else 0.0
        if adj[i] > 0.5:
            liquid = m[i] + sale_cash(h[i], ltv[i], par.tau, par.tau_fixed)
            need = purchase_cash_need(h_end[i], ltv_end[i], par.tau_fixed)
            pay_new = 0.0
            if h_end[i] > 1e-14 and ltv_end[i] > 1e-14:
                age = float(model.ages[int(t_age[i])])
                pay_new = _keep_payment(model, age, h_end[i], ltv_end[i])
            a[i] = max(liquid - need - pay_new - rent_i - tax_i - c[i], 0.0)
        else:
            age = float(model.ages[int(t_age[i])])
            pay = _keep_payment(model, age, h[i], ltv[i]) if h[i] > 1e-14 else 0.0
            a[i] = max(m[i] - pay - rent_i - tax_i - c[i], 0.0)
    return a


def _next_ltv(
    model: "HousingFinanceModel",
    age: float,
    h: float,
    ltv: float,
    h_end: float,
    ltv_end: float,
    adj: float,
    h_next: float,
) -> float:
    """Rebuild next-period LTV from the post-payment balance and new house value."""
    if adj > 0.5:
        # The purchase-year payment is made in the origination period.
        if h_end > 1e-14 and ltv_end > 1e-14:
            par = model.par
            balance = balance_from_ltv(ltv_end, h_end)
            rate = contract_rate(
                ltv_end, par.r_mortgage, par.r_high_ltv_spread, par.ltv_premium
            )
            horizon = amort_years(age, par.payoff_age, par.max_amort_years)
            _pay, b_end, _annual = period_loan_update(
                balance, rate, horizon, model.period_years
            )
        else:
            b_end = 0.0
    else:
        par = model.par
        balance = balance_from_ltv(ltv, h)
        rate = contract_rate(
            ltv, par.r_mortgage, par.r_high_ltv_spread, par.ltv_premium
        )
        horizon = amort_years(age, par.payoff_age, par.max_amort_years)
        _pay, b_end, _annual = period_loan_update(
            balance, rate, horizon, model.period_years
        )
    return float(ltv_from_balance(b_end, h_next))


def simulate_cohort(
    model: "HousingFinanceModel",
    *,
    initial: Optional[InitialSample] = None,
    distribution: Optional[InitialDistribution] = None,
    seed: Optional[int] = None,
    n: Optional[int] = None,
    wealth_vol_kappa: float = 0.0,
    wealth_vol_norm: float = 5.0,
) -> Dict[str, Union[np.ndarray, float]]:
    """
    Simulate one birth cohort through the full life cycle ``t=0,...,T-1``.

    Initial states come from ``initial``, else ``distribution.draw``, else the
    default young-cohort ``InitialDistribution``.
    """
    par = model.par
    rng = np.random.default_rng(par.sim_seed if seed is None else seed)
    N = int(n if n is not None else (initial.N if initial is not None else par.simN))
    T = par.T

    sample = _resolve_initial(
        model,
        n=N,
        initial=initial,
        distribution=distribution,
        rng=rng,
        force_young=True,
        mixed_ages=False,
    )
    t_age0 = (
        sample.t_age.copy()
        if sample.t_age is not None
        else np.zeros(N, dtype=int)
    )
    # First period: endow initial wealth plus that period's labor income.
    m = _cash_on_hand(model, sample.m, t_age0, sample.i_z)
    h = sample.h.copy()
    ltv = sample.ltv.copy()
    ltv[h <= 0.0] = 0.0
    i_z = sample.i_z.copy()
    i_r = sample.i_r.copy()
    alive = np.ones(N, dtype=bool)
    weight = (
        sample.weight.copy()
        if sample.weight is not None
        else np.ones(N, dtype=float)
    )

    c_path = np.full((T, N), np.nan)
    m_path = np.full((T, N), np.nan)
    h_path = np.full((T, N), np.nan)
    ltv_path = np.full((T, N), np.nan)
    a_path = np.full((T, N), np.nan)
    y_path = np.full((T, N), np.nan)
    adj_path = np.full((T, N), np.nan)
    nw_path = np.full((T, N), np.nan)
    rent_path = np.full((T, N), np.nan)
    die_path = np.zeros((T, N), dtype=bool)
    alive_path = np.zeros((T, N), dtype=bool)
    Rf_path = np.full((T, N), np.nan)
    Rh_path = np.full((T, N), np.nan)

    Pi_z_cdf = np.cumsum(model.Pi_z, axis=1)
    Pi_r_cdf = np.cumsum(model.Pi_r, axis=1)
    delta = getattr(model, "delta_period", par.delta)

    for t in range(T):
        t_age = np.full(N, t, dtype=int)
        y = _labor_income(model, t_age, i_z)
        rent = _period_rent(model, t_age, i_z)
        alive_path[t] = alive
        m_path[t] = np.where(alive, m, np.nan)
        h_path[t] = np.where(alive, h, np.nan)
        ltv_path[t] = np.where(alive, ltv, np.nan)
        y_path[t] = np.where(alive, y, np.nan)
        nw_path[t] = np.where(alive, m + h - ltv * h, np.nan)
        Rf_path[t] = np.where(alive, model.Rf[i_r], np.nan)
        Rh_path[t] = np.where(alive, model.Rh[i_r], np.nan)

        c, h_end, ltv_end, adj, die = _policies_at_ages(
            model, t_age, m, h, ltv, i_z, i_r, alive
        )
        died = alive & (die > 0.5)
        c = np.where(died, DEATH_CONSUMPTION, c)
        h_end = np.where(died, 0.0, h_end)
        ltv_end = np.where(died, 0.0, ltv_end)
        rent_paid = np.where(alive & ~died & (h_end <= 1e-14), rent, 0.0)
        a = _liquid_saving(
            model, t_age, m, h, ltv, c, h_end, ltv_end, adj, alive, die, rent
        )
        c_path[t] = np.where(alive, c, np.nan)
        a_path[t] = np.where(alive, a, np.nan)
        adj_path[t] = np.where(alive, adj, np.nan)
        rent_path[t] = np.where(alive, rent_paid, np.nan)
        die_path[t] = died

        if t == T - 1:
            break

        alive = alive & ~died
        i_zp, i_rp = _draw_next_states(i_z, i_r, Pi_z_cdf, Pi_r_cdf, rng)
        Rf = model.Rf[i_rp].copy()
        Rh = model.Rh[i_rp]
        if wealth_vol_kappa > 0:
            W = np.maximum(m + h, 1e-8)
            mult = 1.0 + wealth_vol_kappa * (W / wealth_vol_norm)
            mean_f = float(np.mean(model.Rf))
            Rf = mean_f + mult * (Rf - mean_f)
            Rf = np.maximum(Rf, 0.01)

        m_next = Rf * a + _period_labor_income(model, np.full(N, t + 1, dtype=int), i_zp)
        h_next = Rh * (1.0 - delta) * h_end
        ltv_next = np.zeros(N)
        age = float(model.ages[t])
        for i in range(N):
            if not alive[i]:
                continue
            ltv_next[i] = _next_ltv(
                model, age, h[i], ltv[i], h_end[i], ltv_end[i], adj[i], h_next[i]
            )
        m = np.where(alive, np.clip(m_next, model.grid_m[0], model.grid_m[-1] * 1.5), m)
        h = np.where(alive, np.clip(h_next, model.grid_h[0], model.grid_h[-1] * 1.5), h)
        ltv = np.where(alive, np.clip(ltv_next, model.grid_ltv[0], model.grid_ltv[-1]), ltv)
        i_z = np.where(alive, i_zp, i_z)
        i_r = np.where(alive, i_rp, i_r)

    return {
        "c": c_path,
        "m": m_path,
        "h": h_path,
        "ltv": ltv_path,
        "a": a_path,
        "y": y_path,
        "adj": adj_path,
        "rent": rent_path,
        "die": die_path,
        "net_worth": nw_path,
        "Rf_realized": Rf_path,
        "Rh_realized": Rh_path,
        "alive": alive_path,
        "t_age": np.tile(np.arange(T)[:, None], (1, N)),
        "chronological_age": np.tile(model.ages[:, None], (1, N)),
        "weight": weight,
    }


def simulate_panel(
    model: "HousingFinanceModel",
    *,
    n_periods: int,
    initial: Optional[InitialSample] = None,
    distribution: Optional[InitialDistribution] = None,
    on_terminal: OnTerminal = "replace_young",
    seed: Optional[int] = None,
    n: Optional[int] = None,
    wealth_vol_kappa: float = 0.0,
    wealth_vol_norm: float = 5.0,
) -> Dict[str, Union[np.ndarray, float, str]]:
    """
    Simulate a mixed-age cross-section for ``n_periods`` calendar steps.

    Each agent carries a life-cycle index ``t_age`` and uses the corresponding
    policy. When an agent reaches the terminal age:

    - ``replace_young``: redraw a young agent (default; keeps N fixed)
    - ``exit``: mark dead (paths become NaN afterward)
    """
    if on_terminal not in ("replace_young", "exit"):
        raise ValueError("on_terminal must be 'replace_young' or 'exit'")
    if n_periods < 1:
        raise ValueError("n_periods must be >= 1")

    par = model.par
    rng = np.random.default_rng(par.sim_seed if seed is None else seed)
    N = int(n if n is not None else (initial.N if initial is not None else par.simN))
    T = par.T

    sample = _resolve_initial(
        model,
        n=N,
        initial=initial,
        distribution=distribution or InitialDistribution(mixed_ages=True),
        rng=rng,
        force_young=False,
        mixed_ages=True,
    )
    if sample.t_age is None:
        sample.t_age = rng.integers(0, T, size=N)

    t_age = sample.t_age.copy()
    m = _cash_on_hand(model, sample.m, t_age, sample.i_z)
    h = sample.h.copy()
    ltv = sample.ltv.copy()
    ltv[h <= 0.0] = 0.0
    i_z = sample.i_z.copy()
    i_r = sample.i_r.copy()
    alive = np.ones(N, dtype=bool)
    weight = (
        sample.weight.copy()
        if sample.weight is not None
        else np.ones(N, dtype=float)
    )

    c_path = np.full((n_periods, N), np.nan)
    m_path = np.full((n_periods, N), np.nan)
    h_path = np.full((n_periods, N), np.nan)
    ltv_path = np.full((n_periods, N), np.nan)
    a_path = np.full((n_periods, N), np.nan)
    y_path = np.full((n_periods, N), np.nan)
    adj_path = np.full((n_periods, N), np.nan)
    nw_path = np.full((n_periods, N), np.nan)
    rent_path = np.full((n_periods, N), np.nan)
    die_path = np.zeros((n_periods, N), dtype=bool)
    Rf_path = np.full((n_periods, N), np.nan)
    Rh_path = np.full((n_periods, N), np.nan)
    t_age_path = np.full((n_periods, N), -1, dtype=int)
    chron_path = np.full((n_periods, N), np.nan)
    alive_path = np.zeros((n_periods, N), dtype=bool)

    Pi_z_cdf = np.cumsum(model.Pi_z, axis=1)
    Pi_r_cdf = np.cumsum(model.Pi_r, axis=1)
    delta = getattr(model, "delta_period", par.delta)
    young_dist = InitialDistribution(mixed_ages=False)

    for k in range(n_periods):
        alive_path[k] = alive
        t_age_path[k] = t_age
        chron_path[k] = np.where(alive, model.ages[np.clip(t_age, 0, T - 1)], np.nan)

        m_path[k] = np.where(alive, m, np.nan)
        h_path[k] = np.where(alive, h, np.nan)
        ltv_path[k] = np.where(alive, ltv, np.nan)
        y = _labor_income(model, t_age, i_z)
        rent = _period_rent(model, t_age, i_z)
        y_path[k] = np.where(alive, y, np.nan)
        nw_path[k] = np.where(alive, m + h - ltv * h, np.nan)
        Rf_path[k] = np.where(alive, model.Rf[i_r], np.nan)
        Rh_path[k] = np.where(alive, model.Rh[i_r], np.nan)

        c, h_end, ltv_end, adj, die = _policies_at_ages(
            model, t_age, m, h, ltv, i_z, i_r, alive
        )
        died = alive & (die > 0.5)
        c = np.where(died, DEATH_CONSUMPTION, c)
        h_end = np.where(died, 0.0, h_end)
        ltv_end = np.where(died, 0.0, ltv_end)
        rent_paid = np.where(alive & ~died & (h_end <= 1e-14), rent, 0.0)
        a = _liquid_saving(
            model, t_age, m, h, ltv, c, h_end, ltv_end, adj, alive, die, rent
        )
        c_path[k] = np.where(alive, c, np.nan)
        a_path[k] = np.where(alive, a, np.nan)
        adj_path[k] = np.where(alive, adj, np.nan)
        rent_path[k] = np.where(alive, rent_paid, np.nan)
        die_path[k] = died
        alive = alive & ~died

        if k == n_periods - 1:
            break

        # Transition only living agents that are not at terminal age yet
        continue_mask = alive & (t_age < T - 1)
        terminal_mask = alive & (t_age >= T - 1)

        i_zp, i_rp = _draw_next_states(i_z, i_r, Pi_z_cdf, Pi_r_cdf, rng)
        Rf = model.Rf[i_rp].copy()
        Rh = model.Rh[i_rp]
        if wealth_vol_kappa > 0:
            W = np.maximum(m + h, 1e-8)
            mult = 1.0 + wealth_vol_kappa * (W / wealth_vol_norm)
            mean_f = float(np.mean(model.Rf))
            Rf = mean_f + mult * (Rf - mean_f)
            Rf = np.maximum(Rf, 0.01)

        t_next = t_age + 1
        m_next = Rf * a + _period_labor_income(model, t_next, i_zp)
        h_next = Rh * (1.0 - delta) * h_end
        ltv_next = np.zeros(N)
        for i in range(N):
            if not continue_mask[i]:
                continue
            age = float(model.ages[int(t_age[i])])
            ltv_next[i] = _next_ltv(
                model, age, h[i], ltv[i], h_end[i], ltv_end[i], adj[i], h_next[i]
            )
        m_next = np.clip(m_next, model.grid_m[0], model.grid_m[-1] * 1.5)
        h_next = np.clip(h_next, model.grid_h[0], model.grid_h[-1] * 1.5)
        ltv_next = np.clip(ltv_next, model.grid_ltv[0], model.grid_ltv[-1])

        # Age continuing agents
        m = np.where(continue_mask, m_next, m)
        h = np.where(continue_mask, h_next, h)
        ltv = np.where(continue_mask, ltv_next, ltv)
        i_z = np.where(continue_mask, i_zp, i_z)
        i_r = np.where(continue_mask, i_rp, i_r)
        t_age = np.where(continue_mask, t_age + 1, t_age)

        # Handle terminal agents
        if np.any(terminal_mask):
            if on_terminal == "exit":
                alive = alive & ~terminal_mask
            else:
                n_rep = int(terminal_mask.sum())
                repl = young_dist.draw(
                    n_rep, rng, Nz=par.Nz, Nr=int(model.Rf.size), T=T
                )
                idxs = np.where(terminal_mask)[0]
                m[idxs] = _cash_on_hand(
                    model,
                    repl.m,
                    np.zeros(n_rep, dtype=int),
                    repl.i_z,
                )
                h[idxs] = repl.h
                ltv[idxs] = repl.ltv
                ltv[idxs[h[idxs] <= 0.0]] = 0.0
                i_z[idxs] = repl.i_z
                i_r[idxs] = repl.i_r
                t_age[idxs] = 0
                weight[idxs] = (
                    repl.weight
                    if repl.weight is not None
                    else np.ones(n_rep, dtype=float)
                )

    return {
        "c": c_path,
        "m": m_path,
        "h": h_path,
        "ltv": ltv_path,
        "a": a_path,
        "y": y_path,
        "adj": adj_path,
        "rent": rent_path,
        "die": die_path,
        "net_worth": nw_path,
        "Rf_realized": Rf_path,
        "Rh_realized": Rh_path,
        "alive": alive_path,
        "t_age": t_age_path,
        "chronological_age": chron_path,
        "weight": weight,
        "on_terminal": on_terminal,
        "n_periods": float(n_periods),
    }
