"""Numba solvers for keep / adjust housing-finance problem."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .mortgage import (
    amort_years,
    annual_annuity_payment,
    balance_from_ltv,
    contract_rate,
    ltv_from_balance,
    period_loan_update,
    purchase_cash_need,
    sale_cash,
)
from .utility import bequest_u, bequest_wealth, u


@njit(fastmath=True)
def rental_housing_services(rent, r_mortgage, period_years):
    """Implied rental house: annual rent divided by the mortgage rate."""
    if rent <= 1e-14 or r_mortgage <= 1e-12:
        return 0.0
    annual_rent = rent / period_years if period_years > 1e-12 else rent
    return annual_rent / r_mortgage


@njit(fastmath=True)
def _bracket(grid, x):
    n = grid.size
    if x <= grid[0]:
        return 0, 0.0
    if x >= grid[n - 1]:
        return n - 2, 1.0
    i = np.searchsorted(grid, x) - 1
    i = max(0, min(i, n - 2))
    w = (x - grid[i]) / (grid[i + 1] - grid[i])
    return i, w


@njit(fastmath=True)
def _interp3(grid_m, grid_h, grid_ltv, V, m, h, ltv):
    """Trilinear interpolation of V[i_m, i_h, i_ltv]."""
    i_m, w_m = _bracket(grid_m, m)
    i_h, w_h = _bracket(grid_h, h)
    i_l, w_l = _bracket(grid_ltv, ltv)
    v000 = V[i_m, i_h, i_l]
    v100 = V[i_m + 1, i_h, i_l]
    v010 = V[i_m, i_h + 1, i_l]
    v110 = V[i_m + 1, i_h + 1, i_l]
    v001 = V[i_m, i_h, i_l + 1]
    v101 = V[i_m + 1, i_h, i_l + 1]
    v011 = V[i_m, i_h + 1, i_l + 1]
    v111 = V[i_m + 1, i_h + 1, i_l + 1]
    v00 = (1 - w_m) * v000 + w_m * v100
    v10 = (1 - w_m) * v010 + w_m * v110
    v01 = (1 - w_m) * v001 + w_m * v101
    v11 = (1 - w_m) * v011 + w_m * v111
    v0 = (1 - w_h) * v00 + w_h * v10
    v1 = (1 - w_h) * v01 + w_h * v11
    return (1 - w_l) * v0 + w_l * v1


@njit(fastmath=True)
def expected_continuation(
    a,
    h_end,
    ltv_end,
    i_z,
    i_r,
    V_next,
    grid_m,
    grid_h,
    grid_ltv,
    z_grid,
    Pi_z,
    Rf,
    Rh,
    Pi_r,
    delta,
    y_scale_next,
):
    """E[V(m',h',ltv',z',r')] after the house return and LTV rebuild."""
    nz = z_grid.size
    nr = Rf.size
    ev = 0.0
    b_end = balance_from_ltv(ltv_end, h_end)
    for i_zp in range(nz):
        pz = Pi_z[i_z, i_zp]
        if pz <= 0.0:
            continue
        y = y_scale_next * z_grid[i_zp]
        for i_rp in range(nr):
            pr = Pi_r[i_r, i_rp]
            if pr <= 0.0:
                continue
            m_p = Rf[i_rp] * a + y
            h_p = Rh[i_rp] * (1.0 - delta) * h_end
            ltv_p = ltv_from_balance(b_end, h_p)
            m_p = min(max(m_p, grid_m[0]), grid_m[grid_m.size - 1])
            h_p = min(max(h_p, grid_h[0]), grid_h[grid_h.size - 1])
            ltv_p = min(max(ltv_p, grid_ltv[0]), grid_ltv[grid_ltv.size - 1])
            ev += pz * pr * _interp3(
                grid_m, grid_h, grid_ltv, V_next[:, :, :, i_zp, i_rp], m_p, h_p, ltv_p
            )
    return ev


@njit(fastmath=True)
def solve_period(
    V_next,
    grid_m,
    grid_h,
    grid_ltv,
    z_grid,
    Pi_z,
    Rf,
    Rh,
    Pi_r,
    beta,
    alpha,
    rho,
    h_ubar,
    tau,
    tau_fixed,
    h_min,
    delta,
    n_c,
    y_scale_now,
    y_scale_next,
    age,
    period_years,
    r_mortgage,
    r_high_ltv_spread,
    ltv_max,
    ltv_premium,
    payoff_age,
    max_amort_years,
    pti_max,
    rent_by_z,
    housing_tax_rate,
    y_period_now,
):
    """
    Solve one age given continuation V_next[m, h, ltv, z, r].

    ``rent_by_z`` is period rent at this age for each income state. It is
    paid only when the household ends the period with ``h = 0``.
    ``housing_tax_rate`` is the period tax on the occupied house value.
    ``y_period_now`` is the age factor on period labor income. A renter may
    use only beginning-of-period wealth, cash-on-hand minus that income, to
    fund a purchase.

    Returns V, c_pol, h_pol, ltv_pol, adj_pol, die_pol.
    """
    nm = grid_m.size
    nh = grid_h.size
    nl = grid_ltv.size
    nz = z_grid.size
    nr = Rf.size

    V = np.empty((nm, nh, nl, nz, nr))
    c_pol = np.empty((nm, nh, nl, nz, nr))
    h_pol = np.empty((nm, nh, nl, nz, nr))
    ltv_pol = np.empty((nm, nh, nl, nz, nr))
    adj_pol = np.zeros((nm, nh, nl, nz, nr))
    die_pol = np.zeros((nm, nh, nl, nz, nr))

    horizon = amort_years(age, payoff_age, max_amort_years)
    can_borrow = age < payoff_age - 1e-12

    for i_m in prange(nm):
        m = grid_m[i_m]
        for i_h in range(nh):
            h = grid_h[i_h]
            for i_l in range(nl):
                ltv = grid_ltv[i_l]
                if h <= 1e-14:
                    ltv = 0.0
                balance = balance_from_ltv(ltv, h)
                rate = contract_rate(ltv, r_mortgage, r_high_ltv_spread, ltv_premium)
                pay, b_keep, _pay_annual = period_loan_update(
                    balance, rate, horizon, period_years
                )
                ltv_keep = ltv_from_balance(b_keep, h)
                for i_z in range(nz):
                    y_now = y_scale_now * z_grid[i_z]
                    for i_r in range(nr):
                        best_v = -1e300
                        best_c = 1e-12
                        best_h_end = h
                        best_ltv_end = ltv
                        best_adj = 0.0
                        best_die = 0.0
                        rent = rent_by_z[i_z]
                        h_rent = rental_housing_services(
                            rent, r_mortgage, period_years
                        )
                        y_period = y_period_now * z_grid[i_z]
                        wealth_begin = m - y_period
                        if wealth_begin < 0.0:
                            wealth_begin = 0.0

                        # ---- keep ----
                        # Owners pay the mortgage and the housing tax.
                        # Renters (h = 0) pay rent.
                        housing_cost = (
                            pay + housing_tax_rate * h if h > 1e-14 else rent
                        )
                        cash_keep = m - housing_cost
                        if cash_keep > 1e-10:
                            for ic in range(n_c):
                                c = (ic + 1) / n_c * cash_keep
                                a = cash_keep - c
                                if a < -1e-12:
                                    continue
                                a = max(a, 0.0)
                                cont = expected_continuation(
                                    a,
                                    h,
                                    ltv_keep,
                                    i_z,
                                    i_r,
                                    V_next,
                                    grid_m,
                                    grid_h,
                                    grid_ltv,
                                    z_grid,
                                    Pi_z,
                                    Rf,
                                    Rh,
                                    Pi_r,
                                    delta,
                                    y_scale_next,
                                )
                                h_keep = h if h > 1e-14 else h_rent
                                val = u(c, h_keep, alpha, rho, h_ubar) + beta * cont
                                if val > best_v:
                                    best_v = val
                                    best_c = c
                                    best_h_end = h
                                    best_ltv_end = ltv_keep
                                    best_adj = 0.0
                                    best_die = 0.0
                        elif cash_keep >= -1e-10:
                            cont = expected_continuation(
                                0.0,
                                h,
                                ltv_keep,
                                i_z,
                                i_r,
                                V_next,
                                grid_m,
                                grid_h,
                                grid_ltv,
                                z_grid,
                                Pi_z,
                                Rf,
                                Rh,
                                Pi_r,
                                delta,
                                y_scale_next,
                            )
                            h_keep = h if h > 1e-14 else h_rent
                            best_v = u(1e-12, h_keep, alpha, rho, h_ubar) + beta * cont
                            best_c = 1e-12
                            best_h_end = h
                            best_ltv_end = ltv_keep
                            best_die = 0.0

                        # ---- adjust ----
                        liquid = m + sale_cash(h, ltv, tau, tau_fixed)
                        if liquid > 1e-10:
                            for i_hn in range(nh):
                                h_new = grid_h[i_hn]
                                if h_new > 1e-14 and h_new + 1e-12 < h_min:
                                    continue
                                for i_ln in range(nl):
                                    ltv_new = grid_ltv[i_ln]
                                    if h_new <= 1e-14:
                                        if i_ln != 0:
                                            continue
                                        ltv_new = 0.0
                                        pay_new = 0.0
                                        ltv_after = 0.0
                                    else:
                                        if (not can_borrow) and ltv_new > 1e-12:
                                            continue
                                        if ltv_new > ltv_max + 1e-12:
                                            continue
                                        b_new = balance_from_ltv(ltv_new, h_new)
                                        rate_new = contract_rate(
                                            ltv_new,
                                            r_mortgage,
                                            r_high_ltv_spread,
                                            ltv_premium,
                                        )
                                        pay_annual = annual_annuity_payment(
                                            b_new, rate_new, horizon
                                        )
                                        if pay_annual > pti_max * y_now + 1e-12:
                                            continue
                                        pay_new, b_after, _pay_a = period_loan_update(
                                            b_new, rate_new, horizon, period_years
                                        )
                                        ltv_after = ltv_from_balance(b_after, h_new)
                                    need = purchase_cash_need(h_new, ltv_new, tau_fixed)
                                    if h_new <= 1e-14:
                                        need = need + rent
                                    else:
                                        need = need + pay_new + housing_tax_rate * h_new
                                        # A renter funds the down payment and
                                        # fixed purchase cost from beginning
                                        # wealth, not from current labor income.
                                        if h <= 1e-14:
                                            purchase_cost = purchase_cash_need(
                                                h_new, ltv_new, tau_fixed
                                            )
                                            if purchase_cost > wealth_begin + 1e-12:
                                                continue
                                    rest = liquid - need
                                    h_flow = h_new if h_new > 1e-14 else h_rent
                                    if rest < -1e-12:
                                        continue
                                    rest = max(rest, 0.0)
                                    if rest <= 1e-10:
                                        c = 1e-12
                                        a = 0.0
                                        cont = expected_continuation(
                                            a,
                                            h_new,
                                            ltv_after,
                                            i_z,
                                            i_r,
                                            V_next,
                                            grid_m,
                                            grid_h,
                                            grid_ltv,
                                            z_grid,
                                            Pi_z,
                                            Rf,
                                            Rh,
                                            Pi_r,
                                            delta,
                                            y_scale_next,
                                        )
                                        val = u(c, h_flow, alpha, rho, h_ubar) + beta * cont
                                        if val > best_v:
                                            best_v = val
                                            best_c = c
                                            best_h_end = h_new
                                            best_ltv_end = ltv_new
                                            best_adj = 1.0
                                            best_die = 0.0
                                        continue
                                    for ic in range(n_c):
                                        c = (ic + 1) / n_c * rest
                                        a = rest - c
                                        if a < -1e-12:
                                            continue
                                        a = max(a, 0.0)
                                        cont = expected_continuation(
                                            a,
                                            h_new,
                                            ltv_after,
                                            i_z,
                                            i_r,
                                            V_next,
                                            grid_m,
                                            grid_h,
                                            grid_ltv,
                                            z_grid,
                                            Pi_z,
                                            Rf,
                                            Rh,
                                            Pi_r,
                                            delta,
                                            y_scale_next,
                                        )
                                        val = u(c, h_flow, alpha, rho, h_ubar) + beta * cont
                                        if val > best_v:
                                            best_v = val
                                            best_c = c
                                            best_h_end = h_new
                                            best_ltv_end = ltv_new
                                            best_adj = 1.0
                                            best_die = 0.0

                        if best_v < -1e299:
                            # Payment and sale are both infeasible: surrender the
                            # house and write off the loan. The household then
                            # occupies rental housing and must pay rent.
                            cash_rent = m - rent
                            if cash_rent > 1e-10 or (cash_rent >= -1e-10 and rent <= 1e-12):
                                best_c = max(cash_rent, 1e-12)
                                best_h_end = 0.0
                                best_ltv_end = 0.0
                                best_adj = 1.0
                                best_die = 0.0
                                cont = expected_continuation(
                                    0.0,
                                    0.0,
                                    0.0,
                                    i_z,
                                    i_r,
                                    V_next,
                                    grid_m,
                                    grid_h,
                                    grid_ltv,
                                    z_grid,
                                    Pi_z,
                                    Rf,
                                    Rh,
                                    Pi_r,
                                    delta,
                                    y_scale_next,
                                )
                                best_v = u(best_c, h_rent, alpha, rho, h_ubar) + beta * cont
                            else:
                                # Rent exceeds cash-on-hand: die, consume nearly
                                # nothing, and liquidate assets.
                                best_c = 1e-12
                                best_h_end = 0.0
                                best_ltv_end = 0.0
                                best_adj = 1.0
                                best_die = 1.0
                                best_v = u(best_c, 0.0, alpha, rho, h_ubar)

                        V[i_m, i_h, i_l, i_z, i_r] = best_v
                        c_pol[i_m, i_h, i_l, i_z, i_r] = best_c
                        h_pol[i_m, i_h, i_l, i_z, i_r] = best_h_end
                        ltv_pol[i_m, i_h, i_l, i_z, i_r] = best_ltv_end
                        adj_pol[i_m, i_h, i_l, i_z, i_r] = best_adj
                        die_pol[i_m, i_h, i_l, i_z, i_r] = best_die

    return V, c_pol, h_pol, ltv_pol, adj_pol, die_pol


@njit(fastmath=True)
def solve_terminal(
    grid_m,
    grid_h,
    grid_ltv,
    z_grid,
    Rf,
    Rh,
    alpha,
    rho,
    h_ubar,
    tau,
    tau_fixed,
    n_c,
    bequest_phi,
    bequest_k,
    rent_by_z,
    housing_tax_rate,
    r_mortgage,
    period_years,
):
    """Last period: sell housing, repay the loan, choose c vs bequest."""
    nm = grid_m.size
    nh = grid_h.size
    nl = grid_ltv.size
    nz = z_grid.size
    nr = Rf.size
    V = np.empty((nm, nh, nl, nz, nr))
    c_pol = np.empty((nm, nh, nl, nz, nr))
    h_pol = np.zeros((nm, nh, nl, nz, nr))
    ltv_pol = np.zeros((nm, nh, nl, nz, nr))
    adj_pol = np.ones((nm, nh, nl, nz, nr))
    die_pol = np.zeros((nm, nh, nl, nz, nr))
    for i_m in range(nm):
        for i_h in range(nh):
            h = grid_h[i_h]
            for i_l in range(nl):
                ltv = 0.0 if h <= 1e-14 else grid_ltv[i_l]
                balance = balance_from_ltv(ltv, h)
                for i_z in range(nz):
                    rent = rent_by_z[i_z] if h <= 1e-14 else 0.0
                    h_flow = (
                        h
                        if h > 1e-14
                        else rental_housing_services(rent_by_z[i_z], r_mortgage, period_years)
                    )
                    tax = housing_tax_rate * h if h > 1e-14 else 0.0
                    X = (
                        bequest_wealth(grid_m[i_m], h, tau, tau_fixed, balance)
                        - rent
                        - tax
                    )
                    died = 0.0
                    if h <= 1e-14 and X < -1e-10:
                        # Rent exceeds cash-on-hand.
                        c_star = 1e-12
                        val = u(c_star, 0.0, alpha, rho, h_ubar)
                        died = 1.0
                    else:
                        X = max(X, 1e-12)
                        if bequest_phi <= 0.0:
                            c_star = X
                            val = u(c_star, h_flow, alpha, rho, h_ubar)
                        else:
                            best_v = -1e300
                            c_star = X
                            for ic in range(n_c):
                                c = (ic + 1) / n_c * X
                                W = X - c
                                if W < -1e-12:
                                    continue
                                W = max(W, 0.0)
                                val_c = u(c, h_flow, alpha, rho, h_ubar) + bequest_u(
                                    W, bequest_phi, bequest_k, rho
                                )
                                if val_c > best_v:
                                    best_v = val_c
                                    c_star = c
                            for c in (1e-12, X):
                                W = max(X - c, 0.0)
                                val_c = u(max(c, 1e-12), h_flow, alpha, rho, h_ubar) + bequest_u(
                                    W, bequest_phi, bequest_k, rho
                                )
                                if val_c > best_v:
                                    best_v = val_c
                                    c_star = max(c, 1e-12)
                            val = best_v
                    for i_r in range(nr):
                        V[i_m, i_h, i_l, i_z, i_r] = val
                        c_pol[i_m, i_h, i_l, i_z, i_r] = c_star
                        die_pol[i_m, i_h, i_l, i_z, i_r] = died
    return V, c_pol, h_pol, ltv_pol, adj_pol, die_pol
