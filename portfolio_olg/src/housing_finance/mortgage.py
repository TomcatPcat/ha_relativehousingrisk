"""Mortgage balance, LTV, and contractual payment rules."""

from __future__ import annotations

import numpy as np
from numba import njit

# Starter LTV nodes. Origination may use points up to 0.95.
# Points above 0.95 are only for later price declines.
DEFAULT_LTV_GRID = np.array(
    [0.0, 0.50, 0.65, 0.80, 0.85, 0.90, 0.95, 1.10],
    dtype=float,
)


@njit(fastmath=True)
def balance_from_ltv(ltv, h):
    if h <= 1e-14 or ltv <= 1e-14:
        return 0.0
    return ltv * h


@njit(fastmath=True)
def ltv_from_balance(balance, h):
    if h <= 1e-14 or balance <= 1e-14:
        return 0.0
    return balance / h


@njit(fastmath=True)
def amort_years(age, payoff_age, max_amort_years):
    """Years left to the payoff age, capped at the origination horizon."""
    left = payoff_age - age
    if left <= 1e-12:
        return 0.0
    if left < max_amort_years:
        return left
    return max_amort_years


@njit(fastmath=True)
def contract_rate(ltv, r_mortgage, r_high_ltv_spread, ltv_premium):
    if ltv > ltv_premium + 1e-12:
        return r_mortgage + r_high_ltv_spread
    return r_mortgage


@njit(fastmath=True)
def annual_annuity_payment(balance, annual_rate, horizon_years):
    if balance <= 1e-14 or horizon_years <= 1e-12:
        return 0.0
    if annual_rate <= 1e-12:
        return balance / horizon_years
    growth = (1.0 + annual_rate) ** horizon_years
    return balance * annual_rate * growth / (growth - 1.0)


@njit(fastmath=True)
def period_loan_update(balance, annual_rate, horizon_years, period_years):
    """
    Apply contractual annual payments over one model period.

    Returns total cash paid, ending balance, and the annual payment.
    """
    if balance <= 1e-14:
        return 0.0, 0.0, 0.0
    # At the payoff age the remaining balance is due in full.
    if horizon_years <= 1e-12:
        return balance, 0.0, balance
    pay_annual = annual_annuity_payment(balance, annual_rate, horizon_years)
    total = 0.0
    b = balance
    n_full = int(period_years + 1e-9)
    if n_full < 1:
        n_full = 1
    for _ in range(n_full):
        if b <= 1e-14:
            break
        interest = annual_rate * b
        owed = b + interest
        paid = pay_annual if pay_annual < owed else owed
        b = owed - paid
        if b < 1e-12:
            b = 0.0
        total += paid
    return total, b, pay_annual


@njit(fastmath=True)
def sale_cash(h, ltv, tau, tau_fixed):
    """Cash released by selling the house and repaying the loan."""
    if h <= 1e-14:
        return 0.0
    proceeds = (1.0 - tau) * h - tau_fixed - balance_from_ltv(ltv, h)
    return proceeds


@njit(fastmath=True)
def purchase_cash_need(h_new, ltv_new, tau_fixed):
    """Down payment plus the fixed purchase cost."""
    if h_new <= 1e-14:
        return 0.0
    return h_new * (1.0 - ltv_new) + tau_fixed
