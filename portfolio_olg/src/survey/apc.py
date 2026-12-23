"""Deaton–Paxson age–period–cohort fit for cohort-by-year moments.

Age, birth cohort, and survey year are nearly collinear (age ≈ year − birth).
The Deaton–Paxson normalization puts any linear time trend into age and cohort
by forcing the year effects to sum to zero and to be orthogonal to calendar time.
Curvature in the age profile is what the cross-cohort panel identifies beyond that.

Reference: Deaton and Paxson (1994), "Intertemporal Choice and Inequality".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class DeatonPaxsonFit:
    """Weighted least squares APC with a polynomial age profile."""

    degree: int
    age_center: float
    age_scale: float
    pin_age: float
    intercept: float
    age_coefs: np.ndarray  # powers 1..degree of (age-center)/scale
    cohort_effects: dict[str, float]  # includes reference cohort at 0, then demeaned copy stored separately
    cohort_effects_demeaned: dict[str, float]
    year_effects: dict[int, float]
    years: np.ndarray
    cohorts: list[str]
    reference_cohort: str
    r2_weighted: float
    n: int
    ages_grid: np.ndarray
    log_profile: np.ndarray  # predicted log at average cohort and zero year effect
    g_profile: np.ndarray  # log_profile minus value at pin_age

    def g_at(self, ages: Sequence[float]) -> np.ndarray:
        ages = np.asarray(ages, dtype=float)
        # interpolate the stored grid (1-year nodes)
        return np.interp(ages, self.ages_grid, self.g_profile)


def _dp_year_matrix(year: np.ndarray, years: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns for free year effects under sum(pi)=0 and sum(t*pi)=0.

    Returns (design, years_free) where years_free are the unconstrained years
    (all but the last two). Last two year effects are linear functions of the free ones.
    """
    years = np.asarray(sorted(int(y) for y in years))
    n = years.size
    if n < 3:
        raise ValueError("Deaton–Paxson year normalization needs at least 3 survey years")
    t = years.astype(float)
    # Solve [1, 1; t_{n-2}, t_{n-1}] [pi_a, pi_b] = -[sum free; sum t*free]
    tail = np.array([[1.0, 1.0], [t[-2], t[-1]]], dtype=float)
    free = years[:-2]
    cols = []
    for k, yk in enumerate(free):
        rhs = np.array([-1.0, -t[k]], dtype=float)
        coef_tail = np.linalg.solve(tail, rhs)
        col = np.zeros(year.shape[0], dtype=float)
        col[year == yk] = 1.0
        col[year == years[-2]] = coef_tail[0]
        col[year == years[-1]] = coef_tail[1]
        cols.append(col)
    design = np.column_stack(cols) if cols else np.zeros((year.shape[0], 0))
    return design, free


def recover_year_effects(years: np.ndarray, free_coefs: np.ndarray) -> dict[int, float]:
    """Map free Deaton–Paxson coefficients back to a year effect for every year."""
    years = np.asarray(sorted(int(y) for y in years))
    t = years.astype(float)
    free = years[:-2]
    if free_coefs.size != free.size:
        raise ValueError("free_coefs length does not match unconstrained years")
    pi = {int(y): float(c) for y, c in zip(free, free_coefs)}
    # constraints
    sum_free = float(free_coefs.sum()) if free_coefs.size else 0.0
    sum_t = float(np.dot(t[:-2], free_coefs)) if free_coefs.size else 0.0
    tail = np.array([[1.0, 1.0], [t[-2], t[-1]]], dtype=float)
    a, b = np.linalg.solve(tail, np.array([-sum_free, -sum_t]))
    pi[int(years[-2])] = float(a)
    pi[int(years[-1])] = float(b)
    return pi


def _poly_columns(age: np.ndarray, degree: int, center: float, scale: float) -> np.ndarray:
    z = (age - center) / scale
    return np.column_stack([z ** p for p in range(1, degree + 1)])


def fit_deaton_paxson(
    df: pd.DataFrame,
    *,
    y: str = "log_y",
    age: str = "age",
    year: str = "year",
    cohort: str = "cohort",
    weight: str = "weight",
    degree: int = 4,
    age_center: float = 45.0,
    age_scale: float = 10.0,
    pin_age: float = 25.0,
    grid_min: float = 25.0,
    grid_max: float = 80.0,
) -> DeatonPaxsonFit:
    """Fit log outcome ~ poly(age) + cohort + Deaton–Paxson year effects."""
    need = [y, age, year, cohort, weight]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"fit_deaton_paxson missing columns: {missing}")

    work = df.loc[np.isfinite(df[y]) & np.isfinite(df[age]) & (df[weight] > 0)].copy()
    if work.empty:
        raise ValueError("no observations left for APC fit")

    age_v = work[age].to_numpy(dtype=float)
    year_v = work[year].to_numpy(dtype=int)
    cohort_v = work[cohort].astype(str).to_numpy()
    y_v = work[y].to_numpy(dtype=float)
    w = work[weight].to_numpy(dtype=float)

    cohorts = sorted(pd.unique(cohort_v), key=lambda s: s)
    reference = cohorts[0]
    cohort_levels = cohorts[1:]
    years = np.array(sorted(set(int(v) for v in year_v)), dtype=int)

    X_parts = [np.ones((work.shape[0], 1))]
    X_parts.append(_poly_columns(age_v, degree, age_center, age_scale))
    names = ["intercept"] + [f"age^{p}" for p in range(1, degree + 1)]
    for c in cohort_levels:
        X_parts.append((cohort_v == c).astype(float)[:, None])
        names.append(f"cohort:{c}")
    year_design, _free_years = _dp_year_matrix(year_v, years)
    X_parts.append(year_design)
    names.extend([f"year_free:{int(yy)}" for yy in years[:-2]])

    X = np.hstack(X_parts)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y_v * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    fitted = X @ beta
    resid = y_v - fitted
    ybar = np.average(y_v, weights=w)
    ss_tot = float(np.sum(w * (y_v - ybar) ** 2))
    ss_res = float(np.sum(w * resid ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    n_age = degree
    intercept = float(beta[0])
    age_coefs = np.asarray(beta[1 : 1 + n_age], dtype=float)
    cohort_beta = beta[1 + n_age : 1 + n_age + len(cohort_levels)]
    year_beta = beta[1 + n_age + len(cohort_levels) :]
    year_effects = recover_year_effects(years, np.asarray(year_beta, dtype=float))

    cohort_effects = {reference: 0.0}
    for c, coef in zip(cohort_levels, cohort_beta):
        cohort_effects[c] = float(coef)

    # Population-weighted mean cohort effect (reference included as 0)
    w_by_c = (
        work.groupby(work[cohort].astype(str))[weight].sum().to_dict()
    )
    total_w = float(sum(w_by_c.values()))
    mean_c = sum(cohort_effects[c] * float(w_by_c.get(c, 0.0)) for c in cohorts) / total_w
    cohort_demeaned = {c: cohort_effects[c] - mean_c for c in cohorts}

    ages_grid = np.arange(grid_min, grid_max + 1e-9, 1.0)
    # Predict at the average cohort (add mean_c) and zero year effect.
    log_profile = intercept + mean_c + _poly_columns(ages_grid, degree, age_center, age_scale) @ age_coefs
    pin = float(np.interp(pin_age, ages_grid, log_profile))
    g_profile = log_profile - pin

    # Constraint check (unweighted over survey years)
    pi = np.array([year_effects[int(yy)] for yy in years], dtype=float)
    t = years.astype(float)
    if abs(pi.sum()) > 1e-6 or abs(np.dot(t, pi)) > 1e-4:
        raise RuntimeError(
            f"Deaton–Paxson constraints failed: sum={pi.sum()}, t·pi={np.dot(t, pi)}"
        )

    return DeatonPaxsonFit(
        degree=degree,
        age_center=age_center,
        age_scale=age_scale,
        pin_age=pin_age,
        intercept=intercept,
        age_coefs=age_coefs,
        cohort_effects=cohort_effects,
        cohort_effects_demeaned=cohort_demeaned,
        year_effects=year_effects,
        years=years,
        cohorts=cohorts,
        reference_cohort=reference,
        r2_weighted=float(r2),
        n=int(work.shape[0]),
        ages_grid=ages_grid,
        log_profile=np.asarray(log_profile, dtype=float),
        g_profile=np.asarray(g_profile, dtype=float),
    )


def profile_frame(fit: DeatonPaxsonFit, *, variable: str) -> pd.DataFrame:
    """One row per integer age: log level, g(age) pinned at pin_age, and exp(g)."""
    return pd.DataFrame(
        {
            "age": fit.ages_grid.astype(int),
            "variable": variable,
            "log_level": fit.log_profile,
            "g_age": fit.g_profile,
            "exp_g": np.exp(fit.g_profile),
            "degree": fit.degree,
            "pin_age": fit.pin_age,
            "r2_weighted": fit.r2_weighted,
            "n": fit.n,
        }
    )
