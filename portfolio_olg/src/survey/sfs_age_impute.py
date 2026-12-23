"""Within-bracket age imputation for SFS waves with grouped MIE age only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# Waves with continuous ``pagemie`` / ``age``
CONTINUOUS_AGE_YEARS: tuple[int, ...] = (1999, 2005, 2012, 2016)
DEFAULT_TRAIN_YEARS: tuple[int, ...] = CONTINUOUS_AGE_YEARS

# g14 (1999–2019): five-year bands; 80+ is top-coded at 80 in continuous PUMF
G14_BRACKETS: Dict[int, Tuple[int, int, str]] = {
    1: (16, 19, "16-19"),
    2: (20, 24, "20-24"),
    3: (25, 29, "25-29"),
    4: (30, 34, "30-34"),
    5: (35, 39, "35-39"),
    6: (40, 44, "40-44"),
    7: (45, 49, "45-49"),
    8: (50, 54, "50-54"),
    9: (55, 59, "55-59"),
    10: (60, 64, "60-64"),
    11: (65, 69, "65-69"),
    12: (70, 74, "70-74"),
    13: (75, 79, "75-79"),
    14: (80, 80, "80+"),
}

# g7 (2023)
G7_BRACKETS: Dict[int, Tuple[int, int, str]] = {
    1: (16, 24, "<25"),
    2: (25, 34, "25-34"),
    3: (35, 44, "35-44"),
    4: (45, 54, "45-54"),
    5: (55, 64, "55-64"),
    6: (65, 79, "65-79"),
    7: (80, 80, "80+"),
}

SCHEME_BRACKETS = {"g14": G14_BRACKETS, "g7": G7_BRACKETS}


def detect_agegrp_scheme(
    agegrp: Optional[pd.Series] = None,
    *,
    year: Optional[Union[int, float]] = None,
) -> str:
    """Return ``g7`` or ``g14`` from year and/or max agegrp code."""
    if year is not None and int(year) >= 2023:
        return "g7"
    if agegrp is not None:
        gmax = pd.to_numeric(agegrp, errors="coerce").max()
        if np.isfinite(gmax) and gmax <= 7:
            return "g7"
    return "g14"


def bracket_ages(scheme: str, code: int) -> np.ndarray:
    """Integer ages belonging to an agegrp code (inclusive)."""
    brackets = SCHEME_BRACKETS[scheme]
    if int(code) not in brackets:
        raise KeyError(f"Unknown {scheme} agegrp code {code}")
    lo, hi, _ = brackets[int(code)]
    return np.arange(lo, hi + 1, dtype=int)


def age_to_agegrp(age: Union[float, int], scheme: str) -> Optional[int]:
    """Map continuous age to agegrp code (None if out of range / missing)."""
    if age is None or not np.isfinite(age):
        return None
    a = int(round(float(age)))
    for code, (lo, hi, _) in SCHEME_BRACKETS[scheme].items():
        if lo <= a <= hi:
            return code
    # Ages below min bracket (rare) → first code; above → last
    codes = sorted(SCHEME_BRACKETS[scheme])
    lo0 = SCHEME_BRACKETS[scheme][codes[0]][0]
    hiN = SCHEME_BRACKETS[scheme][codes[-1]][1]
    if a < lo0:
        return codes[0]
    if a > hiN:
        return codes[-1]
    return None


def assign_agegrp_from_age(age: pd.Series, scheme: str) -> pd.Series:
    """Vectorized continuous age → agegrp for a scheme."""
    return age.map(lambda a: age_to_agegrp(a, scheme))


def year_scheme_series(df: pd.DataFrame) -> pd.Series:
    """Per-row agegrp scheme."""
    if "year" not in df.columns:
        raise KeyError("year_scheme_series requires 'year'")
    out = pd.Series("g14", index=df.index, dtype=object)
    for year, idx in df.groupby("year", sort=False).groups.items():
        sub = df.loc[idx]
        scheme = detect_agegrp_scheme(
            sub["agegrp"] if "agegrp" in sub.columns else None,
            year=int(year) if pd.notna(year) else None,
        )
        out.loc[idx] = scheme
    return out


def _weighted_pmf_table(
    ages: np.ndarray,
    weights: np.ndarray,
    allowed: np.ndarray,
) -> pd.DataFrame:
    """Survey-weighted PMF over ``allowed`` integer ages."""
    ages = np.asarray(ages, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(ages) & np.isfinite(weights) & (weights > 0)
    ages = ages[ok]
    weights = weights[ok]
    rows = []
    total = 0.0
    masses = {}
    for a in allowed:
        m = float(weights[np.round(ages) == a].sum()) if ages.size else 0.0
        masses[int(a)] = m
        total += m
    if total <= 0:
        # Uniform fallback over allowed ages
        p = 1.0 / max(len(allowed), 1)
        for a in allowed:
            rows.append({"age": int(a), "prob": p, "weight_mass": 0.0})
    else:
        for a in allowed:
            rows.append(
                {
                    "age": int(a),
                    "prob": masses[int(a)] / total,
                    "weight_mass": masses[int(a)],
                }
            )
    return pd.DataFrame(rows)


def empirical_age_pmf(
    df: pd.DataFrame,
    *,
    scheme: str,
    weighted: bool = True,
    agegrp_col: str = "agegrp",
) -> pd.DataFrame:
    """
    Weighted ``P(age | agegrp)`` for one scheme.

    Expects continuous ``age`` on ``df``. If ``agegrp`` is missing, it is
    assigned from continuous age using ``scheme``.
    """
    if "age" not in df.columns:
        raise KeyError("empirical_age_pmf requires continuous 'age'")
    work = df.loc[pd.to_numeric(df["age"], errors="coerce").notna()].copy()
    if agegrp_col not in work.columns or work[agegrp_col].isna().all():
        work[agegrp_col] = assign_agegrp_from_age(work["age"], scheme)
    else:
        # Re-assign for g7 training from continuous years that carry g14 codes
        if scheme == "g7":
            work[agegrp_col] = assign_agegrp_from_age(work["age"], scheme)

    w = (
        pd.to_numeric(work["weight"], errors="coerce").fillna(0.0).to_numpy()
        if weighted and "weight" in work.columns
        else np.ones(len(work), dtype=float)
    )
    ages = pd.to_numeric(work["age"], errors="coerce").to_numpy()
    groups = pd.to_numeric(work[agegrp_col], errors="coerce").to_numpy()

    frames = []
    for code in sorted(SCHEME_BRACKETS[scheme]):
        mask = groups == code
        allowed = bracket_ages(scheme, code)
        tab = _weighted_pmf_table(ages[mask], w[mask], allowed)
        tab.insert(0, "agegrp", code)
        tab.insert(0, "scheme", scheme)
        label = SCHEME_BRACKETS[scheme][code][2]
        tab.insert(2, "bracket_label", label)
        frames.append(tab)
    return pd.concat(frames, ignore_index=True)


def pmf_lookup(
    pmf: pd.DataFrame,
    *,
    scheme: str,
    agegrp: int,
    extra: Optional[Mapping[str, object]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ages, probs) for a PMF slice; empty if missing."""
    sub = pmf[(pmf["scheme"] == scheme) & (pmf["agegrp"] == int(agegrp))]
    if extra:
        for k, v in extra.items():
            if k not in sub.columns:
                return np.array([], dtype=int), np.array([], dtype=float)
            sub = sub[sub[k] == v]
    if sub.empty:
        return np.array([], dtype=int), np.array([], dtype=float)
    ages = sub["age"].to_numpy(dtype=int)
    probs = sub["prob"].to_numpy(dtype=float)
    s = probs.sum()
    if s <= 0:
        probs = np.full(len(ages), 1.0 / max(len(ages), 1))
    else:
        probs = probs / s
    return ages, probs


def draw_age_from_pmf(
    agegrp: Union[int, Sequence[int], np.ndarray],
    scheme: Union[str, Sequence[str]],
    pmf: pd.DataFrame,
    rng: np.random.Generator,
    *,
    extra: Optional[Sequence[Optional[Mapping[str, object]]]] = None,
) -> np.ndarray:
    """Monte Carlo draws of integer age from a PMF table (with optional extras)."""
    agegrp_arr = np.atleast_1d(np.asarray(agegrp))
    n = agegrp_arr.size
    if isinstance(scheme, str):
        schemes = np.array([scheme] * n, dtype=object)
    else:
        schemes = np.asarray(scheme, dtype=object)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        ex = None if extra is None else extra[i]
        ages, probs = pmf_lookup(
            pmf, scheme=str(schemes[i]), agegrp=int(agegrp_arr[i]), extra=ex
        )
        if ages.size == 0:
            # Uniform over bracket if PMF missing
            try:
                ages = bracket_ages(str(schemes[i]), int(agegrp_arr[i]))
                probs = np.full(len(ages), 1.0 / len(ages))
            except KeyError:
                continue
        out[i] = float(rng.choice(ages, p=probs))
    return out


def weighted_group_quintile(
    values: pd.Series,
    weights: pd.Series,
    groups: pd.DataFrame,
    *,
    n_bins: int = 5,
) -> pd.Series:
    """
    Within-group survey-weighted quintile (1..n_bins); NaN if value missing.

    Rank uses cumulative weight share after sorting by ``values`` within group.
    """
    out = pd.Series(np.nan, index=values.index, dtype=float)
    work = pd.DataFrame(
        {
            "v": pd.to_numeric(values, errors="coerce"),
            "w": pd.to_numeric(weights, errors="coerce"),
        },
        index=values.index,
    )
    for c in groups.columns:
        work[c] = groups[c].values

    for _, idx in work.groupby(list(groups.columns), sort=False).groups.items():
        sub = work.loc[idx]
        ok = sub["v"].notna() & sub["w"].notna() & (sub["w"] > 0)
        if not ok.any():
            continue
        s = sub.loc[ok].sort_values("v", kind="mergesort")
        cw = s["w"].cumsum()
        total = float(s["w"].sum())
        if total <= 0:
            continue
        # Mid-point cumulative share → bin
        share = (cw - 0.5 * s["w"]) / total
        q = np.floor(share * n_bins).astype(int) + 1
        q = np.clip(q, 1, n_bins)
        out.loc[s.index] = q.astype(float)
    return out


def add_within_bracket_quintiles(
    df: pd.DataFrame,
    *,
    wealth_col: str = "nw",
    income_col: str = "inc_net",
    n_bins: int = 5,
    agegrp_col: str = "agegrp",
) -> pd.DataFrame:
    """Add ``wealth_q`` and ``income_q`` within ``(year, agegrp)``."""
    out = df.copy()
    if agegrp_col not in out.columns:
        raise KeyError(f"missing {agegrp_col}")
    if "year" not in out.columns:
        raise KeyError("missing year")
    g = out[["year", agegrp_col]].copy()
    g.columns = ["year", "agegrp"]
    w = out["weight"] if "weight" in out.columns else pd.Series(1.0, index=out.index)
    if wealth_col in out.columns:
        out["wealth_q"] = weighted_group_quintile(out[wealth_col], w, g, n_bins=n_bins)
    else:
        out["wealth_q"] = np.nan
    if income_col in out.columns:
        out["income_q"] = weighted_group_quintile(out[income_col], w, g, n_bins=n_bins)
    else:
        out["income_q"] = np.nan
    return out


def empirical_age_pmf_conditional(
    df: pd.DataFrame,
    *,
    scheme: str,
    by: Sequence[str],
    weighted: bool = True,
    min_cell_weight: float = 0.0,
    min_cell_n: int = 1,
) -> pd.DataFrame:
    """
    Weighted ``P(age | agegrp, *by)`` for one scheme.

    Cells with ``n < min_cell_n`` or total weight ``< min_cell_weight`` are omitted
    (caller should back off to coarser PMFs).
    """
    if "age" not in df.columns:
        raise KeyError("empirical_age_pmf_conditional requires continuous 'age'")
    work = df.loc[pd.to_numeric(df["age"], errors="coerce").notna()].copy()
    if scheme == "g7" or "agegrp" not in work.columns:
        work["agegrp"] = assign_agegrp_from_age(work["age"], scheme)
    elif scheme == "g14":
        # Keep observed g14 when available; fill from age
        need = work["agegrp"].isna()
        if need.any():
            work.loc[need, "agegrp"] = assign_agegrp_from_age(work.loc[need, "age"], scheme)

    for col in by:
        if col not in work.columns:
            raise KeyError(f"conditional PMF missing column {col}")

    w = (
        pd.to_numeric(work["weight"], errors="coerce").fillna(0.0)
        if weighted and "weight" in work.columns
        else pd.Series(1.0, index=work.index)
    )
    work = work.assign(_w=w)
    # Drop rows missing any conditioner
    work = work.dropna(subset=["agegrp", *by])

    frames = []
    group_cols = ["agegrp", *by]
    for keys, sub in work.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        code = int(keys[0])
        if code not in SCHEME_BRACKETS[scheme]:
            continue
        n = len(sub)
        tw = float(sub["_w"].sum())
        if n < min_cell_n or tw < min_cell_weight:
            continue
        allowed = bracket_ages(scheme, code)
        tab = _weighted_pmf_table(
            pd.to_numeric(sub["age"], errors="coerce").to_numpy(),
            sub["_w"].to_numpy(),
            allowed,
        )
        tab.insert(0, "scheme", scheme)
        tab.insert(1, "agegrp", code)
        tab.insert(2, "bracket_label", SCHEME_BRACKETS[scheme][code][2])
        for name, val in zip(by, keys[1:]):
            tab[name] = val
        tab["cell_n"] = n
        tab["cell_weight"] = tw
        frames.append(tab)
    if not frames:
        return pd.DataFrame(
            columns=["scheme", "agegrp", "bracket_label", *by, "age", "prob", "weight_mass"]
        )
    return pd.concat(frames, ignore_index=True)


@dataclass
class BracketLogitModel:
    """Per-bracket multinomial logit over integer ages (main effects)."""

    scheme: str
    agegrp: int
    ages: np.ndarray
    # maps feature key -> coefficient contribution stored as dict age -> coef
    # We store fitted probabilities via a simple design: intercept + dummies
    feature_names: List[str]
    # P(age | feature combo) cache keyed by tuple of feature values
    # For prediction we recompute from params
    params: Optional[object] = None  # statsmodels results
    ok: bool = False


def _fit_bracket_mnlogit(
    sub: pd.DataFrame,
    *,
    scheme: str,
    agegrp: int,
    feature_cols: Sequence[str],
) -> Optional[BracketLogitModel]:
    """Fit weighted MNLogit; return None on failure / thin data."""
    try:
        import statsmodels.api as sm
        from statsmodels.discrete.discrete_model import MNLogit
    except ImportError:
        return None

    work = sub.dropna(subset=["age", *feature_cols]).copy()
    if len(work) < 40:
        return None
    allowed = bracket_ages(scheme, agegrp)
    work["age"] = np.round(pd.to_numeric(work["age"], errors="coerce")).astype(int)
    work = work[work["age"].isin(allowed)]
    if work["age"].nunique() < 2:
        return None

    for col in feature_cols:
        # Booleans / categoricals → float codes for get_dummies
        if work[col].dtype == "boolean" or work[col].dtype == bool:
            work[col] = work[col].astype("float")
        else:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=list(feature_cols))
    if len(work) < 40:
        return None

    # Encode categoricals as dummies (drop first)
    X_parts = []
    names: List[str] = []
    for col in feature_cols:
        dummies = pd.get_dummies(work[col].astype("float"), prefix=col, drop_first=True)
        X_parts.append(dummies)
        names.extend(list(dummies.columns))
    if not X_parts:
        return None
    X = pd.concat(X_parts, axis=1).astype(float)
    X = sm.add_constant(X, has_constant="add")
    y = work["age"]
    # Map ages to 0..K-1 for MNLogit
    age_levels = np.array(sorted(y.unique()), dtype=int)
    y_code = y.map({a: i for i, a in enumerate(age_levels)}).astype(int)
    # Unweighted MNLogit (freq_weights not supported on all statsmodels builds)
    try:
        model = MNLogit(y_code, X)
        res = model.fit(disp=False, method="lbfgs", maxiter=40)
    except Exception:
        return None

    return BracketLogitModel(
        scheme=scheme,
        agegrp=int(agegrp),
        ages=age_levels,
        feature_names=list(X.columns),
        params=res,
        ok=True,
    )


def _predict_mnlogit_probs(
    model: BracketLogitModel,
    row_features: Mapping[str, object],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ages, probs) from a fitted bracket logit for one row."""
    import statsmodels.api as sm

    X = pd.DataFrame(0.0, index=[0], columns=[c for c in model.feature_names if c != "const"])
    for col in feature_cols_from_names(model.feature_names):
        val = row_features.get(col)
        if val is None or (isinstance(val, (float, np.floating)) and not np.isfinite(val)):
            continue
        if isinstance(val, (bool, np.bool_)):
            val_f = float(val)
        else:
            val_f = float(val)
        candidates = [f"{col}_{val_f}"]
        if float(val_f).is_integer():
            candidates.append(f"{col}_{int(val_f)}")
            candidates.append(f"{col}_{int(val_f)}.0")
        for name in candidates:
            if name in X.columns:
                X.loc[0, name] = 1.0
                break
    X = sm.add_constant(X, has_constant="add")
    X = X.reindex(columns=model.feature_names, fill_value=0.0)
    try:
        probs = np.asarray(model.params.predict(X), dtype=float).ravel()
    except Exception:
        return model.ages, np.full(len(model.ages), 1.0 / max(len(model.ages), 1))
    if probs.size != model.ages.size:
        return model.ages, np.full(len(model.ages), 1.0 / max(len(model.ages), 1))
    s = float(probs.sum())
    if s <= 0:
        probs = np.full(len(model.ages), 1.0 / max(len(model.ages), 1))
    else:
        probs = probs / s
    return model.ages, probs


def feature_cols_from_names(names: Sequence[str]) -> List[str]:
    bases = []
    for n in names:
        if n == "const":
            continue
        base = n.rsplit("_", 1)[0]
        if base not in bases:
            bases.append(base)
    return bases


def draw_from_ages_probs(
    ages: np.ndarray,
    probs: np.ndarray,
    rng: np.random.Generator,
    *,
    scheme: str,
    agegrp: int,
) -> float:
    """Draw an integer age, restricted to the bracket support."""
    allowed = bracket_ages(scheme, int(agegrp))
    allow_set = set(int(a) for a in allowed)
    ages = np.asarray(ages, dtype=int)
    probs = np.asarray(probs, dtype=float)
    mask = np.array([a in allow_set for a in ages], dtype=bool)
    if mask.any():
        ages = ages[mask]
        probs = probs[mask]
        s = float(probs.sum())
        if s > 0:
            probs = probs / s
        else:
            probs = np.full(len(ages), 1.0 / len(ages))
        return float(rng.choice(ages, p=probs))
    return float(rng.choice(allowed))


@dataclass
class AgeImputer:
    """
    Impute integer MIE age inside the observed agegrp bracket.

    Policy
    ------
    - **g14 (five-year bins, e.g. 2019):** simple random draw from the
      survey-weighted empirical ``P(age | bracket)`` estimated on continuous-age
      waves (1999–2016). No covariates — within five-year bins wealth/income
      shifts mean age by well under a year.
    - **g7 (ten-year bins, 2023):** best available conditional draw
      (wealth×income×child×earner tables → coarser tables → optional logit →
      unconditional empirical PMF). Covariates can move mean age by >1 year
      inside ten-year bins.

    All draws are restricted to ages that belong to the household's bracket.
    Empirical / conditional PMFs are estimated from continuous-age waves so
    imputed within-bin densities track the non-imputed distribution.
    """

    train_years: Tuple[int, ...] = DEFAULT_TRAIN_YEARS
    wealth_col: str = "nw"
    income_col: str = "inc_net"
    n_bins: int = 5
    min_cell_n: int = 15
    random_state: int = 0
    fit_logit: bool = False

    pmf_uncond: Dict[str, pd.DataFrame] = field(default_factory=dict)
    pmf_wealth: Dict[str, pd.DataFrame] = field(default_factory=dict)
    pmf_wi: Dict[str, pd.DataFrame] = field(default_factory=dict)
    pmf_wc: Dict[str, pd.DataFrame] = field(default_factory=dict)
    pmf_multi: Dict[str, pd.DataFrame] = field(default_factory=dict)
    logit_models: Dict[Tuple[str, int], BracketLogitModel] = field(default_factory=dict)
    fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "AgeImputer":
        train = df[df["year"].isin(self.train_years)].copy()
        if train.empty:
            raise ValueError(f"No training rows in years {self.train_years}")
        if train["age"].notna().sum() == 0:
            raise ValueError("Training waves have no continuous age")

        train = train.copy()
        if "agegrp" not in train.columns:
            train["agegrp"] = assign_agegrp_from_age(train["age"], "g14")

        # g14: unconditional empirical densities only (simple draws)
        self.pmf_uncond["g14"] = empirical_age_pmf(train, scheme="g14")

        # g7: unconditional + conditional tables for 2023-style bins
        tr = train.copy()
        tr["agegrp"] = assign_agegrp_from_age(tr["age"], "g7")
        tr = add_within_bracket_quintiles(
            tr,
            wealth_col=self.wealth_col,
            income_col=self.income_col,
            n_bins=self.n_bins,
        )
        for c in ("has_child", "has_earner"):
            if c in tr.columns:
                tr[c] = tr[c].astype("float")

        self.pmf_uncond["g7"] = empirical_age_pmf(tr, scheme="g7")
        self.pmf_wealth["g7"] = empirical_age_pmf_conditional(
            tr, scheme="g7", by=["wealth_q"], min_cell_n=self.min_cell_n
        )
        self.pmf_wi["g7"] = empirical_age_pmf_conditional(
            tr,
            scheme="g7",
            by=["wealth_q", "income_q"],
            min_cell_n=self.min_cell_n,
        )
        if "has_child" in tr.columns:
            self.pmf_wc["g7"] = empirical_age_pmf_conditional(
                tr,
                scheme="g7",
                by=["wealth_q", "has_child"],
                min_cell_n=self.min_cell_n,
            )
        else:
            self.pmf_wc["g7"] = pd.DataFrame()
        multi_by = [
            c
            for c in ("wealth_q", "income_q", "has_child", "has_earner")
            if c in tr.columns
        ]
        self.pmf_multi["g7"] = empirical_age_pmf_conditional(
            tr, scheme="g7", by=multi_by, min_cell_n=max(self.min_cell_n, 20)
        )

        if self.fit_logit:
            for code in SCHEME_BRACKETS["g7"]:
                sub = tr[tr["agegrp"] == code]
                feats = [
                    c
                    for c in ("wealth_q", "income_q", "has_child", "has_earner")
                    if c in sub.columns and sub[c].notna().any()
                ]
                if len(feats) < 2:
                    continue
                model = _fit_bracket_mnlogit(
                    sub, scheme="g7", agegrp=code, feature_cols=feats
                )
                if model is not None and model.ok:
                    self.logit_models[("g7", code)] = model

        # Empty g14 conditional placeholders (not used)
        self.pmf_wealth["g14"] = pd.DataFrame()
        self.pmf_wi["g14"] = pd.DataFrame()
        self.pmf_wc["g14"] = pd.DataFrame()
        self.pmf_multi["g14"] = pd.DataFrame()

        self.fitted_ = True
        return self

    def _try_pmf(
        self,
        pmf: pd.DataFrame,
        *,
        scheme: str,
        agegrp: int,
        extra: Mapping[str, object],
        rng: np.random.Generator,
        method: str,
    ) -> Optional[Tuple[float, str]]:
        if pmf is None or pmf.empty:
            return None
        ages, probs = pmf_lookup(pmf, scheme=scheme, agegrp=agegrp, extra=extra)
        if ages.size == 0:
            return None
        hat = draw_from_ages_probs(ages, probs, rng, scheme=scheme, agegrp=agegrp)
        return hat, method

    def _draw_simple_bracket(
        self,
        *,
        scheme: str,
        agegrp: int,
        rng: np.random.Generator,
    ) -> Tuple[float, str]:
        """g14: simple random draw from empirical within-bin density."""
        hit = self._try_pmf(
            self.pmf_uncond.get(scheme, pd.DataFrame()),
            scheme=scheme,
            agegrp=int(agegrp),
            extra={},
            rng=rng,
            method="simple_empirical_bracket",
        )
        if hit:
            return hit
        allowed = bracket_ages(scheme, int(agegrp))
        return float(rng.choice(allowed)), "simple_uniform_bracket"

    def _draw_conditional_g7(
        self,
        *,
        agegrp: int,
        wealth_q: Optional[float],
        income_q: Optional[float],
        has_child: Optional[bool],
        has_earner: Optional[bool],
        rng: np.random.Generator,
    ) -> Tuple[float, str]:
        """g7: best conditional imputation, always inside the ten-year bin."""
        scheme = "g7"
        hc = float(has_child) if has_child is not None else None
        he = float(has_earner) if has_earner is not None else None

        if (
            wealth_q is not None
            and income_q is not None
            and hc is not None
            and he is not None
        ):
            hit = self._try_pmf(
                self.pmf_multi.get(scheme, pd.DataFrame()),
                scheme=scheme,
                agegrp=int(agegrp),
                extra={
                    "wealth_q": float(wealth_q),
                    "income_q": float(income_q),
                    "has_child": hc,
                    "has_earner": he,
                },
                rng=rng,
                method="multi_table",
            )
            if hit:
                return hit

        if wealth_q is not None and income_q is not None:
            hit = self._try_pmf(
                self.pmf_wi.get(scheme, pd.DataFrame()),
                scheme=scheme,
                agegrp=int(agegrp),
                extra={"wealth_q": float(wealth_q), "income_q": float(income_q)},
                rng=rng,
                method="wealth_income_table",
            )
            if hit:
                return hit

        if wealth_q is not None and hc is not None:
            hit = self._try_pmf(
                self.pmf_wc.get(scheme, pd.DataFrame()),
                scheme=scheme,
                agegrp=int(agegrp),
                extra={"wealth_q": float(wealth_q), "has_child": hc},
                rng=rng,
                method="wealth_child_table",
            )
            if hit:
                return hit

        key = (scheme, int(agegrp))
        if key in self.logit_models:
            model = self.logit_models[key]
            feats = {
                "wealth_q": wealth_q,
                "income_q": income_q,
                "has_child": hc if hc is not None else np.nan,
                "has_earner": he if he is not None else np.nan,
            }
            bases = feature_cols_from_names(model.feature_names)
            use = {b: feats[b] for b in bases if b in feats}
            ages, probs = _predict_mnlogit_probs(model, use)
            if ages.size:
                hat = draw_from_ages_probs(
                    ages, probs, rng, scheme=scheme, agegrp=int(agegrp)
                )
                return hat, "logit_bracket"

        if wealth_q is not None and np.isfinite(wealth_q):
            hit = self._try_pmf(
                self.pmf_wealth.get(scheme, pd.DataFrame()),
                scheme=scheme,
                agegrp=int(agegrp),
                extra={"wealth_q": float(wealth_q)},
                rng=rng,
                method="wealth_q_bracket",
            )
            if hit:
                return hit

        return self._draw_simple_bracket(scheme=scheme, agegrp=int(agegrp), rng=rng)

    def _draw_one(
        self,
        *,
        scheme: str,
        agegrp: int,
        wealth_q: Optional[float],
        income_q: Optional[float],
        has_child: Optional[bool],
        has_earner: Optional[bool],
        rng: np.random.Generator,
    ) -> Tuple[float, str]:
        if scheme == "g14":
            return self._draw_simple_bracket(scheme=scheme, agegrp=agegrp, rng=rng)
        if scheme == "g7":
            return self._draw_conditional_g7(
                agegrp=agegrp,
                wealth_q=wealth_q,
                income_q=income_q,
                has_child=has_child,
                has_earner=has_earner,
                rng=rng,
            )
        # Unknown scheme: empirical if available else uniform
        return self._draw_simple_bracket(scheme=scheme, agegrp=agegrp, rng=rng)

    def transform(
        self,
        df: pd.DataFrame,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> pd.DataFrame:
        """
        Add ``age_hat``, ``age_imputed``, ``age_impute_method``.

        Observed continuous ages are kept (``age_imputed=False``).
        """
        if not self.fitted_:
            raise RuntimeError("AgeImputer.fit() must be called first")
        rng = rng or np.random.default_rng(self.random_state)
        out = df.copy()
        schemes = year_scheme_series(out)

        if "agegrp" not in out.columns:
            out["agegrp"] = np.nan
        need_grp = out["agegrp"].isna() & out.get(
            "age", pd.Series(np.nan, index=out.index)
        ).notna()
        if need_grp.any():
            for idx in out.index[need_grp]:
                out.at[idx, "agegrp"] = age_to_agegrp(
                    out.at[idx, "age"], schemes.at[idx]
                )

        # Quintiles only needed for g7 conditional path
        out = add_within_bracket_quintiles(
            out,
            wealth_col=self.wealth_col,
            income_col=self.income_col,
            n_bins=self.n_bins,
        )

        age_obs = (
            pd.to_numeric(out["age"], errors="coerce")
            if "age" in out.columns
            else pd.Series(np.nan, index=out.index)
        )
        age_hat = age_obs.to_numpy(dtype=float).copy()
        imputed = age_obs.isna().to_numpy()
        method = np.where(imputed, "pending", "observed").astype(object)

        need_idx = np.where(imputed)[0]
        agegrp = pd.to_numeric(out["agegrp"], errors="coerce").to_numpy()
        wq = pd.to_numeric(out.get("wealth_q", np.nan), errors="coerce").to_numpy()
        iq = pd.to_numeric(out.get("income_q", np.nan), errors="coerce").to_numpy()
        hc = (
            out["has_child"].to_numpy()
            if "has_child" in out.columns
            else np.full(len(out), np.nan)
        )
        he = (
            out["has_earner"].to_numpy()
            if "has_earner" in out.columns
            else np.full(len(out), np.nan)
        )
        sch_arr = schemes.to_numpy()

        def _isna_flag(v) -> bool:
            if v is pd.NA or v is None:
                return True
            try:
                return bool(isinstance(v, float) and not np.isfinite(v))
            except TypeError:
                return False

        for i in need_idx:
            g = agegrp[i]
            if not np.isfinite(g):
                method[i] = "missing_agegrp"
                continue
            sch = str(sch_arr[i])
            hat, meth = self._draw_one(
                scheme=sch,
                agegrp=int(g),
                wealth_q=float(wq[i]) if np.isfinite(wq[i]) else None,
                income_q=float(iq[i]) if np.isfinite(iq[i]) else None,
                has_child=None if _isna_flag(hc[i]) else bool(hc[i]),
                has_earner=None if _isna_flag(he[i]) else bool(he[i]),
                rng=rng,
            )
            # Final within-bin guard
            allowed = set(int(a) for a in bracket_ages(sch, int(g)))
            if int(hat) not in allowed:
                hat = float(rng.choice(list(allowed)))
                meth = f"{meth}_clipped"
            age_hat[i] = hat
            method[i] = meth

        out["age_hat"] = age_hat
        out["age_imputed"] = imputed
        out["age_impute_method"] = method
        out["agegrp_scheme"] = sch_arr
        return out


def compare_bracket_age_densities(
    train_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    *,
    scheme: str,
    agegrp: int,
    train_years: Sequence[int] = DEFAULT_TRAIN_YEARS,
) -> pd.DataFrame:
    """
    Compare weighted age PMFs: continuous-age training vs imputed rows.

    ``imputed_df`` should already contain ``age_hat`` (and preferably only
    imputed rows for the target scheme/code).
    """
    tr = train_df[train_df["year"].isin(train_years)].copy()
    tr = tr[pd.to_numeric(tr["age"], errors="coerce").notna()]
    tr["agegrp"] = assign_agegrp_from_age(tr["age"], scheme)
    tr = tr[tr["agegrp"] == int(agegrp)]
    allowed = bracket_ages(scheme, int(agegrp))

    def _pmf(ages, weights):
        ages = np.asarray(ages, dtype=float)
        weights = np.asarray(weights, dtype=float)
        rows = []
        total = 0.0
        masses = {}
        ok = np.isfinite(ages) & np.isfinite(weights) & (weights > 0)
        ages, weights = ages[ok], weights[ok]
        for a in allowed:
            m = float(weights[np.round(ages) == a].sum()) if ages.size else 0.0
            masses[int(a)] = m
            total += m
        for a in allowed:
            p = masses[int(a)] / total if total > 0 else 1.0 / len(allowed)
            rows.append({"age": int(a), "prob": p})
        return pd.DataFrame(rows)

    w_tr = tr["weight"] if "weight" in tr.columns else pd.Series(1.0, index=tr.index)
    train_pmf = _pmf(tr["age"], w_tr).rename(columns={"prob": "prob_train"})

    imp = imputed_df.copy()
    if "agegrp_scheme" in imp.columns:
        imp = imp[imp["agegrp_scheme"] == scheme]
    if "agegrp" in imp.columns:
        imp = imp[pd.to_numeric(imp["agegrp"], errors="coerce") == int(agegrp)]
    if "age_imputed" in imp.columns:
        imp = imp[imp["age_imputed"]]
    w_imp = imp["weight"] if "weight" in imp.columns else pd.Series(1.0, index=imp.index)
    ages_imp = imp["age_hat"] if "age_hat" in imp.columns else imp.get("age")
    imp_pmf = _pmf(ages_imp, w_imp).rename(columns={"prob": "prob_imputed"})
    out = train_pmf.merge(imp_pmf, on="age", how="outer").fillna(0.0)
    out["scheme"] = scheme
    out["agegrp"] = int(agegrp)
    return out


def impute_age_holdout_metrics(
    df: pd.DataFrame,
    *,
    train_years: Sequence[int],
    valid_year: int,
    stages: Sequence[str] = ("simple_empirical_bracket", "policy"),
    random_state: int = 0,
    fit_logit: bool = False,
    force_scheme: Optional[str] = None,
) -> pd.DataFrame:
    """
    Hold-out validation: hide continuous age on ``valid_year``, impute, score MAE/RMSE.

    ``force_scheme`` remaps agegrp to g14 or g7 so ten-year conditional policy can be
    scored on continuous-age waves (e.g. 2016 with ``force_scheme='g7'``).
    """
    rng = np.random.default_rng(random_state)
    imputer = AgeImputer(
        train_years=tuple(train_years),
        random_state=random_state,
        fit_logit=fit_logit,
    )
    imputer.fit(df)

    valid = df[df["year"] == valid_year].copy()
    true_age = pd.to_numeric(valid["age"], errors="coerce")
    valid = valid.copy()
    valid["age"] = np.nan
    scheme = force_scheme or detect_agegrp_scheme(year=valid_year)
    valid["agegrp"] = assign_agegrp_from_age(true_age, scheme)

    rows = []
    for stage in stages:
        hats = []
        valid_q = add_within_bracket_quintiles(valid)
        for c in ("has_child", "has_earner"):
            if c in valid_q.columns:
                valid_q[c] = valid_q[c].astype("float")
        for idx in valid_q.index:
            g = int(valid_q.at[idx, "agegrp"])
            wq = valid_q.at[idx, "wealth_q"] if "wealth_q" in valid_q.columns else np.nan
            iq = valid_q.at[idx, "income_q"] if "income_q" in valid_q.columns else np.nan
            hc = valid_q.at[idx, "has_child"] if "has_child" in valid_q.columns else np.nan
            he = valid_q.at[idx, "has_earner"] if "has_earner" in valid_q.columns else np.nan

            if stage == "simple_empirical_bracket":
                hat, _ = imputer._draw_simple_bracket(
                    scheme=scheme, agegrp=g, rng=rng
                )
            else:
                # Production policy for this scheme
                hat, _ = imputer._draw_one(
                    scheme=scheme,
                    agegrp=g,
                    wealth_q=float(wq) if pd.notna(wq) else None,
                    income_q=float(iq) if pd.notna(iq) else None,
                    has_child=None if pd.isna(hc) else bool(hc),
                    has_earner=None if pd.isna(he) else bool(he),
                    rng=rng,
                )
            hats.append(hat)

        hat_s = pd.Series(hats, index=valid_q.index)
        ok = true_age.notna() & hat_s.notna()
        # Must stay in bracket
        in_bin = 0
        for i, idx in enumerate(valid_q.index):
            if not ok.loc[idx]:
                continue
            allowed = set(int(a) for a in bracket_ages(scheme, int(valid_q.at[idx, "agegrp"])))
            if int(hat_s.loc[idx]) in allowed:
                in_bin += 1
        err = hat_s[ok] - true_age[ok]
        rows.append(
            {
                "stage": stage,
                "scheme": scheme,
                "valid_year": valid_year,
                "n": int(ok.sum()),
                "share_in_bin": float(in_bin / ok.sum()) if ok.any() else np.nan,
                "mae": float(np.abs(err).mean()) if ok.any() else np.nan,
                "rmse": float(np.sqrt((err ** 2).mean())) if ok.any() else np.nan,
                "bias": float(err.mean()) if ok.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)
