"""Initial conditions for cohort and panel simulations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Union

import numpy as np

HurdleVintage = Literal["pooled", "2019"]
InitialFamily = Literal["hurdle", "uniform"]

_HURDLE_PARAMS_PATH = (
    Path(__file__).resolve().parents[2] / "params" / "young_wealth_hurdle.json"
)


def load_young_wealth_hurdle(
    vintage: HurdleVintage = "pooled",
    path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load fitted hurdle parameters for young starting wealth."""
    params_path = Path(path) if path is not None else _HURDLE_PARAMS_PATH
    blob = json.loads(params_path.read_text())
    vintages = blob["vintages"]
    if vintage not in vintages:
        raise ValueError(f"unknown hurdle vintage {vintage!r}; have {sorted(vintages)}")
    out = dict(vintages[vintage])
    out["caps"] = dict(blob.get("caps", {}))
    out["vintage"] = vintage
    return out


def ages_to_period_index(
    ages: np.ndarray,
    age_grid: np.ndarray,
) -> np.ndarray:
    """Map chronological ages onto nearest life-cycle period indices."""
    ages = np.asarray(ages, dtype=float)
    grid = np.asarray(age_grid, dtype=float)
    idx = np.empty(ages.shape, dtype=int)
    for i, a in enumerate(ages.ravel()):
        idx.ravel()[i] = int(np.argmin(np.abs(grid - a)))
    return idx.reshape(ages.shape)


@dataclass
class InitialSample:
    """
    Cross-section of N agents at a simulation start.

    Required: initial liquid wealth ``m``, housing ``h``, income index ``i_z``,
    return index ``i_r``. In the first simulated period, cash-on-hand is this
    wealth plus that period's labor income. Optional ``t_age`` is the
    life-cycle period index (needed for mixed-age panels; ignored / forced to 0
    for young cohorts). Optional ``weight`` is a per-agent sample weight
    (default ones). Optional ``ltv`` defaults to zeros, so initial housing is
    treated as unencumbered unless a loan ratio is supplied.
    """

    m: np.ndarray
    h: np.ndarray
    i_z: np.ndarray
    i_r: np.ndarray
    t_age: Optional[np.ndarray] = None
    weight: Optional[np.ndarray] = None
    ltv: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.m = np.asarray(self.m, dtype=float).ravel()
        self.h = np.asarray(self.h, dtype=float).ravel()
        self.i_z = np.asarray(self.i_z, dtype=int).ravel()
        self.i_r = np.asarray(self.i_r, dtype=int).ravel()
        n = self.m.size
        for name, arr in (("h", self.h), ("i_z", self.i_z), ("i_r", self.i_r)):
            if arr.size != n:
                raise ValueError(f"{name} length {arr.size} != m length {n}")
        if self.t_age is not None:
            self.t_age = np.asarray(self.t_age, dtype=int).ravel()
            if self.t_age.size != n:
                raise ValueError(f"t_age length {self.t_age.size} != m length {n}")
        if self.weight is None:
            self.weight = np.ones(n, dtype=float)
        else:
            self.weight = np.asarray(self.weight, dtype=float).ravel()
            if self.weight.size != n:
                raise ValueError(f"weight length {self.weight.size} != m length {n}")
            if np.any(~np.isfinite(self.weight)) or np.any(self.weight < 0):
                raise ValueError("weight must be finite and nonnegative")
        if self.ltv is None:
            self.ltv = np.zeros(n, dtype=float)
        else:
            self.ltv = np.asarray(self.ltv, dtype=float).ravel()
            if self.ltv.size != n:
                raise ValueError(f"ltv length {self.ltv.size} != m length {n}")

    @property
    def N(self) -> int:
        return int(self.m.size)

    def validate_bounds(
        self,
        *,
        Nz: int,
        Nr: int,
        T: Optional[int] = None,
    ) -> None:
        if np.any(self.i_z < 0) or np.any(self.i_z >= Nz):
            raise ValueError(f"i_z out of bounds for Nz={Nz}")
        if np.any(self.i_r < 0) or np.any(self.i_r >= Nr):
            raise ValueError(f"i_r out of bounds for Nr={Nr}")
        if self.t_age is not None and T is not None:
            if np.any(self.t_age < 0) or np.any(self.t_age >= T):
                raise ValueError(f"t_age out of bounds for T={T}")

    def copy(self) -> "InitialSample":
        return InitialSample(
            m=self.m.copy(),
            h=self.h.copy(),
            i_z=self.i_z.copy(),
            i_r=self.i_r.copy(),
            t_age=None if self.t_age is None else self.t_age.copy(),
            weight=None if self.weight is None else self.weight.copy(),
            ltv=None if self.ltv is None else self.ltv.copy(),
        )

    def with_t_age(self, t_age: Union[int, np.ndarray]) -> "InitialSample":
        out = self.copy()
        if isinstance(t_age, (int, np.integer)):
            out.t_age = np.full(out.N, int(t_age), dtype=int)
        else:
            out.t_age = np.asarray(t_age, dtype=int).ravel()
            if out.t_age.size != out.N:
                raise ValueError("t_age length mismatch")
        return out

    @classmethod
    def from_arrays(
        cls,
        m: Sequence[float],
        h: Sequence[float],
        i_z: Sequence[int],
        i_r: Sequence[int],
        t_age: Optional[Sequence[int]] = None,
        weight: Optional[Sequence[float]] = None,
    ) -> "InitialSample":
        return cls(m=m, h=h, i_z=i_z, i_r=i_r, t_age=t_age, weight=weight)

    @classmethod
    def from_dataframe(
        cls,
        df,
        *,
        clip_m: Optional[tuple[float, float]] = None,
        clip_h: Optional[tuple[float, float]] = None,
    ) -> "InitialSample":
        """
        Build an initial sample from a DataFrame (e.g. ``build_sfs_sim_panel``).

        Required columns: ``m``, ``h``, ``i_z``, ``i_r``. Optional: ``t_age``,
        ``weight``. Rows with non-finite required fields are dropped.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pandas is required for InitialSample.from_dataframe") from exc
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        required = ("m", "h", "i_z", "i_r")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing columns {missing}; need {required}")
        cols = list(required)
        if "t_age" in df.columns:
            cols.append("t_age")
        if "weight" in df.columns:
            cols.append("weight")
        work = df.loc[:, cols].copy()
        for c in required + (("t_age",) if "t_age" in work.columns else ()):
            work[c] = pd.to_numeric(work[c], errors="coerce")
        work = work.dropna(subset=list(required) + (["t_age"] if "t_age" in work.columns else []))
        if work.empty:
            raise ValueError("no valid rows after dropping missing m/h/i_z/i_r(/t_age)")
        m = work["m"].to_numpy(dtype=float)
        h = work["h"].to_numpy(dtype=float)
        if clip_m is not None:
            m = np.clip(m, float(clip_m[0]), float(clip_m[1]))
        if clip_h is not None:
            h = np.clip(h, float(clip_h[0]), float(clip_h[1]))
        t_age = work["t_age"].to_numpy(dtype=int) if "t_age" in work.columns else None
        weight = (
            pd.to_numeric(work["weight"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            if "weight" in work.columns
            else None
        )
        return cls(
            m=m,
            h=h,
            i_z=work["i_z"].to_numpy(dtype=int),
            i_r=work["i_r"].to_numpy(dtype=int),
            t_age=t_age,
            weight=weight,
        )

    @classmethod
    def from_placeholder_csv(cls, path: Union[str, Path]) -> "InitialSample":
        """
        Load a placeholder initial sample from CSV.

        Expected columns: ``m``, ``h``, ``i_z``, ``i_r``, and optionally
        ``t_age`` and ``weight``.
        Real Canadian microdata mapping is left for the calibration stage.
        """
        path = Path(path)
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pandas is required to load InitialSample CSV") from exc
        df = pd.read_csv(path)
        return cls.from_dataframe(df)


@dataclass
class InitialDistribution:
    """
    Draw distribution for initial states ``(m, h)``.

    Default ``family="hurdle"`` is the SFS ages 25–29 fit: a four-cell
    mixture of zeros and conditional lognormals, then capped at the
    housing-finance grids. ``family="uniform"`` restores the old
    independent uniforms. ``vintage="2019"`` uses the 2019-only fit.
    The first simulated period endows cash-on-hand as this ``m`` plus labor income.
    """

    family: InitialFamily = "hurdle"
    vintage: HurdleVintage = "pooled"
    m_max: float = 22.0
    h_max: float = 14.0
    m_low: float = 0.2
    m_high: float = 1.5
    h_low: float = 0.0
    h_high: float = 1.0
    # If True and T given, draw t_age uniform on 0..T-1 (mixed-age panel).
    # If False, all agents start at t_age=0 (young cohort).
    mixed_ages: bool = False

    def _draw_uniform(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        m = rng.uniform(self.m_low, self.m_high, size=n)
        h = rng.uniform(self.h_low, self.h_high, size=n)
        return m, h

    def _draw_hurdle(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        par = load_young_wealth_hurdle(self.vintage)
        p00 = float(par["p00"])
        p10 = float(par["p10"])
        p01 = float(par["p01"])
        u = rng.random(n)
        m = np.zeros(n, dtype=float)
        h = np.zeros(n, dtype=float)

        i10 = (u >= p00) & (u < p00 + p10)
        i01 = (u >= p00 + p10) & (u < p00 + p10 + p01)
        i11 = u >= p00 + p10 + p01

        n10 = int(i10.sum())
        if n10:
            m[i10] = np.exp(
                rng.normal(par["m_given_h0"]["mu"], par["m_given_h0"]["sigma"], size=n10)
            )
        n01 = int(i01.sum())
        if n01:
            h[i01] = np.exp(
                rng.normal(par["h_given_m0"]["mu"], par["h_given_m0"]["sigma"], size=n01)
            )
        n11 = int(i11.sum())
        if n11:
            z1 = rng.normal(size=n11)
            z2 = rng.normal(size=n11)
            rho = float(par["rho_logs"])
            rho = float(np.clip(rho, -0.999, 0.999))
            log_m = par["both_m"]["mu"] + par["both_m"]["sigma"] * z1
            log_h = par["both_h"]["mu"] + par["both_h"]["sigma"] * (
                rho * z1 + np.sqrt(1.0 - rho * rho) * z2
            )
            m[i11] = np.exp(log_m)
            h[i11] = np.exp(log_h)

        m = np.clip(m, 0.0, float(self.m_max))
        h = np.clip(h, 0.0, float(self.h_max))
        return m, h

    def draw(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        Nz: int,
        Nr: int,
        T: Optional[int] = None,
        t_age: Optional[np.ndarray] = None,
    ) -> InitialSample:
        if self.family == "uniform":
            m, h = self._draw_uniform(n, rng)
        elif self.family == "hurdle":
            m, h = self._draw_hurdle(n, rng)
        else:
            raise ValueError(f"unknown InitialDistribution family {self.family!r}")
        i_z = rng.integers(0, Nz, size=n)
        i_r = rng.integers(0, Nr, size=n)
        if t_age is not None:
            ages = np.asarray(t_age, dtype=int).ravel()
            if ages.size != n:
                raise ValueError("t_age length must equal n")
        elif self.mixed_ages:
            if T is None:
                raise ValueError("T required when mixed_ages=True")
            ages = rng.integers(0, T, size=n)
        else:
            ages = np.zeros(n, dtype=int)
        return InitialSample(
            m=m, h=h, i_z=i_z, i_r=i_r, t_age=ages, weight=np.ones(n, dtype=float)
        )
