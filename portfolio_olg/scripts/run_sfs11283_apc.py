"""Deaton–Paxson APC on StatCan SFS table 11-10-0112 / 11283 cohort moments.

Reads the local `sfs_11283_cohorts` folder (not in git). Dollar tables flagged
TRUE in tab_descriptions.txt are CPI-deflated to 2019 CAD using
`sfs_price_indices.xlsx` in that folder.

Primary output for the housing-finance model is g(age) from log real mean
net income, pinned at age 25:

    portfolio_olg/params/age_income_profile_sfs11283.csv

Override the folder with env `SFS_11283_COHORTS`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.survey.apc import fit_deaton_paxson, profile_frame  # noqa: E402

DEFAULT_DIR = Path(
    "/Users/hiboux/Library/CloudStorage/Dropbox/SFS/sfs_11283_cohorts"
)

# tab_descriptions.txt index -> name. TRUE means a dollar level (deflate).
TABLES = {
    5: ("income_grs", True),
    6: ("income_net", True),
    14: ("networth", True),
    15: ("liquidassets", True),
}

# Primary series for g(age): real mean net income, working-age window.
PRIMARY = "income_net"
PRIMARY_STAT = "mn"
AGE_MIN = 25.0
AGE_MAX = 80.0
# Degree 3: degree 4–5 fit a little better but add a rebound after ~75 that is not robust.
DEGREE = 3
PRICE_BASE = 2019


def load_descriptions(folder: Path) -> list[tuple[str, bool]]:
    rows = []
    for line in (folder / "tab_descriptions.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        rows.append((parts[0], parts[-1].upper() == "TRUE"))
    return rows


def load_cpi(folder: Path, base_year: int = PRICE_BASE) -> dict[int, float]:
    raw = pd.read_excel(folder / "sfs_price_indices.xlsx", header=0)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    cpi = {int(y): float(v) for y, v in zip(raw["year"], raw["cpi"])}
    if base_year not in cpi:
        raise KeyError(f"CPI missing base year {base_year}")
    # File stores price level relative to 2023 (=1). Convert to base_year dollars.
    base = cpi[base_year]
    return {y: base / v for y, v in cpi.items()}


def load_moment(folder: Path, table: int, *, dollar: bool, cpi: dict[int, float]) -> pd.DataFrame:
    df = pd.read_csv(folder / f"table_{table}.csv")
    pop = pd.read_csv(folder / "table_0.csv")
    pop = pop.rename(columns={"val": "weight", "birthage_grp5": "cohort", "yr": "year", "agecell": "age_pop"})
    pop = pop[["cohort", "year", "weight"]]
    out = df.rename(columns={"birthage_grp5": "cohort", "yr": "year", "agecell": "age", "p": "stat", "val": "value"})
    out["year"] = out["year"].astype(int)
    out = out.merge(pop, on=["cohort", "year"], how="left")
    if dollar:
        out["deflator"] = out["year"].map(cpi)
        out["value_real"] = out["value"] * out["deflator"]
    else:
        out["value_real"] = out["value"]
    return out


def _fit_slice(cells: pd.DataFrame, *, degree: int = DEGREE):
    use = cells.loc[
        (cells["age"] >= AGE_MIN)
        & (cells["age"] <= AGE_MAX)
        & (cells["value_real"] > 0)
        & cells["weight"].notna()
    ].copy()
    use["log_y"] = np.log(use["value_real"].to_numpy(dtype=float))
    fit = fit_deaton_paxson(
        use,
        degree=degree,
        pin_age=25.0,
        grid_min=AGE_MIN,
        grid_max=AGE_MAX,
    )
    return use, fit


def main() -> None:
    folder = Path(os.environ.get("SFS_11283_COHORTS", DEFAULT_DIR))
    if not (folder / "tab_descriptions.txt").is_file():
        raise SystemExit(f"11283 cohorts folder not found: {folder}")

    out_dir = ROOT / "output" / "survey"
    out_dir.mkdir(parents=True, exist_ok=True)
    params_dir = ROOT / "params"
    params_dir.mkdir(parents=True, exist_ok=True)

    cpi = load_cpi(folder)
    print(f"CPI deflators to {PRICE_BASE} CAD:", {y: round(v, 3) for y, v in sorted(cpi.items())})

    profiles = []
    effects_year = []
    effects_cohort = []
    fits = {}

    for table, (name, dollar) in TABLES.items():
        raw = load_moment(folder, table, dollar=dollar, cpi=cpi)
        for stat in ("mn", "50"):
            if stat not in set(raw["stat"].astype(str)):
                continue
            cells = raw.loc[raw["stat"].astype(str) == stat]
            use, fit = _fit_slice(cells)
            label = f"{name}_{stat}"
            print(
                f"{label}: n={fit.n} (of {len(cells)} cells) "
                f"R2={fit.r2_weighted:.3f} years={list(map(int, fit.years))}"
            )
            frame = profile_frame(fit, variable=label)
            profiles.append(frame)
            for y, v in fit.year_effects.items():
                effects_year.append({"variable": label, "year": y, "year_effect": v})
            for c, v in fit.cohort_effects_demeaned.items():
                effects_cohort.append({"variable": label, "cohort": c, "cohort_effect": v})
            fits[label] = (use, fit)

    prof = pd.concat(profiles, ignore_index=True)
    prof_path = out_dir / "sfs11283_apc_profiles.csv"
    prof.to_csv(prof_path, index=False)
    pd.DataFrame(effects_year).to_csv(out_dir / "sfs11283_apc_year_effects.csv", index=False)
    pd.DataFrame(effects_cohort).to_csv(out_dir / "sfs11283_apc_cohort_effects.csv", index=False)
    print(f"Wrote {prof_path}")

    # Model hook: g(age) from log real mean net income, length for ages 25..80.
    # income_cad shifts the average-cohort level to the 1990–1995 cohort in 2019.
    primary = prof.loc[prof["variable"] == f"{PRIMARY}_{PRIMARY_STAT}"].copy()
    hook = primary[["age", "g_age", "exp_g", "log_level"]].rename(columns={"g_age": "g"})
    _use, primary_fit = fits[f"{PRIMARY}_{PRIMARY_STAT}"]
    cohort_shift = float(primary_fit.cohort_effects_demeaned["1990-1995"])
    year_shift = float(primary_fit.year_effects[2019])
    hook["income_cad"] = np.exp(hook["log_level"] + cohort_shift + year_shift)
    hook_path = params_dir / "age_income_profile_sfs11283.csv"
    hook.to_csv(hook_path, index=False)
    print(f"Wrote {hook_path}")

    _plot(fits, out_dir / "sfs11283_apc_income.png")
    _compare_legacy(primary, out_dir)


def _plot(fits: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, stat, title in (
        (axes[0], "mn", "Mean"),
        (axes[1], "50", "Median"),
    ):
        for name, color in (("income_net", "C0"), ("income_grs", "C1")):
            key = f"{name}_{stat}"
            if key not in fits:
                continue
            _use, fit = fits[key]
            ax.plot(fit.ages_grid, fit.g_profile, color=color, lw=2, label=name.replace("_", " "))
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"Real log income, {title}")
        ax.set_xlabel("Age")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"$g(age) - g(25)$")
    axes[1].legend(frameon=False)
    fig.suptitle("SFS 11283 Deaton–Paxson age profile (2019 CAD)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"Wrote {path}")


def _compare_legacy(primary: pd.DataFrame, out_dir: Path) -> None:
    """Optional overlay vs the older age_inc_eff.xlsx FE, if that file is present."""
    legacy = Path("/Users/hiboux/Dropbox/age_inc_eff.xlsx")
    if not legacy.is_file():
        return
    old = pd.read_excel(legacy, sheet_name="age_eff")
    old["age"] = pd.to_numeric(old["age"])
    old["fe"] = pd.to_numeric(old["fe"])
    old = old.dropna()
    # Pin the legacy FE at 25 as well.
    fe25 = float(old.loc[old["age"] == 25, "fe"].iloc[0])
    old["g"] = old["fe"] - fe25
    merged = primary.merge(old[["age", "g"]], on="age", how="inner", suffixes=("_11283", "_legacy"))
    if merged.empty:
        return
    corr = float(np.corrcoef(merged["g_age"], merged["g"])[0, 1])
    print(f"Corr(g_11283, g_age_inc_eff) on ages {int(merged.age.min())}-{int(merged.age.max())}: {corr:.3f}")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(primary["age"], primary["g_age"], lw=2, label="11283 APC net mean")
    ax.plot(old["age"], old["g"], lw=1.5, ls="--", label="age_inc_eff.xlsx (pinned at 25)")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Age")
    ax.set_ylabel(r"$g(age)-g(25)$")
    ax.set_title("Age profile: 11283 APC vs earlier FE")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "sfs11283_apc_vs_legacy_fe.png", dpi=140)
    print(f"Wrote {out_dir / 'sfs11283_apc_vs_legacy_fe.png'}")


if __name__ == "__main__":
    main()
