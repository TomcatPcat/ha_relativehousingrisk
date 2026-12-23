"""SHS housing payment shares: renters (rent/Y) and mortgage holders (mort/C).

For interactive plots prefer ``notebooks/shs_housing_payment_shares.ipynb``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.survey import (  # noqa: E402
    load_shs_tier_a,
    prepare_shs_mortgage_holders,
    prepare_shs_renters,
    shs_mortgage_expenditure_share_percentiles,
    shs_renter_rent_share_percentiles,
)

PROBS = (0.10, 0.25, 0.50, 0.75, 0.90)


def _plot_percentiles(
    moments: pd.DataFrame,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    agg_col: str,
    agg_label: str,
    out_path: Path,
    y_max: float = 1.05,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(moments))
    p10 = moments["p10"].to_numpy(dtype=float)
    p25 = moments["p25"].to_numpy(dtype=float)
    p50 = moments["p50"].to_numpy(dtype=float)
    p75 = moments["p75"].to_numpy(dtype=float)
    p90 = moments["p90"].to_numpy(dtype=float)
    # Clip display bands so a few ratio>1 cells (esp. D01) don't flatten the chart
    ax.fill_between(
        x,
        np.minimum(p10, y_max),
        np.minimum(p90, y_max),
        color="0.82",
        label="p10–p90",
        linewidth=0,
    )
    ax.fill_between(
        x,
        np.minimum(p25, y_max),
        np.minimum(p75, y_max),
        color="0.62",
        label="p25–p75",
        linewidth=0,
    )
    ax.plot(x, p50, color="0.1", lw=2.0, marker="o", ms=4, label="Median (p50)")
    ax.plot(
        x,
        moments[agg_col].to_numpy(dtype=float),
        color="0.35",
        lw=1.2,
        ls="--",
        marker="s",
        ms=3.5,
        label=agg_label,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(moments["group"].astype(str).tolist(), rotation=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, y_max)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if float(np.nanmax(p90)) > y_max + 1e-9:
        ax.text(
            0.01,
            0.98,
            f"Note: some p90 values exceed {y_max:.2f} (clipped in the band)",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            color="0.35",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _run_renters(shs: pd.DataFrame, out_dir: Path) -> dict:
    renters = prepare_shs_renters(shs)
    print(
        f"Renters with usable rent/Y: n={len(renters):,} "
        f"| years={sorted(renters['year'].unique().tolist())} "
        f"| renter share of HH={renters['weight'].sum() / shs['weight'].sum():.1%}"
    )

    overall = shs_renter_rent_share_percentiles(renters, by="all", prepare=False)
    by_inc = shs_renter_rent_share_percentiles(renters, by="inc_decile", prepare=False)
    by_age = shs_renter_rent_share_percentiles(renters, by="age_band", prepare=False)
    by_year = shs_renter_rent_share_percentiles(renters, by="year", prepare=False)

    moments = pd.concat([overall, by_year, by_inc, by_age], ignore_index=True)
    csv_path = out_dir / "shs_renter_rent_share_percentiles.csv"
    moments.to_csv(csv_path, index=False)
    print("Wrote", csv_path)

    _plot_percentiles(
        by_inc,
        title="SHS renters: rent / after-tax income by income decile",
        xlabel="Within-renter after-tax income decile (D01=lowest)",
        ylabel="Rent / after-tax income",
        agg_col="agg_rent_share",
        agg_label="Aggregate Σw·rent / Σw·Y",
        out_path=out_dir / "shs_renter_rent_share_by_income.png",
    )
    _plot_percentiles(
        by_age,
        title="SHS renters: rent / after-tax income by age of reference person",
        xlabel="Reference-person age band",
        ylabel="Rent / after-tax income",
        agg_col="agg_rent_share",
        agg_label="Aggregate Σw·rent / Σw·Y",
        out_path=out_dir / "shs_renter_rent_share_by_age.png",
    )

    summary = {
        "source": "SHS Tier A 2017/2019/2023, CPI-deflated to 2019 CAD",
        "ratio": "SH004 rent / (HHTOTINC - TX010) after-tax income",
        "sample": {
            "n_renters": int(len(renters)),
            "years": sorted(int(y) for y in renters["year"].unique()),
            "overall_median": float(overall["p50"].iloc[0]),
            "overall_mean": float(overall["mean_rent_share"].iloc[0]),
            "overall_agg": float(overall["agg_rent_share"].iloc[0]),
            "renter_share_hh": float(renters["weight"].sum() / shs["weight"].sum()),
        },
        "by_income_decile": by_inc.to_dict(orient="records"),
        "by_age_band": by_age.to_dict(orient="records"),
        "by_year": by_year.to_dict(orient="records"),
    }
    json_path = out_dir / "shs_renter_rent_share_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", json_path)
    print(
        f"Overall median rent share={summary['sample']['overall_median']:.3f}, "
        f"mean={summary['sample']['overall_mean']:.3f}, "
        f"aggregate={summary['sample']['overall_agg']:.3f}"
    )
    return summary


def _run_mortgage_holders(shs: pd.DataFrame, out_dir: Path) -> dict:
    holders = prepare_shs_mortgage_holders(shs)
    print(
        f"Mortgage holders with usable mort/C: n={len(holders):,} "
        f"| years={sorted(holders['year'].unique().tolist())} "
        f"| mortgage-holder share of HH={holders['weight'].sum() / shs['weight'].sum():.1%}"
    )

    overall = shs_mortgage_expenditure_share_percentiles(holders, by="all", prepare=False)
    by_inc = shs_mortgage_expenditure_share_percentiles(
        holders, by="inc_decile", prepare=False
    )
    by_age = shs_mortgage_expenditure_share_percentiles(
        holders, by="age_band", prepare=False
    )
    by_year = shs_mortgage_expenditure_share_percentiles(
        holders, by="year", prepare=False
    )

    moments = pd.concat([overall, by_year, by_inc, by_age], ignore_index=True)
    csv_path = out_dir / "shs_mortgage_expenditure_share_percentiles.csv"
    moments.to_csv(csv_path, index=False)
    print("Wrote", csv_path)

    _plot_percentiles(
        by_inc,
        title="SHS mortgage holders: mortgage / total expenditure by income decile",
        xlabel="Within-mortgage-holder after-tax income decile (D01=lowest)",
        ylabel="Mortgage payment / total expenditure",
        agg_col="agg_mortgage_exp_share",
        agg_label="Aggregate Σw·mort / Σw·C",
        out_path=out_dir / "shs_mortgage_expenditure_share_by_income.png",
        y_max=0.55,
    )
    _plot_percentiles(
        by_age,
        title="SHS mortgage holders: mortgage / total expenditure by age",
        xlabel="Reference-person age band",
        ylabel="Mortgage payment / total expenditure",
        agg_col="agg_mortgage_exp_share",
        agg_label="Aggregate Σw·mort / Σw·C",
        out_path=out_dir / "shs_mortgage_expenditure_share_by_age.png",
        y_max=0.55,
    )

    summary = {
        "source": "SHS Tier A 2017/2019/2023, CPI-deflated to 2019 CAD",
        "ratio": "SH011 mortgage paid on owned principal residence / TC001 total consumption expenditure",
        "definition_note": (
            "Distinct from renter rent/income: here the denominator is total "
            "consumption expenditure (TC001), not after-tax income."
        ),
        "sample": {
            "n_mortgage_holders": int(len(holders)),
            "years": sorted(int(y) for y in holders["year"].unique()),
            "overall_median": float(overall["p50"].iloc[0]),
            "overall_mean": float(overall["mean_mortgage_exp_share"].iloc[0]),
            "overall_agg": float(overall["agg_mortgage_exp_share"].iloc[0]),
            "mortgage_holder_share_hh": float(
                holders["weight"].sum() / shs["weight"].sum()
            ),
        },
        "by_income_decile": by_inc.to_dict(orient="records"),
        "by_age_band": by_age.to_dict(orient="records"),
        "by_year": by_year.to_dict(orient="records"),
    }
    json_path = out_dir / "shs_mortgage_expenditure_share_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", json_path)
    print(
        f"Overall median mortgage/expenditure share="
        f"{summary['sample']['overall_median']:.3f}, "
        f"mean={summary['sample']['overall_mean']:.3f}, "
        f"aggregate={summary['sample']['overall_agg']:.3f}"
    )
    return summary


def main() -> None:
    out_dir = ROOT / "output" / "survey"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SHS Tier A (2017, 2019, 2023), 2019 CAD…")
    shs = load_shs_tier_a(price_base_year=2019)

    print("\n=== Renters: rent / after-tax income ===")
    rent_summary = _run_renters(shs, out_dir)

    print("\n=== Mortgage holders: mortgage / total expenditure ===")
    mort_summary = _run_mortgage_holders(shs, out_dir)

    combined = {
        "source": "SHS Tier A 2017/2019/2023, CPI-deflated to 2019 CAD (do not splice Tier B)",
        "renters": rent_summary,
        "mortgage_holders": mort_summary,
    }
    combined_path = out_dir / "shs_housing_payment_shares_summary.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("\nWrote", combined_path)
    print("Wrote plots to", out_dir)


if __name__ == "__main__":
    main()
