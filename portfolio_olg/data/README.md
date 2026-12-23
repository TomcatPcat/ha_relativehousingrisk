# Calibration / survey moments

Do **not** commit confidential StatCan microdata. Store absolute paths in
`local_paths.yaml` (gitignored). Start from `local_paths.example.yaml`.

## Paths

| Key | Content |
|-----|---------|
| `sfs_panel` | SFS EFAM panel CSV (1999, 2005, 2012, 2016, 2019, 2023) |
| `shs_ry2023` | SHS 2023 PUMF root (`Data/TXT/PUMF_SHS_2023.txt`) |
| `shs_edm` | SHS EDM root (`2017/data/RAW.zip`, `2019/shs_2019.csv`) |
| `shs_consolidated` | Pre-redesign SHS 1997–2009 consolidated CSV |

Environment overrides: `SFS_PANEL_PATH`, `SHS_RY2023_PATH`, `SHS_EDM_PATH`,
`SHS_CONSOLIDATED_PATH`.

## SFS wealth identity (ex-auto)

```
nw = housing_gross - housing_debt + financial_gross - financial_debt
   = housing_net + financial_net
```

Autos (`auto_assets`, `auto_debt`, `auto_net`) are stored for robustness but
excluded from primary `nw`. Moments by year:

- homeownership
- housing share of NW (gross and net)
- financial share of NW (gross and net)
- aggregate NW / net income (`pefatinc > 0`)

**Prices:** `load_sfs()` / `load_shs_*()` CPI-deflate dollar fields to **2019 CAD**
by default (calendar-year mean of StatCan all-items CPI from
`output/macro_returns/macro_returns_monthly.csv`, same as notebook 04). Pass
`price_base_year=None` for nominal survey dollars.

**Model units:** `IncomeNumeraire` = weighted mean of 2019 `inc_net` (in 2019$).
Sim-panel state columns can be divided by this scale (`to_model` /
`to_dollars`). See `src/survey/units.py`.

Run: `python scripts/run_survey_moments.py` → `output/survey/*.csv`.

## SFS age (MIE) and simulation panel

| Wave | Continuous `age` (`pagemie`) | `agegrp` (`pagemieg`) |
|------|------------------------------|------------------------|
| 1999–2016 | Yes | g14 five-year codes 1…14 |
| 2019 | No | g14 |
| 2023 | No | g7 codes 1…7 |

Within-bracket age imputation (`src/survey/sfs_age_impute.py`):

1. Train densities on 1999–2016 continuous ages
2. **g14 (five-year, e.g. 2019):** simple random draw from empirical
   $P(\mathrm{age}\mid\mathrm{bracket})$ — covariates shift mean age by ≪1 year
3. **g7 (ten-year, 2023):** conditional tables (wealth × income × children ×
   earners) with backoff — covariates can move mean age by >1 year
4. All imputed ages are restricted to the observed bracket; PMFs follow
   training within-bin densities

Children flags: `dem_kids_0_4` / `dem_kids_5_17` (≤2016) and `dem_kids_0_17` (2019+),
harmonized to `has_child`. Earners → `has_earner`. Optional `dem_lfp_mie` (2016+).

Notebook: `notebooks/sfs_age_impute.ipynb`.

### `sfs_sim_panel` columns

Built by `build_sfs_sim_panel` → `output/survey/sfs_sim_panel.parquet` (plus CSV sample).

| Group | Columns |
|-------|---------|
| Identity | `famid`, `year`, `weight`, `age_hat`, `age_*`, `owner`, … |
| Survey state | `housing_net`, `financial_net`, `inc_net` / `inc_gross`, mortgages (model units + `*_cad2019`) |
| Concept map | `m`←`financial_net` (≥0), `h`←`housing_net` (≥0), `income_for_z`←`inc_net` if `post_tax_income` else `inc_gross` → `i_z`; `i_r` from stationary return chain when `Pi_r` given; `t_age` from age grid |

## SHS consumption / income

- Tier A (2017, 2019, 2023): `TC001 / (HHTOTINC - TX010)`
- Tier B (1997–2009): `consumption / net_income`
- Do **not** splice Tier A and B into one trend (SHS redesign break).
- Note: the HRAM2 consolidated Tier B file has near-zero `consumption` in
  **2001–2002** (data artifact); treat those years with caution.

### Renter rent share

Tier A only: `rent` = `SH004`, `renter` = tenure `3`, age = `RP_AGEGP` bands.
Ratio = `rent / inc_net` among renters.

### Mortgage payment / expenditure share

Tier A only: `mortgage_payment` = `SH011` ("Mortgage paid on the owned
principal residence"), `mortgage_holder` = tenure `1`, denominator =
`consumption` = `TC001` (total consumption expenditure — **not** income).
Age = `RP_AGEGP` bands. Requires positive mortgage payment and expenditure.

Both analyses (Tier A only; do not splice Tier B):
- Notebook (plots): `notebooks/shs_housing_payment_shares.ipynb`
- CLI: `scripts/run_shs_housing_payment_shares.py` →
  `output/survey/shs_renter_rent_share_*.{csv,png,json}` and
  `output/survey/shs_mortgage_expenditure_share_*.{csv,png,json}`
  (plus combined `shs_housing_payment_shares_summary.json`).
`scripts/run_shs_renter_rent_share.py` is a thin alias for the same script.

## Planned later

- Do taxes for financial and housing — note capital gains, primary residence, housing tax and mortgages (`tau_m` / `tau_h` hooks exist but are zero)
- Mortgages versus rent — rent is a consumption bump; mortgages change both returns and costs
- Make the `h` and `m` grids less coarse and more expansive (p95 coverage done: defaults `m_max=22`, `h_max=14`; further densify / cover p99 still open)
- `targets.yaml` filled from the CSVs above
- `estimate.py` SMM objective + optimizer
