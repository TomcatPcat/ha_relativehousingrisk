# Canadian housing + financial portfolio model

Partial-equilibrium life-cycle / OLG household problem implemented in
`src/housing_finance/` with joint Canada return risk from `src/returns_ca.py`.

This document states the equations as coded. Parameters are placeholders until
Canadian data calibration.

---

## 1. Preferences

Period utility is Cobb–Douglas in nondurable consumption \(c\) and housing
services from stock \(h\), with CRRA over the composite:

\[
u(c,h)
=
\begin{cases}
\dfrac{\bigl(c^{\alpha}(h+\underline{h})^{1-\alpha}\bigr)^{1-\rho}-1}{1-\rho}
& \rho\neq 1,\\[0.8em]
\alpha\log c+(1-\alpha)\log(h+\underline{h})
& \rho=1.
\end{cases}
\]

| Symbol | Code | Role |
|--------|------|------|
| \(\alpha\) | `alpha` | Consumption share in the composite |
| \(\rho\) | `rho` | Relative risk aversion / EIS inverse over the composite |
| \(\underline{h}\) | `h_ubar` | Housing floor (avoids \(h=0\) singularity) |
| \(\beta\) | `beta` | **Annual** discount factor (compounded to the model period; see §2) |

Life span is always chronological ages \([\texttt{age\_min},\texttt{age\_max}]\)
(default 25 to 80) discretized into `T` periods. Terminal age uses a De Nardi
warm-glow bequest in net worth (see §6); with `bequest_phi=0` the agent consumes
all liquidated resources (legacy behavior).

---

## 2. Age grid and period length

Model periods \(t=0,\ldots,T-1\) are mapped to chronological ages so the life
cycle **always** spans \([\underline{a},\overline{a}]=[\texttt{age\_min},\texttt{age\_max}]\):

\[
\mathrm{age}(t)
=
\underline{a}
+
t\cdot\Delta,
\qquad
\Delta
=
\frac{\overline{a}-\underline{a}}{T-1}
=
\texttt{period\_years}.
\]

Equivalently, \(\mathrm{age}=\texttt{np.linspace(age\_min, age\_max, T)}\).
Thus \(t\to t+1\) always advances age by the same \(\Delta\) years, and
\(\mathrm{age}(0)=\underline{a}\), \(\mathrm{age}(T-1)=\overline{a}\).

Defaults: \(\underline{a}=25\), \(\overline{a}=80\). With \(T=56\),
\(\Delta=55/55=1\) year.

Annual placeholders (\(\beta\), housing depreciation \(\delta\), income AR(1),
Canada return means/persistence/vols) are compounded to frequency \(\Delta\)
inside `HousingFinanceModel` (`src/age_grid.py`). Cohort profile plots use
**chronological age** on the horizontal axis.

| Object | Code |
|--------|------|
| Age nodes | `model.ages` |
| Years per step | `model.period_years` |
| Helpers | `src/age_grid.py` |

---

## 3. State variables

At the start of period \(t\) (chronological age \(\mathrm{age}(t)\)), after
income and returns have realized:

| Symbol | Meaning |
|--------|---------|
| \(m_t\) | Liquid cash-on-hand |
| \(h_t\) | Gross house value (enters utility; costly to change) |
| \(\mathrm{LTV}_t\) | Loan-to-value on a sparse grid; balance is \(b_t=\mathrm{LTV}_t h_t\) |
| \(z_t\) | Labor-income productivity state |
| \(s_t\) | Joint return state that indexes \((R^f_t,R^h_t)\) |

If \(h_t=0\), LTV is 0. Net housing equity is \(h_t-b_t\). Net worth is
\(W_t=m_t+h_t-b_t\). The LTV grid includes 0, 0.80, and 0.95, and extends
to 1.10 so a later price decline can raise LTV above the origination cap.

Labor income combines a **deterministic age profile** with the stochastic
factor \(z_t\) (unit-normalized Rouwenhorst; `rho_z`, `sigma_z`, `Nz`):

\[
\log y_t = g(\mathrm{age}(t)) + \log z_t
\quad\Leftrightarrow\quad
y_t = e^{g(\mathrm{age}(t))}\,z_t.
\]

The default annual income scale is the SFS 11283 Deaton–Paxson net-income
level for the 1990–1995 cohort in 2019
(`params/age_income_profile_sfs11283.csv`, column `income_cad`), interpolated
onto `model.ages` and divided by the 2019 all-household mean after-tax income
of 74,667 CAD. That mean remains the unit for wealth and house values. Age-25
income is the young-cohort income, not the all-household mean. Override with
`HousingFinanceParams.age_income_profile` (length-\(T\) array of log effects
\(g_t\); an array of zeros restores a flat profile pinned at age 25).
Multiplicative factors are stored as `model.y_age_factor`. That factor is the
annual income scale.
The budget receives period labor income \(y_t \times \Delta\), stored as
`model.y_period_factor`. The payment-to-income screen continues to use annual
income.

---

## 4. Timing within a period

1. Enter with \((m_t,h_t,\mathrm{LTV}_t,z_t,s_t)\) and recover
   \(b_t=\mathrm{LTV}_t h_t\).
2. Choose **keep** or **adjust** housing (discrete margin).
3. On keep, pay the contractual mortgage amount due over the period and the
   housing tax if the house is owned, or period rent if \(h_t=0\), then
   choose consumption. On adjust, repay the old loan from sale proceeds and
   choose new gross house value and new LTV. A household that ends the period
   owning a house pays the housing tax on that house. A household that ends
   the period with \(h=0\) pays period rent.
4. End-of-period liquid saving \(a_t\ge 0\), housing \(h^{\mathrm{end}}_t\),
   and the post-decision LTV carry forward.
5. Next period: update the house, rebuild LTV from the post-payment balance
   and the new house value, then draw \(z_{t+1}\), \(s_{t+1}\).

Initial wealth draws are liquid financial assets. In the first simulated
period, cash-on-hand is endowed as those assets plus that period's labor
income, \(m_0=\text{assets}_0+y_0\Delta\). Later periods already receive
period labor income through the law of motion below. The same first-period
endowment is applied when a panel replaces a terminal-age agent with a new
young household.

### Mortgage payment

There is no extra amortization state. The payment horizon at age \(a\) is

\[
n(a)=\min\bigl(25,\max(60-a,0)\bigr)
\]

years. The annual annuity payment uses the current balance, that horizon, and
the contract rate. LTV above 0.80 adds a starter spread of 2 percentage points
to the 5 percent mortgage rate. With a one-year model period, the period
payment is one annual contractual payment. After that payment, the remaining
balance is carried forward.
Loans that remain at age 60 are repaid in full in that period. Purchases
at 60 and after are cash only.

The annual payment on a new loan must be at most 40 percent of current
after-tax income. New loans cannot exceed 95 percent LTV. There is no
prepayment. If neither the contractual payment nor a sale can be financed,
the starter fallback surrenders the house and writes off the loan. The
household then occupies rental housing and pays rent if cash-on-hand covers
it.

### Rent

A household that occupies \(h=0\) pays rent. Rent is a function of age and
annual income, fitted on 2019 SHS renters with after-tax income at least
10,000 CAD and rent share at most 1:

\[
\log(\mathrm{rent}^{\mathrm{CAD}}_t)
=
a(\mathrm{age}_t)
+
0.363\,\log(y^{\mathrm{CAD}}_t).
\]

The age intercept \(a(\cdot)\) is constant inside each SHS age band
(\(<30\), \(30\)–\(39\), \(40\)–\(54\), \(55\)–\(64\), \(65\)–\(74\), \(75+\)).
Model income and rent are converted with the 2019 mean after-tax income
74,667 CAD. Period rent is annual rent times \(\Delta\). There is no rental
size choice and no extra state. Owners do not pay rent.

Rent is treated as the interest cost of the rented house. The renter
receives housing services equal to the implied house

\[
h^{\mathrm{rent}}_t
=
\frac{\mathrm{rent}^{\mathrm{annual}}_t}{r^{\mathrm{mortgage}}},
\]

where \(r^{\mathrm{mortgage}}=0.05\) is the prevailing mortgage rate.
Utility uses \(h^{\mathrm{rent}}_t\) when the household occupies \(h=0\).
The housing state itself stays at zero.

If rent exceeds cash-on-hand, and no owned-housing choice is feasible, the
household dies: consumption is \(10^{-12}\), assets are liquidated, and there
is no continuation value.

### Housing tax

An owner pays a tax on the value of the house occupied at the end of the
period:

\[
\mathrm{tax}_t
=
\tau^{h}\,\Delta\, h^{\mathrm{end}}_t
\quad\text{if }h^{\mathrm{end}}_t>0,
\]

and \(\mathrm{tax}_t=0\) for a renter. The annual rate is
\(\tau^{h}=0.01\) (`housing_tax`). The tax is paid from cash-on-hand in the
same budget as consumption. It is not a transaction cost and it does not
change the house value carried forward.

### Keep

\[
\mathrm{pay}_t=\text{period mortgage payment on }(b_t,n(\mathrm{age}_t))
\quad\text{if }h_t>0,
\]

and \(\mathrm{pay}_t\) is period rent if \(h_t=0\). An owner also pays
\(\mathrm{tax}_t=\tau^{h}\Delta h_t\).

\[
c_t\in(0,m_t-\mathrm{pay}_t-\mathrm{tax}_t],\qquad
a_t=m_t-\mathrm{pay}_t-\mathrm{tax}_t-c_t\ge 0,\qquad
h^{\mathrm{end}}_t=h_t.
\]

The first payment on a newly originated loan is due in the purchase period.
The balance carried forward is the balance after that payment.

### Adjust

Sell current housing, pay proportional cost \(\tau\) and fixed cost
\(\tau^{\mathrm{fix}}\), repay the loan, then rebuy:

\[
x_t=m_t+(1-\tau)h_t-\tau^{\mathrm{fix}}\mathbf{1}\{h_t>0\}-b_t.
\]

A new owned house must satisfy \(h^{\mathrm{new}}_t\ge h_{\min}\). The down
payment is \(h^{\mathrm{new}}_t(1-\mathrm{LTV}^{\mathrm{new}}_t)\), and a
purchase also pays \(\tau^{\mathrm{fix}}\):

\[
c_t+a_t+h^{\mathrm{new}}_t(1-\mathrm{LTV}^{\mathrm{new}}_t)
+\tau^{\mathrm{fix}}\mathbf{1}\{h^{\mathrm{new}}_t>0\}
+\mathrm{pay}^{\mathrm{new}}_t
+\mathrm{tax}_t
+\mathrm{rent}_t\mathbf{1}\{h^{\mathrm{new}}_t=0\}=x_t,
\]

\[
a_t\ge 0,\quad c_t>0,\quad
\mathrm{LTV}^{\mathrm{new}}_t\le 0.95.
\]

A renter who buys must fund the down payment and the fixed purchase cost
from beginning-of-period liquid wealth, \(m_t-y_t\), and not from current
labor income. The mortgage payment, housing tax, and consumption may still
use cash-on-hand.

Code parameters: `tau`, `tau_fixed`, `h_min`, `ltv_max`, `pti_max`,
`housing_tax`.
Starter values are \(\tau^{\mathrm{fix}}=0.0670\) and \(h_{\min}=2.009\),
equal to 5,000 CAD and 150,000 CAD at mean 2019 after-tax income.

---

## 5. Laws of motion

Housing depreciates at rate \(\delta\) (`delta`) between periods, then is
rescaled by the housing gross return:

\[
\begin{aligned}
m_{t+1}
&=
R^f_{t+1}\,a_t+y_{t+1}\Delta,
\\
h_{t+1}
&=
R^h_{t+1}\,(1-\delta)\,h^{\mathrm{end}}_t,
\\
\mathrm{LTV}_{t+1}
&=
b^{\mathrm{end}}_t / h_{t+1},
\\
y_{t+1}
&=
e^{g(\mathrm{age}(t+1))}\,z_{t+1}.
\end{aligned}
\]

On keep, \(b^{\mathrm{end}}_t\) is the balance after the period payment. On
adjust, \(b^{\mathrm{end}}_t=\mathrm{LTV}^{\mathrm{new}}_t h^{\mathrm{new}}_t\).
If \(h_{t+1}=0\), next LTV is 0. Rebuilding LTV after the house update keeps
the loan from moving one-for-one with the house price.

Income and return states are independent Markov chains:

\[
z_{t+1}\sim\Pi^z(\,\cdot\mid z_t),\qquad
s_{t+1}\sim\Pi^r(\,\cdot\mid s_t),
\]

with \(R^f_{t+1}=R^f(s_{t+1})\) and \(R^h_{t+1}=R^h(s_{t+1})\).

Optional **return taxes** `tau_m` / `tau_h` (callables or scalars; default 0)
tax excess returns before the law of motion:

\[
R^{\mathrm{net}} = 1+(R-1)\,(1-\tau_\cdot).
\]

These are distinct from `tau`, the housing **adjustment transaction cost**.
Detailed capital-gains / primary-residence / mortgage tax schedules are TODO.

---

## 6. Bellman equations

Let \(V_t(m,h,\mathrm{LTV},z,s)\) be lifetime value at age \(t\). Continuation
values are interpolated in \((m,h,\mathrm{LTV})\).

\[
V_t(m,h,\mathrm{LTV},z,s)
=
\max\bigl\{V^{\mathrm{keep}}_t,\;V^{\mathrm{adj}}_t\bigr\}.
\]

### Keep

\[
V^{\mathrm{keep}}_t
=
\max_{c\in(0,m-\mathrm{pay}]}
\Biggl\{
u(c,h)
+
\beta\,\mathbb{E}_t\bigl[
V_{t+1}\bigl(R^{f\prime}(m-\mathrm{pay}-c)+y',\;h',\;\mathrm{LTV}',\;z',s'\bigr)
\bigr]
\Biggr\}.
\]

### Adjust

\[
V^{\mathrm{adj}}_t
=
\max_{\substack{c,h^{\mathrm{new}},\mathrm{LTV}^{\mathrm{new}},a\\
\text{budget and origination constraints in §4}}}
\Biggl\{
u(c,h^{\mathrm{new}})
+
\beta\,\mathbb{E}_t\bigl[
V_{t+1}\bigl(R^{f\prime}a+y',\;h',\;\mathrm{LTV}',\;z',s'\bigr)
\bigr]
\Biggr\}.
\]

Expectations are over \(z'\sim\Pi^z(\cdot\mid z)\) and \(s'\sim\Pi^r(\cdot\mid s)\).

### Terminal period \(t=T-1\) (age \(\overline{a}\))

No continuation value. Housing is liquidated for the bequest margin:

\[
X = m + (1-\tau)h - \tau^{\mathrm{fix}}\mathbf{1}\{h>0\} - b
- \mathrm{rent}_T\mathbf{1}\{h=0\}
- \tau^{h}\Delta h\,\mathbf{1}\{h>0\}
=
\texttt{bequest\_wealth}(m,h,\tau,\tau^{\mathrm{fix}},b)
- \mathrm{rent}_T\mathbf{1}\{h=0\}
- \tau^{h}\Delta h\,\mathbf{1}\{h>0\}.
\]

A terminal renter who cannot pay rent dies with consumption \(10^{-12}\) and
leaves no bequest.

De Nardi (2004)-style warm-glow (same CRRA \(\rho\); De Nardi–Yang is the same
class with calibrated \((\phi,\kappa)\)):

\[
\upsilon(W)
=
\phi\cdot
\begin{cases}
\dfrac{(W+\kappa)^{1-\rho}-1}{1-\rho} & \rho\neq 1,\\
\log(W+\kappa) & \rho=1,
\end{cases}
\]

\[
V_T
=
\max_{c\in(0,X]}
\bigl\{
u(c,h) + \upsilon(X-c)
\bigr\}.
\]

Parameters: `bequest_phi` (\(\phi\), default 0 → consume all, \(c=X\)),
`bequest_k` (\(\kappa\), default \(10^{-4}\)). The wealth aggregator is a hook
for later housing/financial splits.

---

## 7. Joint Canada return process

Logs of demeaned financial and housing returns follow a bivariate AR(1)
(placeholder Canadian moments in `CanadaReturnParams`):

\[
\begin{pmatrix}
\varepsilon^f_{t+1}\\
\varepsilon^h_{t+1}
\end{pmatrix}
=
\begin{pmatrix}
\rho_f & 0\\
0 & \rho_h
\end{pmatrix}
\begin{pmatrix}
\varepsilon^f_t\\
\varepsilon^h_t
\end{pmatrix}
+
\begin{pmatrix}
\sigma_f & 0\\
0 & \sigma_h
\end{pmatrix}
\begin{pmatrix}
u^f_{t+1}\\
u^h_{t+1}
\end{pmatrix},
\]

with \(\mathrm{Corr}(u^f,u^h)=\gamma\) (`corr`).

Gross returns are scaled to hit target means \(\bar R^f\), \(\bar R^h\):

\[
R^i_t
=
\bar R^i\cdot
\frac{\exp(\varepsilon^i_t)}{\mathbb{E}[\exp(\varepsilon^i)]},
\qquad i\in\{f,h\}.
\]

Each margin is discretized by Rouwenhorst; the joint chain is the product grid
with a correlation tilt on transitions (`discretize_canada_returns`).

Gross returns below are **annual** placeholders; the model compounds them to
\(\Delta=\texttt{period\_years}\) before discretization.

---

## 8. Wealth-dependent financial volatility (simulation layer)

The **baseline solve** uses constant \(\sigma_f\). In simulation, optional
wealth scaling (`wealth_vol_kappa`, `wealth_vol_norm`) multiplies financial
risk for richer households:

\[
\sigma_f(W)
=
\sigma_f^{\mathrm{base}}\Bigl(1+\kappa\cdot\frac{W}{\bar W}\Bigr),
\qquad
W\approx a_{\mathrm{begin}}+h.
\]

Implemented in `simulate.py` / `run_wealth_vol.py`. Solving the DP with
state-dependent \(\sigma_f\) is not yet the default.

---

## 9. Simulation modes and DecisionSimulation

### Cohort vs panel

| Mode | API | Use |
|------|-----|-----|
| Cohort lifecycle | `simulate_cohort` / `model.simulate` | One birth cohort, ages `age_min`→`age_max` |
| Mixed-age panel | `simulate_panel` / `model.simulate_panel` | Cross-section with heterogeneous ages, $K$ calendar steps |

### Initial conditions

- **`InitialSample`**: user-provided arrays (`m`, `h`, `i_z`, `i_r`, optional `t_age`); CSV stub via `from_placeholder_csv`. Here `m` is initial liquid wealth. The first simulated period adds that period's labor income.
- **`InitialDistribution`**: default hurdle draw for young `(m, h)` from the SFS ages 25–29 fit (`params/young_wealth_hurdle.json`); `family="uniform"` restores the old independent uniforms; `vintage="2019"` uses the 2019-only fit; `mixed_ages=True` for panels. Draws are capped at `m_max=22`, `h_max=14`.

### Terminal age in panels

- `on_terminal="replace_young"` (default): replace with a new young draw (fixed $N$).
- `on_terminal="exit"`: drop the agent (paths NaN afterward).

### `DecisionSimulation` map $\theta \mapsto m(\theta)$

Configurable class in `src/housing_finance/decision_simulation.py`:

1. Merge call-time $\theta$ (params / dict overrides) into a template.
2. Solve decision rules.
3. Run cohort and/or panel sims per flags.
4. Compute **placeholder** statistics (`statistics` / `moment_vector`).

Bind flags once, then use as an SMM primitive, e.g.
`lambda theta: decision_sim(theta).moment_vector`.

The older staggered OLG inequality script remains a separate demo
(`scripts/run_housing_finance_olg.py`).

---

## 10. OLG / inequality panels

Finite-lived cohorts can also be stacked into a calendar-time panel (legacy
demo). Net worth is

\[
W_t=m_t+h_t-b_t
\]

(or liquid + housing as stored in simulation). Inequality metrics (Gini, top
shares) are computed on the cross-section each calendar date
(`src/inequality.py`, `scripts/run_housing_finance_olg.py`).

---

## 11. Out of scope (this subproject)

- Default, refinance, and prepayment. Rent is the SHS age-income rule in §4. Mortgage accounting is in §3–§6 and [`MORTGAGE_STATE.md`](MORTGAGE_STATE.md). The durable-model scaffold remains in `../housing_mortgage/`.
- Loan-to-income calibration of the starter purchase and payment screens.
- General-equilibrium house prices
- Estimated \(g(\mathrm{age})\) is the SFS 11283 net-income profile (see §3); a richer earnings process can still replace it
- Estimated Canadian SMM (targets file is a placeholder only; optimizer not wired)
- Housing/financial split in bequest wealth (aggregator hook ready)

---

## 12. Code map

| Piece | Location |
|-------|----------|
| Age / period mapping | `src/age_grid.py` |
| Age-income \(g(\mathrm{age})\) (SFS net) | `src/housing_finance/income_age.py` |
| Utility + bequest | `src/housing_finance/utility.py` |
| Mortgage payment and LTV translation | `src/housing_finance/mortgage.py` |
| Renter rent rule | `src/housing_finance/rent.py` |
| VFI keep/adjust / terminal | `src/housing_finance/solve.py` |
| Grids / solve / simulate API | `src/housing_finance/model.py` |
| Initial conditions | `src/housing_finance/initial.py` |
| Cohort / panel sims | `src/housing_finance/simulate.py` |
| DecisionSimulation ($\theta\mapsto m$) | `src/housing_finance/decision_simulation.py` |
| Joint returns | `src/returns_ca.py` |
| Inequality helpers | `src/inequality.py` |
| Lifecycle means / quantiles | `src/lifecycle_profiles.py` |
| Check notebook | `notebooks/02_run_and_check_housing_finance.ipynb` |
