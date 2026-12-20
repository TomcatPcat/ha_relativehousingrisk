# Mortgage debt as a state: necessity and feasibility

This note studies whether the housing-finance model in [`MODEL.md`](MODEL.md)
needs mortgage debt, or loan-to-value (LTV), as an extra state, and whether a
sparse version of that state is feasible to solve. It leaves the modeling
choice open. Current liquid wealth and housing may be enough for some objects.
A rule may replace a debt state for others. An extra state may be required
only for a narrower set of questions.

The coded baseline has states \((m, h, z, s)\): liquid cash-on-hand, housing
stock, labor productivity, and the joint return state. Housing is fully owned
equity. Adjusting housing means selling at a proportional cost \(\tau\) and
buying a new stock with cash. There is no mortgage payment, no principal
balance, and no rent. Net worth in the coded model is \(W = m + h\).

The durable-model scaffold in
[`../../housing_mortgage/docs/MORTGAGE_DESIGN.md`](../../housing_mortgage/docs/MORTGAGE_DESIGN.md)
already writes a mortgage balance into that other project. This note does not
adopt that assumption for `portfolio_olg`.

---

## 1. What the current states record

At the start of a period the household knows cash-on-hand \(m\), the housing
stock \(h\), income state \(z\), and return state \(s\). The stock \(h\)
enters utility and, after depreciation and the housing return, becomes next
period's housing. On the adjust branch the household sells \(h\), pays
\(\tau h\), and reallocates \(x = m + (1-\tau)h\) across consumption, liquid
saving, and new housing.

That stock is a sufficient statistic for housing services and for unencumbered
housing wealth. It is also a sufficient statistic for the sale proceeds in the
current budget, because the model treats the whole stock as owned equity.

A mortgage breaks that identity. Sale proceeds become \((1-\tau)h - b\), where
\(b\) is the outstanding balance. Equity is \(h - b\). The required payment
depends on \(b\), the contract rate, and the remaining amortization, and the
payment is not a function of current \(h\) alone.

---

## 2. Necessity, by object

Necessity is a question about each object the model might be asked to
represent. A payment rule, an equity identity, an LTV limit at purchase, and a
cross-section of LTVs among owners with similar housing are different
requirements.

### 2.1 Payments

A mortgage payment is a claim on liquid resources. Its size follows the
outstanding balance, the interest rate, and the remaining term. Two owners
with the same current \(h\) can owe different balances if they bought at
different dates, put down different amounts, or have repaid different amounts
of principal.

Current \(h\) still matters for other housing margins: the market value of the
house, the cost of selling, and the room to borrow against the house. The
payment itself is a function of the remaining loan.

Whether that fact requires a new state depends on the payment object:

| Payment object | What must be known | Can \((m,h,z,s)\) supply it? |
|----------------|--------------------|------------------------------|
| No payment, as coded | Nothing about a loan | Yes. The current model has this object. |
| A user cost or payment share tied to current \(h\) or income | Current \(h\), income, and a rule | Yes, if the rule is allowed to ignore loan history. |
| The contractual payment on the household's own loan | Balance, rate, and remaining term | Only if those loan terms are recoverable from the current states. |
| A cash-flow constraint that the payment must be met from liquid wealth | The contractual payment, plus liquid resources | Same requirement as the contractual payment. |

A payment that differs across owners with the same \(h\) is the case in which
loan history is doing work. A payment that is a fixed share of \(h\) or of
income can be written with the current states, and it will not reproduce that
cross-owner difference.

### 2.2 Origination

At purchase, house size and the new loan are chosen together. The household's
cash, equity released by a sale, transaction costs, the down payment, and an
LTV or payment limit have to be consistent on that date. That consistency is a
constraint on the choice. It becomes a state requirement only if the chosen
loan continues to affect later budgets.

Two origination designs separate those roles:

- **Choice now, loan forgotten later.** The household picks a house and a loan
  subject to cash and an LTV cap. After purchase, later periods use a payment
  or equity rule that does not depend on the loan actually chosen. Origination
  can then be endogenous without carrying \(b\) forward. The later payment
  will not reflect the down payment that was chosen.
- **Choice now, loan kept later.** The balance chosen at purchase remains
  relevant for payments, sale proceeds, and equity. Then the origination
  choice and the later state are the same object.

A fixed origination rule, such as every buyer taking the LTV cap, removes the
loan choice. It does not by itself remove the need to know the balance later,
unless a further rule also pins the later balance to states already carried.

The phrase "fixed point at origination" refers to this joint consistency:
house value, loan, down payment, and the constraint ratio have to agree on the
purchase date. Agreement on that date is a static restriction. Persistence of
the agreed loan into later periods is the dynamic state question.

### 2.3 Principal, equity, and LTV

A payment splits into interest and principal. Principal repayment raises
equity even when the house price is unchanged. A price decline can raise LTV
while principal is still being paid. Equity and LTV are therefore

\[
\text{equity}_t = h_t - b_t,
\qquad
\mathrm{LTV}_t = \frac{b_t}{h_t}
\]

when the house price is normalized to one. Current \(h\) gives the house
value. It gives equity and LTV only when \(b\) is known.

Which movements can be read from \(h\) alone:

| Movement | Depends on | Recoverable from \(h\) alone? |
|----------|------------|-------------------------------|
| Housing services | \(h\) | Yes. |
| Unencumbered housing wealth, as coded | \(h\) | Yes. |
| Equity after a price change, with a known balance | \(h\) and \(b\) | Only the house-value part. |
| Equity increase from principal repayment | Fall in \(b\) | No. \(h\) can stay flat while equity rises. |
| LTV | \(b/h\) | No, unless \(b\) is a known function of \(h\) and other carried states. |

If the model continues to define net worth as \(m + h\), principal repayment
and mortgage debt are outside the wealth identity. Adding payments without
tracking \(b\) would also leave sale proceeds and equity mismeasured, because
the coded sale still returns \((1-\tau)h\).

### 2.4 When the balance can be recovered without a debt state

An extra debt state is unnecessary when \(b\) is a known function of states
the model already carries, or of a cheaper substitute state.

One recovery case is restrictive and still incomplete:

1. Every purchase uses the same origination rule, for example the same LTV.
2. Amortization is deterministic. There is no prepayment, refinance, or
   equity withdrawal.
3. The household carries time since the last purchase, or remaining term.
4. The original house value can be recovered from current \(h\) and the
   housing-return history since purchase.
5. The household has not changed houses except on a recorded purchase date.

Even then, current \(h\) and time since purchase do not reveal \(b\) by
themselves when house prices are stochastic. Original value equals current
value divided by the cumulative housing return since purchase. That
cumulative return is an aggregate history. In a life-cycle decision problem
the household state has to be sufficient given current information. The
outstanding balance is a compact summary of that loan history. Time since
purchase is a substitute only together with a rule that reconstructs the
original loan from the price path.

If origination LTV is itself a choice, time since purchase and current \(h\)
leave \(b\) unknown even with a known price path. Two recent buyers with the
same house value can have different balances because they put down different
amounts.

SFS 2023 differences in LTV among recent owners are evidence about the data.
They show that owners differ in leverage. They do not, by themselves, settle
whether this model must carry debt as a state. That depends on which of the
objects above the model is meant to match.

---

## 3. Feasibility against the current solver

The current solver stores, at each age,

\[
N_m \times N_h \times N_z \times N_r
= 28 \times 20 \times 3 \times 9
= 15{,}120
\]

points, using the default grids in
[`../src/housing_finance/model.py`](../src/housing_finance/model.py) and the
\(3 \times 3\) return chain in
[`../src/returns_ca.py`](../src/returns_ca.py). Continuation values are
interpolated in \((m, h)\) only, in
[`../src/housing_finance/solve.py`](../src/housing_finance/solve.py).

On the keep branch the solver searches `n_c` consumption shares of cash-on-hand.
On the adjust branch it searches new housing on the \(N_h\) grid and then
`n_c` consumption shares of the residual. With the default `n_c = 12`, an
adjusting household compares up to \(20 \times 12 = 240\) continuous
allocations, before the keep-or-adjust comparison.

### 3.1 What a debt or LTV grid multiplies

A mortgage grid with \(N_b\) points multiplies the state count by \(N_b\).
A grid of 10 balances raises one age from 15,120 points to 151,200. The keep
branch then also has to apply the payment rule at each balance. If
prepayment is a choice, keep gains another continuous margin.

The adjust branch changes more. A buyer who chooses both new housing and a
new loan searches over housing, loan size, and consumption. A coarse loan
choice on the same 10 points multiplies the current adjust search by about
10, and the new loan has to satisfy the cash and LTV constraints at that
node.

Interpolation becomes three-dimensional in \((m, h, b)\) or \((m, h,
\mathrm{LTV})\). Amortization and house-price changes both move the extra
state off its grid, so the continuation value has to be interpolated in that
dimension as well.

A dense continuous mortgage state is therefore expensive in this solver for
two separate reasons: the state count, and the joint choice of house and loan
at purchase. Sparsity addresses the state count. It leaves the joint choice
and the extra interpolation dimension in place, at a smaller scale.

### 3.2 Period length

Default \(T = 8\) spans ages 25 to 80, so each step is

\[
\Delta = \frac{55}{7} \approx 7.86
\]

years. A 25-year amortization covers a little more than three model periods.
A contractual payment over one step is the sum of many monthly payments, and
the within-period timing of income, payment, and consumption is collapsed
into one cash-on-hand constraint.

At this step size, a payment rule can represent the resources absorbed by the
loan over several years, and the principal repaid over those years. It cannot
represent a monthly liquidity constraint, a missed monthly payment, or a
within-year cash squeeze. Any mortgage accounting in the current age grid
inherits that limit. Changing \(T\) is outside this note.

### 3.3 Sparse candidates

These are computational options. None of them is a chosen design.

| Candidate | Extra state | What stays feasible | What is given up | New numerical burden |
|-----------|-------------|---------------------|------------------|----------------------|
| Coarse balance grid | \(b\) on a small set of points | Payments, equity, and sale proceeds can depend on the actual balance | Fine differences in balances between grid points | State count \(\times N_b\); interpolation in \(b\); loan choice at purchase if LTV is free |
| LTV grid | \(\mathrm{LTV} = b/h\), with \(b = \mathrm{LTV}\times h\) | LTV is bounded, which suits a short grid | The payment still depends on the dollar balance, and LTV moves when \(h\) moves | Same order of cost as a balance grid; price shocks push LTV off the grid, including above the origination cap |
| Time since purchase, or remaining term | A discrete duration | Cheap if the loan path is pinned by a rule | Free down payments, prepayment, and refinance | One small discrete state; reconstruction of \(b\) needs the rule in §2.4 |
| Discrete house sizes | Housing on a short menu; debt tracked inside each size | House choice becomes discrete, which can simplify the purchase problem | Continuous adjustment of \(h\), which the current model uses | Debt still has to be carried or recovered inside each size |
| Fixed origination and amortization rule, no debt state | None | Current grids and interpolation can stay in place | Heterogeneous down payments, and any payment that depends on the loan actually taken | Low, if the rule is a function of current states; incomplete if the rule needs purchase history |
| Simulation overlay | None in the decision problem | The current solve is unchanged | Housing choices ignore payments, LTV limits, and sale proceeds net of debt | Low. The overlay can describe balances only after choices have been made |

A coarse balance grid and a coarse LTV grid are feasible in the narrow sense
that \(N_b\) near 6 to 10 keeps the state count in the same order of magnitude
as a moderate increase in \(N_m\) or \(N_h\). They are less feasible in the
adjust branch, where house and loan are chosen together, and in interpolation,
which is currently two-dimensional. A duration state is feasible only with the
recovery assumptions in §2.4. A rule with no extra state is the cheapest
computationally, and it is feasible only for objects that the rule can express.

### 3.4 Features that raise the state requirement

Canadian mortgage institutions can add states or constraints. They are listed
here as requirements to examine, not as reasons to adopt a design.

- **Five-year terms and renewal.** The payment can change when the contract
  renews, even if amortization continues. A renewal rate that differs across
  households is another piece of loan history.
- **Stress-test qualification.** This is a constraint at origination or
  refinance. It can be imposed on the purchase choice without becoming a
  later state.
- **Insured high-LTV loans.** The origination cap and insurance premium depend
  on the chosen LTV. Like the stress test, this binds at purchase.
- **Refinance, prepayment, and home-equity borrowing.** Each one lets \(b\)
  change away from the amortization schedule. A duration state then ceases to
  recover the balance.
- **Default and negative equity.** These depend on \(b\) relative to \(h\),
  and on whether the payment can be met. They need the balance, or a
  substitute that recovers it.

---

## 4. Questions this note leaves open

The necessity question is purpose-specific:

- If the model only needs housing services and unencumbered housing wealth,
  the current states are enough.
- If the model needs a payment or equity path that differs across owners with
  the same house value, some record of the loan is required, either as \(b\),
  as LTV, or as a duration state plus a recovery rule.
- If the model needs an endogenous down payment that continues to affect
  later payments, the loan chosen at origination has to remain visible later.
- If the model needs only an LTV cap at purchase, that cap can be a
  constraint on the choice. Later periods still need a rule for the balance
  if payments or equity are to follow.

The feasibility question is also separate from necessity:

- A sparse debt or LTV grid can be stored and solved at moderate \(N_b\).
- The current adjust search and the current \((m,h)\) interpolation would
  both have to be extended.
- The default period of about 7.9 years can carry multi-year amortization
  totals. It cannot carry a monthly payment constraint.
- A no-extra-state rule is feasible to compute and is limited to the objects
  that rule can express.

No change to the solver, the grids, amortization, rent, default, or
calibration follows from this note.
