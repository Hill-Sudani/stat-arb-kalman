# Architecture and Empirical Study

## Executive summary

This repository asks a narrower and more defensible question than “can we
predict stock prices?”:

> After choosing a pair whose long-run relationship is statistically supported,
> can a causal mean-reversion rule exploit deviations from that relationship
> out of sample, after realistic frictions and defenses against data mining?

Five economically related ETF pairs are screened on a fixed five-year
calibration window. The pair is selected by an Engle–Granger p-value, not by
how its holdout-history chart looks. The selected pair, **XLI-VIS**, is
then held fixed while
three relationship models are compared over six non-overlapping yearly test
periods:

- **Static OLS:** one intercept and hedge ratio per training fold.
- **Kalman:** a hedge ratio and intercept that evolve after every new close.
- **Neural network:** a small fixed-architecture nonlinear challenger.

All daily positions are lagged by one trading day before they earn a return.
All models use the same entry threshold (absolute z-score 2.0), exit threshold
(absolute z-score 0.5), folds, gross-exposure normalization, and 3 basis points
of one-way commission plus slippage. The result is an experiment about
relationship modeling, not three differently tuned trading systems.

The empirical conclusion is in [Results](#results-and-honest-conclusion). Read
it as evidence from one fixed historical study—not as a claim of deployable
alpha or investment advice.

## Research topology

```mermaid
flowchart LR
    A["Yahoo adjusted daily closes<br/>2015–2025"] --> B["Fixed 2015–2019 calibration<br/>Engle–Granger screen"]
    B --> C["Lock primary pair"]
    C --> D["Rolling 3-year train<br/>1-year test"]
    D --> E["Static OLS"]
    D --> F["Kalman filter"]
    D --> G["Small MLP"]
    E --> H["One-day-lagged positions<br/>gross and net P&L"]
    F --> H
    G --> H
    H --> I["Sharpe, drawdown,<br/>year-by-year stability"]
    H --> J["Deflated Sharpe<br/>15 declared trials"]
    H --> K["2,000 timing permutations<br/>within each test year"]
    I --> L["Honest comparison"]
    J --> L
    K --> L
```

The source modules deliberately follow this flow:

| Module | Responsibility |
| --- | --- |
| `config.py` | Predeclared assets, dates, folds, thresholds, costs, seeds, and model sizes |
| `data.py` | Download, cache, validate, synchronize, and chronologically split prices |
| `cointegration.py` | OLS, ADF diagnostics, Engle–Granger screen, significance-based selection |
| `kalman.py` | Explicit predict/innovation/update equations and chronological Q selection |
| `neural.py` | Lagged features, scaling, fixed MLP, and local nonlinear hedge derivative |
| `backtest.py` | Shared signal state machine, one-day lag, weights, turnover, costs, liquidation |
| `metrics.py` | Return, Sharpe, volatility, drawdown depth and duration, fold summaries |
| `robustness.py` | Deflated Sharpe probability and return-alignment permutation null |
| `pipeline.py` | Full declared trial set, artifact persistence, and figures |
| `report.py` | Regenerates this document’s empirical tables from CSV artifacts |

## 1. Foundations: stationarity and cointegration

### 1.1 Stationarity

A weakly stationary series has a time-invariant mean, variance, and
autocovariance structure. Informally, its probability behavior does not keep
drifting merely because the calendar moved forward. This matters because
“unusually high relative to its historical distribution” is meaningful only
when that distribution is stable enough to be a useful reference.

Most asset price levels are non-stationary. A price can wander for years,
experience permanent shocks, and settle around no fixed mean. Regressing one
unrelated wandering price on another often produces a high \(R^2\) and
significant-looking coefficients—the classic spurious-regression problem. The
regression seems persuasive because both series trend, not because they share a
stable economic relationship.

The augmented Dickey–Fuller (ADF) test used here has:

- \(H_0\): the series has a unit root and is non-stationary.
- \(H_1\): the series is stationary under the chosen deterministic terms.

A small p-value is evidence against a unit root; it is not proof of perfect
stationarity. The test has limited power, depends on lag specification, and can
be fooled by structural breaks.

### 1.2 Cointegration in plain English

Two prices can each wander on their own while a particular weighted difference
between them keeps returning toward a stable level. That is cointegration.
Imagine two people independently meandering down a trail while connected by an
elastic cord. Neither person returns to one geographic mean, but the distance
between them cannot wander without bound. The individual locations resemble
non-stationary prices; the cord length resembles a stationary spread.

With log prices \(y_t = \log(P^Y_t)\) and \(x_t = \log(P^X_t)\), the static
relationship is

\[
y_t = \alpha + \beta x_t + \epsilon_t.
\]

The estimated spread is

\[
s_t = y_t - \hat{\alpha} - \hat{\beta}x_t.
\]

If \(y_t\) and \(x_t\) are individually non-stationary but \(s_t\) is
stationary, they are cointegrated. \(\beta\) is the hedge ratio in log-price
space: it says how much exposure to X is associated with one exposure to Y.

Why this is tradeable *in principle*: a large positive spread says Y is
expensive relative to the fitted relationship, so a mean-reversion trade shorts
Y and buys beta-weighted X. A large negative spread does the reverse. If there
is no stable spread, “far from the mean” may simply be a permanent regime shift,
and doubling down is dangerous.

Cointegration is necessary evidence for this strategy family, not sufficient
evidence of profit. Reversion can be too slow, disappear after selection,
generate too few trades, or be smaller than trading costs.

### 1.3 Engle–Granger selection

The Engle–Granger procedure:

1. fit \(y_t = \alpha + \beta x_t + \epsilon_t\) by OLS;
2. test the fitted residuals for a unit root using critical values adjusted for
   the fact that the residuals were estimated;
3. reject “no cointegration” when the test p-value is below the predeclared
   0.05 level.

Orientation is fixed as the first ticker regressed on the second. Trying both
directions and retaining the better p-value would be another hidden trial. The
final screen uses only 2015–2019. Looking at 2020–2025 to choose the pair would
contaminate every reported test.

#### Protocol-change disclosure

The first implementation attempted a shorter 2015–2017 screen. All five
candidates failed the 5% threshold; the best was XLI–VIS at approximately
p=0.174, so the code refused to start a strategy backtest. Price levels rather
than logs also failed, ruling out a cosmetic transformation fix. Before
calculating any strategy P&L, the calibration period was widened to five years
to address the low power of a three-year residual unit-root test. The strategy
holdout therefore begins in 2020.

This was a researcher degree of freedom and is disclosed rather than rewritten
as if it never happened. The 15-trial DSR correction covers the five pairs
times three performance models; it does **not** magically erase this screen
revision. That is one reason the final evidence is framed conservatively. A
future replication should keep the five-year rule fixed on new data.

### Measured calibration screen

| Rank | Pair    | Train N | OLS beta | EG stat | EG p   | Spread ADF p | p < 0.05 |
| ---- | ------- | ------- | -------- | ------- | ------ | ------------ | -------- |
| 1    | XLI-VIS | 1258    | 1.0456   | -3.452  | 0.0369 | 0.00935      | yes      |
| 2    | XLF-VFH | 1258    | 1.0012   | -2.562  | 0.252  | 0.101        | no       |
| 3    | SPY-IVV | 1258    | 1.0043   | -1.915  | 0.572  | 0.325        | no       |
| 4    | XLK-VGT | 1258    | 0.9247   | -1.591  | 0.725  | 0.488        | no       |
| 5    | XLE-VDE | 1258    | 0.9025   | -0.615  | 0.955  | 0.868        | no       |

The primary pair is the significant candidate with the smallest p-value:
**XLI-VIS**. Similar-index ETF pairs are useful for a relationship
study because their holdings create a strong economic link, but that same
similarity usually leaves a tiny raw spread and fierce competition. A strong
cointegration result should therefore not be confused with an easy profit.

## 2. Static strategy baseline

For each test year:

1. take only the prior three calendar years;
2. fit OLS once on training log prices;
3. calculate the training spread mean \(\mu_s\) and sample standard deviation
   \(\sigma_s\);
4. freeze \(\hat{\alpha}\), \(\hat{\beta}\), \(\mu_s\), and \(\sigma_s\);
5. in the test year, calculate

\[
z_t = \frac{y_t - \hat{\alpha} - \hat{\beta}x_t - \mu_s}{\sigma_s};
\]

6. enter long spread at \(z_t \le -2\), short spread at \(z_t \ge 2\), and
   close when \(|z_t| \le 0.5\).

The state remains open between entry and exit; this is not a fresh independent
bet every day. To compare beta values without changing gross leverage, a long
spread gets target weights

\[
w^Y_t = \frac{1}{1+|\beta_t|}, \qquad
w^X_t = \frac{-\beta_t}{1+|\beta_t|}.
\]

A short spread multiplies both by \(-1\). Thus
\(|w^Y_t|+|w^X_t|=1\) whenever a trade is open.

### Timing and costs

The adjusted closes at date \(t\) are unavailable until that close. A position
generated from \(z_t\) is shifted and earns the close-to-close return from
\(t\) to \(t+1\), never the return that produced \(z_t\). This one line of
causal ordering prevents a common and extremely flattering look-ahead bug.

Gross portfolio return is

\[
r^{gross}_{t+1} = w^Y_t r^Y_{t+1} + w^X_t r^X_{t+1}.
\]

Turnover is the absolute change in both weights. With 1 bp commission and 2 bp
slippage per one-way dollar traded,

\[
c_{t+1} = 0.0003
\left(|w^Y_t-w^Y_{t-1}| + |w^X_t-w^X_{t-1}|\right),
\]

\[
r^{net}_{t+1} = r^{gross}_{t+1} - c_{t+1}.
\]

Each yearly test fold is liquidated at its final close and charged for that
turnover. Taxes, borrow fees, funding, short-sale constraints, bid/ask
nonlinearity, and market impact are not modeled; the net result is still an
optimistic approximation to live implementation.

## 3. Walk-forward validation

### Why a random split is wrong

Random splitting assumes observations are exchangeable. Time series are not:
today’s distribution depends on market regime, features include lagged values,
and training on 2024 to “predict” 2020 gives the learner information from the
future. Even when no explicit future column exists, coefficient estimates,
normalization statistics, asset selection, and hyperparameters can all absorb
future structure. This is the time-series version of the same leakage principle
used in general ML: preprocessing and fitting must use only information
available before the prediction.

The project uses fixed rolling windows:

| Train | Test |
| --- | --- |
| 2017–2019 | 2020 |
| 2018–2020 | 2021 |
| 2019–2021 | 2022 |
| 2020–2022 | 2023 |
| 2021–2023 | 2024 |
| 2022–2024 | 2025 |

The test years do not overlap, so concatenating them creates one out-of-sample
daily return stream. Training windows may overlap; that is expected because a
real researcher at each date would reuse still-relevant historical data.

The fixed 2015–2019 calibration window alone selects the pair. In every fold,
scalers, static coefficients, spread moments, Kalman noise selection, and neural
weights are refit from scratch on that fold’s training data. No test return is
used to choose an entry threshold, architecture, or winner.

## 4. Adaptive hedge ratio: Kalman filter

### 4.1 Concept

A Kalman filter continuously updates a best estimate of an unobserved changing
quantity using noisy observations. It balances:

- **prior trust:** yesterday’s relationship is probably close to today’s;
- **new evidence:** today’s prices may reveal that the relationship moved.

This resembles online Bayesian linear regression. The estimate is a
distribution—mean plus covariance—not merely a point. Large uncertainty makes
the filter respond more to a new observation; large observation noise makes it
respond less.

Here the hidden state is

\[
\boldsymbol{\theta}_t =
\begin{bmatrix}\alpha_t \\ \beta_t\end{bmatrix},
\]

so a hedge ratio appropriate in 2020 is allowed to drift by 2023. The model is
not predicting an outright price direction. It is updating the contemporaneous
relationship used to define a relative-value residual.

### 4.2 State and observation equations

The state follows a random walk:

\[
\boldsymbol{\theta}_t =
\mathbf{F}\boldsymbol{\theta}_{t-1} + \mathbf{w}_t,
\quad \mathbf{F}=\mathbf{I},
\quad \mathbf{w}_t \sim \mathcal{N}(\mathbf{0},\mathbf{Q}).
\]

\(\mathbf{Q}=q\mathbf{I}\) is process noise. A small \(q\) says the relationship
changes slowly; a large \(q\) makes the estimate responsive but noisy.

The observation is

\[
y_t = \mathbf{H}_t\boldsymbol{\theta}_t + v_t,
\quad
\mathbf{H}_t = \begin{bmatrix}1 & x_t\end{bmatrix},
\quad
v_t \sim \mathcal{N}(0,R).
\]

\(R\) is observation-noise variance: how much ordinary spread noise remains
even when the state is correct.

### 4.3 Predict step

Given yesterday’s posterior mean
\(\hat{\boldsymbol{\theta}}_{t-1|t-1}\) and covariance
\(\mathbf{P}_{t-1|t-1}\):

\[
\hat{\boldsymbol{\theta}}_{t|t-1}
= \mathbf{F}\hat{\boldsymbol{\theta}}_{t-1|t-1}
= \hat{\boldsymbol{\theta}}_{t-1|t-1},
\]

\[
\mathbf{P}_{t|t-1}
= \mathbf{F}\mathbf{P}_{t-1|t-1}\mathbf{F}^{T}+\mathbf{Q}
= \mathbf{P}_{t-1|t-1}+\mathbf{Q}.
\]

The covariance grows by \(\mathbf Q\) because another day creates uncertainty
about how far the relationship may have drifted.

### 4.4 Innovation and its scale

Before assimilating today’s close, calculate the one-step prediction error:

\[
e_t = y_t-\mathbf{H}_t\hat{\boldsymbol{\theta}}_{t|t-1}.
\]

Its predictive variance is

\[
S_t = \mathbf{H}_t\mathbf{P}_{t|t-1}\mathbf{H}_t^T+R.
\]

The Kalman strategy’s z-score is the normalized innovation:

\[
z_t = \frac{e_t}{\sqrt{S_t}}.
\]

This is preferable to dividing by one full-sample residual standard deviation:
the denominator acknowledges current parameter uncertainty. Crucially, the
code records this prior innovation as the signal *before* updating the state.
Updating first and then calling the smaller posterior residual a forecast error
would blur cause and effect.

### 4.5 Update step

The Kalman gain is

\[
\mathbf{K}_t =
\mathbf{P}_{t|t-1}\mathbf{H}_t^T S_t^{-1}.
\]

The posterior state is

\[
\hat{\boldsymbol{\theta}}_{t|t}
= \hat{\boldsymbol{\theta}}_{t|t-1}+\mathbf{K}_t e_t.
\]

If uncertainty in the state is high relative to \(R\), \(\mathbf K_t\) is
larger and the new price moves \(\alpha_t,\beta_t\) more. If the observation is
believed noisy, the gain is smaller.

The covariance update is conceptually

\[
\mathbf{P}_{t|t} =
(\mathbf{I}-\mathbf{K}_t\mathbf{H}_t)\mathbf{P}_{t|t-1}.
\]

The implementation uses the numerically safer Joseph form:

\[
\mathbf{P}_{t|t} =
(\mathbf{I}-\mathbf{K}_t\mathbf{H}_t)\mathbf{P}_{t|t-1}
(\mathbf{I}-\mathbf{K}_t\mathbf{H}_t)^T
+\mathbf{K}_t R\mathbf{K}_t^T.
\]

More precisely, the first term is
\((\mathbf{I}-\mathbf{K}_t\mathbf{H}_t)\mathbf{P}_{t|t-1}
(\mathbf{I}-\mathbf{K}_t\mathbf{H}_t)^T\); the code implements exactly that
matrix product and then symmetrizes floating-point roundoff.

### 4.6 Choosing noise without P&L overfitting

\(R\) is estimated from training OLS residual variance. The process-noise value
\(q\) is selected from a fixed grid
\(\{10^{-10},10^{-9},10^{-8},10^{-7},10^{-6}\}\) using the last 25% of the
training fold as a chronological validation segment. The objective is
one-step-ahead Gaussian negative log likelihood:

\[
\mathrm{NLL}_t =
\frac{1}{2}\left[\log(2\pi)+\log(S_t)+\frac{e_t^2}{S_t}\right].
\]

No trading return or test observation chooses \(q\). After selection, training
observations are replayed causally to warm the filter, and the untouched test
year begins from the last training posterior.

## 5. Neural-network challenger

The neural model exists to test a hypothesis, not decorate the repository:
does modest nonlinearity model the relationship better enough to overcome its
extra estimation error and turnover?

`scikit-learn`'s `MLPRegressor` is used instead of another from-scratch neural
network. A from-scratch network is excellent for demonstrating backpropagation,
but here it would conflate two questions: “does nonlinearity help?” and “is a
new optimizer implementation correct?” A mature implementation isolates the
statistical hypothesis and makes the comparison easier to reproduce.

The fixed network has two tanh hidden layers (16 and 8 units), L2 penalty
\(\alpha=10^{-3}\), deterministic seed 2027, and L-BFGS optimization. Inputs
are:

- current log X, known at signal close;
- five known lags of X log returns;
- five strictly lagged Y log returns.

The current Y close is the target, never an input. Every scaler and network is
fit only on the fold’s training data. The test spread is
\(\log(P^Y_t)-\widehat{\log(P^Y_t)}\), standardized by training residual
moments.

For position construction, the local nonlinear hedge ratio is a centered
finite-difference derivative:

\[
\beta_t^{NN} \approx
\frac{\hat y(x_t+h,\mathbf u_t)-\hat y(x_t-h,\mathbf u_t)}{2h},
\]

where \(\mathbf u_t\) contains the lagged-return features. The derivative is
converted back through the input and target scalers. A \([-5,5]\) numerical
guard catches pathological derivatives; gross exposure is normalized exactly
as for the other models.

This is a deliberately conservative challenger. It does not search
architectures or thresholds. A large hyperparameter search followed by
reporting the best network would enlarge the multiple-testing problem and make
an honest comparison harder.

## 6. Robustness controls

### 6.1 Sharpe ratio

With zero cash rate and daily returns,

\[
\widehat{SR}_{annual} =
\sqrt{252}\frac{\bar r}{s_r}.
\]

Sharpe combines average return with volatility, but it can look impressive by
chance, ignores path-dependent pain, assumes a stable data-generating process,
and is sensitive to skew, tails, serial dependence, and selection.

### 6.2 Deflated Sharpe Ratio

If 15 ideas are tried and only the best Sharpe is shown, the winner is partly
an order statistic: even zero-skill strategies produce a “best” backtest.
This project counts all five pairs times all three relationship models as
\(N=15\) declared trials.

#### Zero-trade trials and the DSR count

`XLK–VGT / Kalman` produced no entries in any out-of-sample fold. Its return
stream is identically zero, so the conventional Sharpe calculation is
\(0/0\): undefined, not evidence that the trial never existed. An earlier
implementation called `.dropna()` on the trial Sharpe vector before assigning
\(N\), which excluded this row and wrote `number_of_trials=14` even though 15
pair/model combinations had been attempted.

That exclusion was a bookkeeping error and made the expected-maximum-Sharpe
penalty slightly too lenient. The corrected policy is:

1. count every predeclared pair/model attempt, so \(N=15\);
2. omit the undefined zero-trade Sharpe only when estimating cross-trial
   dispersion, rather than inventing a numerical Sharpe for it;
3. leave the zero-trade strategy’s own Sharpe and DSR undefined because it has
   no return variance.

Thus the zero-trade result remains in the multiple-testing penalty, while the
report does not invent a Sharpe observation or probabilistic Sharpe statistic
for a strategy with no risk or trades. The separation is deliberate:
\(N=15\) measures search breadth, while the dispersion estimate uses the 14
finite Sharpe observations. Excluding the inactive attempt from \(N\) merely
because its metric is undefined would weaken DSR’s purpose: correcting for the
full search, not only the trials that produced convenient finite statistics.

Let \(\sigma_{\widehat{SR}}\) be the cross-trial standard deviation of daily
Sharpe estimates and \(\gamma\) the Euler–Mascheroni constant. The expected
maximum zero-skill Sharpe is approximated by

\[
SR^* = \sigma_{\widehat{SR}}
\left[
(1-\gamma)\Phi^{-1}\left(1-\frac{1}{N}\right)
+\gamma\Phi^{-1}\left(1-\frac{1}{Ne}\right)
\right].
\]

For the observed daily Sharpe \(\widehat{SR}\), sample skewness
\(\hat\gamma_3\), Pearson kurtosis \(\hat\gamma_4\), and \(T\) observations,
the deflated-Sharpe probability is

\[
DSR =
\Phi\left(
\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}
{\sqrt{1-\hat\gamma_3\widehat{SR}
+\frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}
\right).
\]

Interpretation: DSR is the probability-like confidence that the observed
Sharpe exceeds the selection-adjusted benchmark after accounting for finite
sample size and non-normal returns. It is not the probability the strategy will
make money next year. The independence approximation among trials is imperfect
because ETF pairs and models overlap; DSR is a useful penalty, not an oracle.

### 6.3 Monte Carlo permutation test

Simply shuffling an already computed strategy-return series cannot test Sharpe:
shuffling preserves its mean and standard deviation, so Sharpe is unchanged.
The implemented null instead breaks the economically relevant link.

For each of 2,000 repetitions:

1. keep the model’s actual daily positions and turnover;
2. within each test year, shuffle the paired \((r^Y_t,r^X_t)\) return rows
   together, preserving same-day cross-asset covariance and that year’s
   empirical return distribution;
3. recompute gross P&L from the unchanged positions and shuffled subsequent
   returns;
4. subtract the actual cost path;
5. record the resulting Sharpe.

The percentile is the fraction of null Sharpes below the actual Sharpe. The
one-sided Monte Carlo p-value uses the finite-sample correction

\[
p = \frac{1+\#\{SR^{null}\ge SR^{actual}\}}{1+B},
\]

where \(B=2000\).

Why this is stronger than DSR alone: DSR analytically penalizes search and
non-normality, but it does not directly test whether the strategy’s positions
were aligned with the returns that followed. The permutation test creates an
empirical “no timing relationship” world using the actual weights, returns,
costs, and yearly regimes. The tests answer complementary questions, so the
study asks both to pass (DSR at least 95%, permutation p at most 0.05) before
using the phrase “statistically credible in this sample.”

Limitations remain. IID row permutations destroy serial dependence inside a
year. A future extension should compare circular block permutations or a
stationary bootstrap, predeclaring block length before seeing results.

### 6.4 Regime consistency

An aggregate result can hide one lucky crisis year and five failures. The
year-by-year table reports every non-overlapping test fold. Wildly different
Sharpes, sign reversals, or all profit concentrated in one period indicate
regime dependence and possible historical overfitting. Consistency does not
prove future stability, but inconsistency is direct evidence against it.

### 6.5 Drawdown depth and duration

For wealth \(W_t=\prod_{i\le t}(1+r_i)\), running peak
\(M_t=\max_{i\le t}W_i\), and drawdown \(D_t=W_t/M_t-1\), maximum drawdown is
\(\min_t D_t\). Drawdown duration is the longest consecutive count of trading
days below the previous peak.

Two strategies can have equal final return while one experiences a 5% decline
for a month and the other a 40% decline for two years. Return alone ignores the
capital, risk limits, investor behavior, and career risk required to survive
the path. Drawdown duration also reveals “dead money” periods hidden by depth.

## 7. Results and honest conclusion

### 7.1 Aggregate out-of-sample comparison

| Model  | Gross return | Net return | Gross Sharpe | Net Sharpe | DSR probability | Permutation percentile | Permutation p | Gross max DD | Net max DD | Net DD days | Total costs |
| ------ | ------------ | ---------- | ------------ | ---------- | --------------- | ---------------------- | ------------- | ------------ | ---------- | ----------- | ----------- |
| static | 1.57%        | 1.09%      | 0.264        | 0.184      | 10.4%           | 98.8%                  | 0.0120        | -1.67%       | -1.73%     | 509         | 0.48%       |
| kalman | -0.91%       | -0.97%     | -0.244       | -0.261     | 0.9%            | 23.3%                  | 0.7671        | -1.96%       | -1.96%     | 1461        | 0.06%       |
| nn     | -24.85%      | -28.22%    | -0.487       | -0.573     | 0.0%            | 75.9%                  | 0.2414        | -38.15%      | -40.52%    | 1452        | 4.58%       |

`Gross` excludes modeled commission and slippage; `net` subtracts them.
Deflated Sharpe and permutation results are reported for the investable net
stream. “Total costs” is the cumulative sum of daily cost deductions, not the
compound difference between gross and net terminal wealth.

![Out-of-sample net equity curves](artifacts/figures/equity_curves.png)

![Out-of-sample hedge-ratio estimates](artifacts/figures/hedge_ratios.png)

![Permutation null distributions](artifacts/figures/permutation_nulls.png)

### 7.2 Non-overlapping period results

| Test year | Model  | Net return | Net Sharpe | Max DD  | DD days | Entries |
| --------- | ------ | ---------- | ---------- | ------- | ------- | ------- |
| 2020      | kalman | -0.97%     | -0.637     | -1.96%  | 206     | 1       |
| 2020      | nn     | -12.64%    | -0.792     | -22.25% | 197     | 13      |
| 2020      | static | 0.05%      | 0.039      | -1.06%  | 123     | 2       |
| 2021      | kalman | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2021      | nn     | -6.61%     | -0.758     | -7.54%  | 210     | 2       |
| 2021      | static | 0.82%      | 0.830      | -1.07%  | 141     | 2       |
| 2022      | kalman | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2022      | nn     | -3.13%     | -1.113     | -4.27%  | 187     | 1       |
| 2022      | static | -0.39%     | -0.316     | -1.02%  | 142     | 2       |
| 2023      | kalman | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2023      | nn     | 5.30%      | 1.988      | -1.86%  | 58      | 12      |
| 2023      | static | 0.99%      | 2.646      | -0.09%  | 228     | 1       |
| 2024      | kalman | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2024      | nn     | -13.41%    | -1.130     | -20.30% | 246     | 3       |
| 2024      | static | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2025      | kalman | 0.00%      | —          | 0.00%   | 0       | 0       |
| 2025      | nn     | -0.38%     | -0.121     | -1.79%  | 154     | 2       |
| 2025      | static | -0.37%     | -0.332     | -0.99%  | 166     | 1       |

Yearly Sharpe can be unstable when a fold contains few trades. The table is
there to expose that instability, not invite selecting the best year.

### 7.3 What won, and what the evidence actually supports

By aggregate out-of-sample **net Sharpe**, **static** ranked first at 0.184. The adaptive Kalman model did not beat the static baseline on net Sharpe. The neural network did not beat both simpler models on net Sharpe. This ranking is descriptive, not proof of a tradeable edge.

- **static:** passes the permutation gate but not the DSR gate (DSR=10.4%, permutation p=0.0120).
- **kalman:** passes neither predeclared robustness gate (DSR=0.9%, permutation p=0.7671).
- **nn:** passes neither predeclared robustness gate (DSR=0.0%, permutation p=0.2414).

Costs hurt **nn** most in cumulative-return points (3.37%), which is a warning that turnover can erase an apparently useful signal. A model is treated as statistically credible only when DSR and the empirical timing test agree; otherwise the correct conclusion is that this sample does not establish a robust edge.

**The comparison between models rests on very few trades.**

| Model  | Trades entered, 2020–2025 | Days in a position | Std of z-score (1 = as assumed) |
| ------ | ------------------------- | ------------------ | ------------------------------- |
| static | 8                         | 665                | 2.05                            |
| kalman | 1                         | 22                 | 0.62                            |
| nn     | 33                        | 1319               | 11.77                           |

The Kalman strategy entered one trade in six years, so its Sharpe ratio says nothing
about whether an adaptive hedge ratio is better or worse. What the study shows is that
this Kalman setup hardly ever trades.

The likely reason is the choice of \(R\). It is set to the variance of the OLS residual
*level* in training. That residual drifts slowly (lag-1 autocorrelation 0.94–0.99 in
the six training windows), so its variance is 9 to 65 times the variance of its daily
change. The filter then expects surprises much larger than the ones it gets, and
z-scores rarely reach 2. Estimating \(R\) by likelihood together with \(Q\) would be the
natural repair. It was not done here, because changing the rule after seeing the test
years would make them part of the search; it needs new data.

The other two z-scores are far too wide out of sample, so "2 standard deviations" does
not mean the same thing for the three models.

The three permutation p-values are not corrected for testing three models. With a
Bonferroni correction the static p-value is three times larger and still below 0.05.

No underperforming complex model is rescued with post-hoc threshold changes.
No losing period is deleted. The correct scientific outcome can be “the
relationship is real but the trade is not profitable after costs,” “adaptation
did not help,” or “the NN added estimation error.” Those findings are more
useful for research interviews than an implausibly smooth curve.

## 8. Reproduction commands and expected checks

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Pull/cache the real adjusted daily closes:

```powershell
python -m stat_arb_kalman download
```

Run the fixed calibration-window cointegration tests:

```powershell
python -m stat_arb_kalman cointegration
```

Run static and Kalman walk-forward baselines:

```powershell
python -m stat_arb_kalman backtest --models static,kalman
```

Run the neural-network comparison separately:

```powershell
python -m stat_arb_kalman nn
```

Run all 15 declared trials, calculate DSR, and perform 2,000 permutations for
each primary-pair model:

```powershell
python -m stat_arb_kalman robustness --permutations 2000
```

Regenerate this document from measured CSV files:

```powershell
python -m stat_arb_kalman report
```

Or reproduce everything in one command:

```powershell
python -m stat_arb_kalman run-all --permutations 2000
```

Run the invariant and numerical unit tests:

```powershell
pytest
```

Expected ranges for this pinned date interval and configuration:

- Cached prices should contain 10 ticker columns and roughly 2,700–2,800 trading-day rows for the fixed 2015–2025 interval.
- The first screen should select **XLI-VIS**. Its recorded Engle–Granger p-value is 0.0369; values can move slightly if Yahoo revises adjusted-price history, but it should remain below the predeclared 0.05 cutoff.
- The run should produce 6 non-overlapping test folds (2020 through 2025), 15 pair/model trials, and 3 primary-pair model comparisons.
- Primary-pair net Sharpes should remain approximately in [-0.77, 0.38]. This is a drift-detection band, not a promise of performance.
- With `--permutations 2000`, each model's null must contain exactly 2,000 finite Sharpe values and its reported percentile must be in [0, 100].
- `pytest` should finish with all tests passing. A materially different pair, fold count, or metric band is a prompt to inspect data revisions and package versions rather than to tune the strategy until the old answer returns.

Important artifacts:

| Artifact | Meaning |
| --- | --- |
| `data/raw/adjusted_close.csv` | Cached real adjusted closes used by every stage |
| `artifacts/cointegration_results.csv` | All five calibration-window tests and diagnostics |
| `artifacts/all_trial_daily.csv` | Daily output for 5 pairs × 3 models |
| `artifacts/primary_daily.csv` | Detailed primary-pair signals, weights, returns, costs |
| `artifacts/strategy_summary.csv` | Gross/net aggregate metrics plus DSR |
| `artifacts/fold_summary.csv` | Gross/net metrics for each non-overlapping test year |
| `artifacts/permutation_summary.csv` | Actual/null Sharpe comparison and p-values |
| `artifacts/permutation_null.csv` | All simulated null Sharpes |
| `artifacts/trial_returns.csv` | Signals, returns and costs of all 15 trials, without prices |
| `artifacts/signal_summary.csv` | Trades entered and z-score scale per trial |
| `artifacts/run_metadata.json` | Fixed configuration and selected pair |

Yahoo can revise adjusted histories after corporate actions. A result outside
the expected range is a reason to compare the cached input, library versions,
dates, and configuration—not a reason to tune until the published metric
returns.

## 9. What to verify manually

Automated tests reduce mistakes, but a strong project owner should be able to
audit the mechanics personally.

1. **One OLS row:** choose a training fold, form the design matrix
   \([1,\log X]\), solve \((X^TX)^{-1}X^Ty\), and compare alpha/beta with the
   first test row in `primary_daily.csv`.
2. **One static z-score:** calculate
   \((\log Y-\alpha-\beta\log X-\mu_s)/\sigma_s\) for one date and compare it
   with `z_score`.
3. **Signal state:** find the first \(|z|\ge2\), verify `desired_position` opens
   with the correct sign, remains open, and closes only once \(|z|\le0.5\).
4. **One-day lag:** on that entry date confirm both held weights are still
   zero; on the following trading day confirm the position appears.
5. **Gross normalization:** on an open date verify
   \(|w_Y|+|w_X|=1\).
6. **One daily P&L:** recompute \(w_Yr_Y+w_Xr_X\) and compare with
   `gross_return`.
7. **One cost row:** recompute both absolute weight changes, multiply by
   0.0003, and compare with `trading_cost`.
8. **Kalman predict:** take the prior covariance, add \(Q\), and reproduce
   \(\mathbf P_{t|t-1}\).
9. **Kalman innovation:** with known prior alpha/beta, compute
   \(e_t=y_t-\alpha-\beta x_t\), then compute \(S_t\) and \(e_t/\sqrt{S_t}\).
10. **Kalman update direction:** for a positive innovation, calculate
    \(\mathbf K_te_t\) and confirm the state moves in that vector’s direction;
    it need not mean beta always rises because intercept and beta update jointly.
11. **NN leakage:** inspect `relationship_features`; verify current Y is absent
    and all Y-return features are shifted by at least one day.
12. **Fold boundary:** confirm the last training date precedes the first test
    date and that no test date appears twice.
13. **Sharpe:** from one model’s net return column, recompute
    \(\sqrt{252}\bar r/s_r\) with sample standard deviation.
14. **Drawdown:** compound wealth, calculate running peaks and wealth/peak−1,
    then identify the reported minimum and longest underwater run.
15. **Permutation invariance:** verify each shuffled row keeps Y and X returns
    paired, while its date alignment to the position changes.
16. **Trial count:** enumerate 5 candidate pairs × 3 models and confirm DSR
    reports 15, not merely the three displayed primary strategies.
17. **Figure/data agreement:** read terminal wealth from the plotted curve and
    confirm it equals one plus the reported compound net return.

## 10. Limitations and next research steps

- **Adjusted-close execution is an approximation.** Signals and fills at the
  same official close are not operationally guaranteed. A stricter study would
  signal on close and enter next open with open-price data.
- **ETF overlap creates structural cointegration but little mispricing.** Fees
  and arbitrageurs can consume the tiny opportunity.
- **No borrow/funding model.** Short availability, rebates, margin, financing,
  and taxes can change net performance.
- **Fixed friction is simplistic.** Real spreads widen during volatility, just
  when signals and turnover may rise.
- **Engle–Granger assumes one stable cointegrating vector.** Structural breaks
  and nonlinear adjustment can invalidate it. Johansen is useful for more than
  two series; it is unnecessary for a single pair.
- **ADF and Engle–Granger have finite-sample limitations.** A failure to reject
  is not proof of no relationship, and rejection is not proof of permanence.
- **DSR trials are dependent.** Overlapping ETFs and shared signals violate the
  idealized independence approximation.
- **Permutation rows are IID within year.** A block permutation or stationary
  bootstrap would preserve more serial dependence.
- **Only one market family and frequency are studied.** Results may not
  generalize to single stocks, futures, intraday data, or another country.
- **Survivorship and availability:** these liquid ETFs all survived. A broad
  universe study would need point-in-time membership and delisting data.
- **Parameters are predeclared, not universally optimal.** Thresholds and
  windows are held fixed to constrain overfitting, but a different economic
  horizon may reasonably require different values tested in a new holdout.

High-value extensions are a structural-break detector that pauses trading, a
block-permutation null, bid/ask or next-open execution data, and a genuinely
untouched forward paper-trading period. Any extension should be registered
before viewing its holdout results and included in the trial count.

## 11. Likely interview questions

### 1. What is cointegration, and how is it different from correlation?

Correlation measures whether two variables move together over the sampled
horizon, usually in returns. It can be high without implying that their price
levels maintain a stable relationship. Cointegration says non-stationary price
levels share a linear combination that is stationary. For pairs trading that
distinction is central: correlation describes co-movement, while cointegration
provides statistical support for a spread that can meaningfully revert.

### 2. Why can regressing one price level on another be spurious?

Independent random walks can both trend and produce high \(R^2\), significant
t-statistics, and persistent residuals. Standard regression inference assumes
properties violated by unit-root series. I therefore test the residual with
Engle–Granger critical values and require evidence that it is stationary rather
than trusting regression fit or a chart.

### 3. What is stationarity, and why does the spread need it?

Stationarity means the distributional behavior—especially mean, variance, and
autocovariance—does not drift with time. A z-score interprets distance from a
historical mean. If the spread has a unit root, that mean is not an anchor;
being “two standard deviations away” may be a permanent change rather than a
temporary dislocation.

### 4. What are the null hypotheses in ADF and Engle–Granger?

ADF’s null is a unit root. Engle–Granger’s null is no cointegration, implemented
by testing the OLS residual with the appropriate nonstandard distribution.
Small p-values reject those nulls. They do not prove the alternative with
certainty or guarantee future stability.

### 5. Why select the pair only before the strategy holdout?

If I use the full history to identify the nicest pair, future test years have
already influenced model selection. The backtest would be conditional on
future information even if each fold’s OLS fit were chronological. Locking the
pair using 2015–2019 makes 2020 onward a genuine model evaluation. I also
disclose that an initial shorter screen failed and the calibration length was
revised before any P&L was run.

### 6. Why is a random train/test split wrong here?

Randomization lets later regimes influence coefficients, scalers, residual
variance, and hyperparameters used on earlier observations. Lagged samples are
also highly related, violating the intuition of exchangeable IID rows. Walk
forward reproduces the real information set: fit on the past, act on the next
period, then roll.

### 7. What is a hedge ratio?

It is the relative amount of X used against Y so the position targets the
relationship residual rather than outright market direction. In
\(\log Y=\alpha+\beta\log X+\epsilon\), beta is the sensitivity of log Y to log
X. The portfolio converts it to weights and normalizes gross exposure to one.
It reduces common exposure but does not guarantee exact market neutrality.

### 8. What does a Kalman filter do conceptually?

It recursively estimates a hidden changing state from noisy observations. It
predicts today’s state from yesterday’s estimate, measures today’s surprise,
and updates by a Kalman gain that balances state uncertainty against observation
noise. Here the hidden state is intercept plus hedge ratio.

### 9. Why might Kalman be better than static OLS in this project?

ETF composition, sector weights, volatility, and market microstructure change.
A beta fitted on the prior three years may be stale late in the next year. The
Kalman model can track gradual drift and scale its residual by predictive
uncertainty. It can also be worse: too much process noise chases ordinary
fluctuation, shrinks signals, and increases turnover.

### 10. What do Q and R mean?

\(Q\) is process-noise covariance: expected day-to-day movement in the hidden
alpha and beta. \(R\) is observation-noise variance: unexplained spread noise
when the state is correct. Larger Q makes the filter adapt faster; larger R
makes it trust new observations less. Their ratio largely determines
responsiveness.

### 11. What is the Kalman innovation, and why use it as the spread?

The innovation is today’s observed log Y minus the value predicted from the
*prior* state and current log X. It is the new information not explained by the
relationship known before assimilating today. Dividing by its predictive
standard deviation creates a time-varying z-score that accounts for parameter
uncertainty.

### 12. How did you avoid tuning the Kalman filter to returns?

The Q grid is fixed in configuration. Within each training fold, Q minimizes
chronological one-step prediction negative log likelihood on the last 25% of
training data. It never sees test data and never optimizes Sharpe. R comes from
training OLS residual variance.

### 13. Why lag positions by one day?

The close used to compute a signal cannot also earn the return ending at that
same close. I shift target weights one row, so signal \(t\) earns only return
\(t\rightarrow t+1\). Without the shift, the strategy benefits from information
it did not possess when the position supposedly began.

### 14. What is the Deflated Sharpe Ratio?

It asks whether an observed Sharpe exceeds the performance expected from the
best of many tried strategies, while also adjusting for finite sample size,
skewness, and kurtosis. I count 15 declared pair/model trials. A high DSR is
stronger than raw Sharpe but still rests on approximations, especially trial
independence.

### 15. Why does multiple testing matter if you report all pairs?

The act of highlighting the selected or best result creates selection bias even
when the other rows remain available. With enough zero-skill trials, one will
look good. Reporting all trials is transparency; DSR is an explicit penalty for
the search that produced the highlighted result.

### 16. What does the permutation test prove that DSR does not?

DSR analytically asks whether Sharpe clears a multiple-testing and non-normality
benchmark. The permutation test directly asks whether the actual time alignment
between positions and subsequent paired returns beats alignments expected under
a no-timing null. It uses the observed positions, costs, covariance, and yearly
return distributions. Neither proves future alpha, but together they challenge
different failure modes.

### 17. Why not shuffle the final strategy returns?

Sharpe depends on mean and standard deviation, both unchanged by reordering the
same values. That permutation would generate the identical Sharpe every time.
I shuffle paired asset-return rows relative to fixed positions, which destroys
the forecast link while preserving cross-asset same-day dependence.

### 18. What does great in-sample Sharpe but weak out-of-sample Sharpe imply?

The likely explanations are parameter overfit, multiple testing, regime change,
leakage, underestimated costs, or simple sampling luck. I would not respond by
re-tuning on the failed holdout and calling it validation. I would diagnose,
register a revised hypothesis, and test it on new untouched data.

### 19. How would you handle a regime change?

First detect rather than assume it: monitor innovation magnitude, rolling
cointegration evidence, parameter jumps, and residual half-life. A predeclared
risk rule could reduce or suspend exposure when diagnostics breach thresholds.
Then refit on information available at that point. I would not silently alter
the model using future knowledge of when the regime began.

### 20. Why report maximum drawdown and duration in addition to Sharpe?

Sharpe compresses returns into average divided by volatility and loses path
information. Maximum drawdown measures the deepest capital loss from a previous
peak; duration measures how long recovery took. They connect the backtest to
capital constraints, investor tolerance, and the practical chance a strategy
is abandoned before its average manifests.

### 21. Why might the neural network fail to beat OLS or Kalman?

The economic relationship is close to linear, daily samples per fold are
limited, and nonlinearity adds variance. An MLP can fit noise, produce unstable
local derivatives, or turn small errors into turnover. A simpler model can win
because its inductive bias matches the problem and its estimation error is
lower.

### 22. Why use `MLPRegressor` instead of your from-scratch network?

The project’s scientific question is whether nonlinear relationship modeling
adds out-of-sample value. Reimplementing optimization would add an unrelated
source of numerical and engineering error. I already demonstrate manual
backprop elsewhere; using a tested solver here isolates the quant hypothesis.

### 23. Does cointegration imply causality?

No. It is a statistical long-run relation, not proof that X causes Y or vice
versa. Both ETFs may respond to shared holdings and market factors. The
regression orientation is a modeling convention. Causal claims would require a
different research design.

### 24. What are the most important limitations before live deployment?

Close-based execution, fixed bps costs, absent borrow/funding and taxes,
adjusted-price data, structural breaks, dependent trials in DSR, IID
permutations, and one asset family. I would next use executable bid/ask or
next-open data, block-resampling nulls, point-in-time universes, a paper-trading
holdout, and explicit risk/kill rules.

### 25. If the simplest approach wins, is the project a failure?

No, but the result must be stated narrowly. The neural network traded often and lost
money before and after costs. The Kalman strategy entered only one trade, so this
sample does not say whether adaptivity helps. Honest negative evidence demonstrates experimental maturity. A
complex model should earn its complexity out of sample; it should not be
declared superior because it is more advanced.
