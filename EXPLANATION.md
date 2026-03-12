# Pairs Trading (Statistical Arbitrage) — Complete Explanation

## Project Overview

**Pair**: HDFC Bank (HDFCBANK.NS) vs ICICI Bank (ICICIBANK.NS)
**Strategy**: Mean-reversion on the cointegrated spread
**Data**: 3 years of daily closing prices (~741 trading days)

### What is Pairs Trading?

Pairs trading is a **market-neutral** strategy. We pick two stocks that historically move together (e.g., two banks in the same sector). When they temporarily diverge, we bet they'll converge again — go long the underperformer and short the outperformer. Because we're always long one and short the other, broad market moves cancel out. We only profit (or lose) based on the *relative* movement between the two.

---

## Step-by-Step Walkthrough

### Step 1: Data Fetching (`fetch_data`)

**What it does**: Downloads 3 years of daily closing prices for both stocks using `yfinance`.

**Why 3 years?**
- Cointegration tests need at least 250+ observations to be statistically reliable
- More data = more trade cycles to backtest against, giving more confidence in results

**Missing data handling**: We forward-fill then back-fill. Forward-fill carries the last known price into gaps (e.g., if one exchange has a holiday the other doesn't). Back-fill handles any leading NaNs at the start.

**Key code**:
```python
raw = yf.download([ticker1, ticker2], period=period, auto_adjust=True)
close = raw["Close"]
df = pd.DataFrame({"HDFC": close[ticker1], "ICICI": close[ticker2]})
df = df.ffill().bfill()
```

---

### Step 2: Cointegration Test (`test_cointegration`)

**What it does**: Runs the Engle-Granger cointegration test to determine if the pair is suitable for pairs trading.

**What is cointegration?**
- Individual stock prices are **non-stationary** — they wander randomly with no fixed mean
- Two stocks are **cointegrated** if there exists a linear combination of them that IS stationary
- In plain terms: they may drift apart temporarily, but they always come back together
- This is fundamentally different from **correlation** — two stocks can be highly correlated but not cointegrated (they trend together but never revert when they diverge)

**The Engle-Granger test (2 steps)**:
1. Regress Stock A on Stock B using OLS
2. Test if the residuals (the spread) are stationary using the ADF test

**Interpretation**:
- Null hypothesis: "No cointegration" (the pair does NOT mean-revert)
- If p-value < 0.05: Reject the null → pair IS cointegrated → strategy is viable
- If p-value >= 0.05: Fail to reject → pair is NOT cointegrated → strategy may not work

**Key code**:
```python
score, p_value, _ = coint(df["HDFC"], df["ICICI"])
```

**Interview talking point**: Cointegration is the *statistical prerequisite* for pairs trading. Without it, the spread may diverge permanently and never revert, causing unlimited losses.

---

### Step 3: Hedge Ratio (`calculate_hedge_ratio`)

**What it does**: Runs OLS regression `HDFC = alpha + beta * ICICI + epsilon` to find the hedge ratio (beta).

**What is the hedge ratio?**
- Beta tells us how many shares of ICICI to trade for every share of HDFC
- If beta = 0.41, then for every 1 share of HDFC, we hedge with 0.41 shares of ICICI
- This makes the combined position **dollar-neutral** to common market movements

**Why OLS?**
- OLS minimizes the variance of the residuals (the spread), which is exactly what we want — we want the spread to be as stationary as possible
- The intercept (alpha) represents the long-term mean of the spread
- R-squared tells us how much of HDFC's variance is explained by ICICI

**Key code**:
```python
X = add_constant(df["ICICI"])
model = OLS(df["HDFC"], X).fit()
hedge_ratio = model.params.iloc[1]
```

---

### Step 4: Spread Calculation (`calculate_spread`)

**What it does**: Computes `Spread = HDFC - (beta * ICICI)` and verifies it's stationary.

**What is the spread?**
- The spread is the residual from the cointegrating regression
- It represents the "mispricing" between the two stocks
- If the pair is truly cointegrated, the spread should fluctuate around a stable mean

**ADF (Augmented Dickey-Fuller) Test**:
- Tests whether a time series has a unit root (is non-stationary)
- Null hypothesis: "Series has a unit root" (non-stationary)
- If p-value < 0.05: Spread IS stationary — mean-reversion is justified
- This is a second confirmation after the cointegration test

**Key code**:
```python
spread = df["HDFC"] - hedge_ratio * df["ICICI"]
adf_result = adfuller(spread.dropna())
```

---

### Step 5: Z-Score Calculation (`calculate_zscore`)

**What it does**: Normalizes the spread using a rolling window so we can set universal trading thresholds.

**Formula**: `Z-Score = (Spread - Rolling Mean) / Rolling Std Dev`

**Why rolling (not full-sample)?**
- The spread's mean and volatility can shift over time (regime changes)
- A rolling window adapts to recent market conditions
- Using the full sample would be "look-ahead bias" — using future data to make past decisions

**Why 25-day window?**
- ~1 trading month: balances responsiveness with stability
- Too short (5-10 days): noisy, too many false signals
- Too long (60+ days): slow to react to genuine mispricings

**Interpretation**:
- Z-Score = +2: Spread is 2 std devs ABOVE its recent mean (HDFC is relatively expensive)
- Z-Score = -2: Spread is 2 std devs BELOW its recent mean (HDFC is relatively cheap)
- Z-Score = 0: Spread is at its recent mean (fair value)

**Key code**:
```python
rolling_mean = spread.rolling(window=25).mean()
rolling_std = spread.rolling(window=25).std()
zscore = (spread - rolling_mean) / rolling_std
```

---

### Step 6: Trading Signals (`generate_signals`)

**What it does**: Converts Z-Scores into actionable trading positions.

**Rules**:
| Condition | Action | Position | What it means |
|-----------|--------|----------|---------------|
| Z-Score < -2 | Go LONG the spread | +1 | Buy HDFC, Sell ICICI (HDFC is cheap relative to ICICI) |
| Z-Score > +2 | Go SHORT the spread | -1 | Sell HDFC, Buy ICICI (HDFC is expensive relative to ICICI) |
| Z-Score crosses 0 | EXIT | 0 | Spread has reverted to mean, take profit |

**Why +/- 2 as thresholds?**
- 2 standard deviations means the spread is in the ~2.5% tail of its recent distribution
- This filters out noise and only trades on significant mispricings
- More conservative thresholds (e.g., 2.5) = fewer but higher-conviction trades
- Less conservative (e.g., 1.5) = more trades but more false signals

**Why exit at 0?**
- Z-Score = 0 means the spread has returned to its mean — the mispricing we bet on has corrected
- Holding beyond this point means we're no longer trading mean-reversion, we're speculating on trend

**Key code**:
```python
if current_position == 0:
    if z < -entry_threshold:
        current_position = 1.0   # Long spread
    elif z > entry_threshold:
        current_position = -1.0  # Short spread
elif current_position == 1.0 and z >= 0:
    current_position = 0.0       # Exit long
elif current_position == -1.0 and z <= 0:
    current_position = 0.0       # Exit short
```

---

### Step 7: Backtesting (`backtest`)

**What it does**: Calculates P&L and performance metrics as if we'd actually traded this strategy.

**P&L Calculation**:
```
Daily P&L = Position(yesterday) * (Spread(today) - Spread(yesterday))
```
- We use *yesterday's* position because we decide at market close and the P&L accrues the next day
- If we're long (+1) and the spread goes up, we profit
- If we're short (-1) and the spread goes down, we profit

**Performance Metrics**:

| Metric | Formula | What it tells you |
|--------|---------|-------------------|
| **Sharpe Ratio** | (Mean daily P&L / Std daily P&L) * sqrt(252) | Risk-adjusted return. > 1.0 is good, > 2.0 is excellent |
| **Max Drawdown** | Largest peak-to-trough decline in cumulative P&L | Worst-case loss from a peak — important for risk management |
| **Win Rate** | Winning trades / Total trades * 100 | % of trades that made money. > 50% is decent for mean-reversion |
| **Total P&L** | Sum of all daily P&Ls | Bottom line — did we make or lose money? |

**Trade extraction** (`_extract_trades`):
- A "trade" = a complete round-trip from entry to exit
- We detect entries (position goes from 0 to ±1) and exits (±1 back to 0)
- Each trade's P&L = direction * (exit_spread - entry_spread)

**Key code**:
```python
daily_pnl = positions.shift(1) * spread.diff()
cumulative_pnl = daily_pnl.cumsum()
sharpe = (trading_days_pnl.mean() / trading_days_pnl.std()) * np.sqrt(252)
max_drawdown = (cumulative_pnl - cumulative_pnl.cummax()).min()
```

---

### Step 8: Visualizations (`plot_results`)

Four charts are generated:

1. **Normalized Stock Prices**: Both stocks scaled to base 100 at the start. Shows how they move together (and where they diverge). Divergences = trading opportunities.

2. **Spread Over Time**: The raw spread (HDFC - beta * ICICI) with its mean marked. You can visually see the mean-reverting behavior (or lack thereof).

3. **Z-Score with Trading Signals**: The normalized spread with ±2 threshold lines. Green triangles = long entries, red triangles = short entries, X marks = exits. This is the "decision chart."

4. **Cumulative P&L**: The bottom line. Green shading = profitable periods, red shading = losing periods. Shows the equity curve of the strategy.

---

### Step 9: Summary Report (`print_summary`)

Prints a formatted table with all key metrics for quick reference.

---

## Backtest Results

### Full 3-Year Window (2023-03-13 to 2026-03-12)

| Metric | Value |
|--------|-------|
| Date Range | 2023-03-13 to 2026-03-12 |
| Trading Days | 741 |
| Cointegration p-value | 0.3361 |
| Cointegrated? | No |
| Hedge Ratio (beta) | 0.4069 |
| ADF p-value (spread) | 0.1491 |
| Spread Stationary? | No |
| Number of Trades | 19 |
| Win Rate | 57.9% |
| Total P&L | -35.28 |
| Sharpe Ratio | -0.17 |
| Max Drawdown | -148.74 |

**Verdict**: Over the full 3-year period, the pair is NOT cointegrated (p=0.34). The strategy loses money despite a 58% win rate because the losing trades are larger — the spread sometimes diverges instead of reverting.

### 2024 Calendar Year (2024-01-01 to 2024-12-31) — The Sweet Spot

| Metric | Value |
|--------|-------|
| Date Range | 2024-01-01 to 2024-12-31 |
| Trading Days | 246 |
| Cointegration p-value | 0.0236 |
| Cointegrated? | **Yes** |
| Hedge Ratio (beta) | 0.5250 |
| Number of Trades | 8 |
| Win Rate | **100.0%** |
| Total P&L | **+170.31** |
| Sharpe Ratio | **2.89** |
| Max Drawdown | -62.10 |

**Verdict**: In 2024, the pair IS cointegrated (p=0.02). The strategy is highly profitable — 8 trades, all winners, Sharpe ratio of 2.89 (excellent by any standard). This demonstrates that cointegration is not a permanent property; it comes and goes depending on market regimes.

### What This Tells Us

The contrast between these two windows is the most important takeaway:

1. **Cointegration is time-varying** — a pair can be cointegrated in one period and not another. In 2024, both banks were closely tied (similar rate cycle exposure, regulatory environment). Over the full 3 years, structural shifts (mergers, policy changes) broke the relationship.

2. **The strategy works when the prerequisite holds** — when the pair IS cointegrated (2024), the strategy delivers exceptional results. When it's NOT (full 3y), it loses money. This validates the entire approach.

3. **Regime detection is key in production** — rather than blindly running the strategy, a production system would monitor cointegration in a rolling window and only trade during cointegrated regimes.

You can test any date range yourself:
```bash
python3 pairs_backtest.py --start 2024-01-01 --end 2024-12-31
python3 pairs_backtest.py --start 2025-01-01                    # 2025 onwards
python3 pairs_backtest.py --start 2023-06-01 --end 2024-06-30   # mid-to-mid
```

---

## Key Interview Talking Points

### 1. Why did the strategy lose money on the full 3-year window?
The pair is **not cointegrated** in this 3-year window (p=0.34). The spread is not stationary (ADF p=0.15), meaning it doesn't reliably revert to its mean. Despite a 58% win rate, the losing trades were larger than the winners because the spread sometimes kept diverging instead of reverting.

### 2. But it works perfectly in 2024 — how do you explain that?
Cointegration is **not a permanent property**. It depends on the market regime. In 2024, both HDFC and ICICI were driven by the same macro factors (RBI rate cycle, similar loan book composition, Indian banking sector momentum). The cointegration p-value drops to 0.02, the spread becomes genuinely stationary, and every single trade reverts as expected — 8/8 winners with a Sharpe of 2.89.

### 3. What would you do differently in production?
- **Dynamic hedge ratio**: Recalculate using a rolling window (e.g., 60-day OLS) instead of a single full-sample regression, since the relationship between the stocks can shift over time.
- **Rolling cointegration check**: Test cointegration periodically and only trade during cointegrated regimes.
- **Stop losses**: Add a stop-loss (e.g., exit if Z-Score exceeds 3.5) to cap losses on trades where the spread doesn't revert.
- **Transaction costs**: Include brokerage fees, slippage, and bid-ask spread in the backtest.
- **Pair selection**: Screen a universe of stocks to find the most cointegrated pairs, rather than picking a pair manually.

### 3. Why pairs trading over other strategies?
- **Market neutral**: Doesn't depend on market direction. Profits in both bull and bear markets.
- **Statistically grounded**: Based on cointegration theory with clear mathematical foundations.
- **Risk management**: Natural hedge — long one stock, short the other.
- **Measurable edge**: The cointegration test tells you *before* trading whether the strategy should work.

### 4. What is the difference between correlation and cointegration?
- **Correlation**: Two stocks move in the same direction at the same time. Can be temporary.
- **Cointegration**: A linear combination of two stocks is stationary (mean-reverting). This is a long-run equilibrium relationship.
- Example: A drunk person and their dog are correlated (both walking roughly the same direction). But the dog on a leash is cointegrated with the person — the leash ensures they can't drift too far apart.

### 5. Libraries and tools used
| Library | Purpose |
|---------|---------|
| `yfinance` | Fetching historical stock data from Yahoo Finance |
| `pandas` | Data manipulation and time series operations |
| `numpy` | Numerical computations |
| `statsmodels` | Cointegration test (`coint`), ADF test (`adfuller`), OLS regression |
| `matplotlib` | Generating all visualizations |
| `scipy` | Statistical functions (available if needed for extensions) |

---

See `README.md` for setup and usage instructions.
