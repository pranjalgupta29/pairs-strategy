# Pairs Trading Backtest — HDFC Bank vs ICICI Bank

A statistical arbitrage backtesting system that trades the mean-reverting spread between HDFC Bank and ICICI Bank using cointegration analysis.

## Quick Start

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the backtest
python3 pairs_backtest.py
```

## Usage

```bash
# Default run — uses cached data if available, full date range
python3 pairs_backtest.py

# Re-download fresh data from Yahoo Finance
python3 pairs_backtest.py --refresh

# Backtest a specific date range
python3 pairs_backtest.py --start 2024-01-01 --end 2024-12-31

# Only specify start (runs to latest available date)
python3 pairs_backtest.py --start 2024-06-01

# Only specify end (runs from earliest available date)
python3 pairs_backtest.py --end 2025-06-30

# Combine: fresh download + custom range
python3 pairs_backtest.py --refresh --start 2024-01-01 --end 2024-12-31
```

### Flags

| Flag | Required | Description |
|------|----------|-------------|
| `--refresh` | No | Re-download price data from Yahoo Finance. Without this, cached `price_data.csv` is used. |
| `--start YYYY-MM-DD` | No | Start date for the backtest window. Default: earliest available. |
| `--end YYYY-MM-DD` | No | End date for the backtest window. Default: latest available. |

All flags are optional and can be combined freely.

## Output

- **Console**: Step-by-step results for each stage (cointegration test, hedge ratio, signals, performance metrics, summary table)
- **`pairs_backtest_results.png`**: 4-panel chart (normalized prices, spread, Z-Score with signals, cumulative P&L)
- **`price_data.csv`**: Cached price data (created on first run or `--refresh`)

## How It Works

1. **Fetch Data** — Download daily closing prices via yfinance (cached locally as CSV)
2. **Cointegration Test** — Engle-Granger test to verify the pair is mean-reverting
3. **Hedge Ratio** — OLS regression to find the dollar-neutral ratio
4. **Spread** — Calculate HDFC - (beta x ICICI) and verify stationarity via ADF test
5. **Z-Score** — Rolling normalization (25-day window) of the spread
6. **Signals** — Enter at Z-Score beyond +/-2, exit when it crosses 0
7. **Backtest** — Calculate P&L, Sharpe ratio, max drawdown, win rate
8. **Visualize** — Generate 4-panel chart saved as PNG
9. **Summary** — Print formatted results table

See `EXPLANATION.md` for a detailed walkthrough of every step with code snippets and interview talking points.

## Project Structure

```
pairs-strategy/
├── pairs_backtest.py          # Main backtest script
├── requirements.txt           # Python dependencies
├── EXPLANATION.md             # Detailed explanation of every step
├── README.md                  # This file
├── price_data.csv             # Cached price data (auto-generated)
└── pairs_backtest_results.png # Chart output (auto-generated)
```

## Dependencies

| Library | Purpose |
|---------|---------|
| yfinance | Historical stock data from Yahoo Finance |
| pandas | Data manipulation and time series |
| numpy | Numerical computations |
| statsmodels | Cointegration test, ADF test, OLS regression |
| matplotlib | Chart generation |
| scipy | Statistical functions |
