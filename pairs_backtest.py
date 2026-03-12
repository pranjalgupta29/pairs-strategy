"""
Pairs Trading (Statistical Arbitrage) Backtesting System
=========================================================
Stocks: HDFC Bank (HDFCBANK.NS) vs ICICI Bank (ICICIBANK.NS)
Strategy: Mean-reversion on the cointegrated spread

The core idea: two stocks in the same sector tend to move together over time.
When the spread between them deviates significantly from its mean, we bet on
it reverting back. This is a market-neutral strategy — we're long one stock
and short the other, so broad market moves cancel out.
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — saves to file without blocking

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

DATA_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "price_data.csv")


# =============================================================================
# Step 1: Data Fetching
# =============================================================================

def fetch_data(ticker1: str, ticker2: str, period: str = "3y",
               refresh: bool = False,
               start: str = None, end: str = None) -> pd.DataFrame:
    """
    Download daily closing prices for two stocks using yfinance.

    Uses a local CSV cache (price_data.csv) to avoid hitting the API on every
    run. Pass refresh=True (or --refresh on the CLI) to re-download fresh data.

    Optional --start / --end flags let you filter to a custom date range.
    If only --start is given, data runs from that date to the latest available.
    If only --end is given, data runs from the earliest available to that date.

    We fetch 3 years of data to have enough history for:
    - Reliable cointegration testing (needs 250+ observations)
    - Meaningful backtesting with multiple trade cycles

    Returns a DataFrame with columns named after each ticker's short name.
    Missing data (holidays, delistings) is forward-filled then back-filled
    so we never have NaN gaps that would break our calculations.
    """
    print("=" * 60)
    print("STEP 1: Fetching Data")
    print("=" * 60)

    # Use cached CSV if it exists and refresh wasn't requested
    if not refresh and os.path.exists(DATA_CSV):
        df = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
        print(f"  Loaded from cache: {DATA_CSV}")
    else:
        # Download both tickers in a single call (more reliable than separate calls)
        raw = yf.download([ticker1, ticker2], period=period, auto_adjust=True)

        # yfinance returns MultiIndex columns: (Price, Ticker)
        # Extract the Close prices for each ticker
        close = raw["Close"]
        df = pd.DataFrame({
            "HDFC": close[ticker1],
            "ICICI": close[ticker2]
        })

        # Handle missing data: forward-fill first (carry last known price),
        # then back-fill any remaining leading NaNs
        df = df.ffill().bfill()

        # Drop any rows that are still NaN (shouldn't happen, but safety net)
        df = df.dropna()

        # Save to CSV for future runs
        df.to_csv(DATA_CSV)
        print(f"  Downloaded fresh data and saved to: {DATA_CSV}")

    # Apply optional date range filter
    if start:
        df = df.loc[start:]
    if end:
        df = df.loc[:end]

    if len(df) < 50:
        print(f"  WARNING: Only {len(df)} trading days in range. Results may be unreliable.")

    print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")
    print(f"  Total trading days: {len(df)}")
    print(f"  HDFC price range: ₹{df['HDFC'].min():.2f} - ₹{df['HDFC'].max():.2f}")
    print(f"  ICICI price range: ₹{df['ICICI'].min():.2f} - ₹{df['ICICI'].max():.2f}")
    print()

    return df


# =============================================================================
# Step 2: Cointegration Testing
# =============================================================================

def test_cointegration(df: pd.DataFrame) -> float:
    """
    Run the Engle-Granger cointegration test.

    Cointegration means: even though both stocks are non-stationary individually
    (prices wander randomly), there exists a LINEAR COMBINATION of them that IS
    stationary. In plain terms — they may drift apart temporarily, but they
    always come back together. This is what makes pairs trading work.

    The null hypothesis is "no cointegration". If p-value < 0.05, we reject
    the null and conclude the pair IS cointegrated.
    """
    print("=" * 60)
    print("STEP 2: Cointegration Test (Engle-Granger)")
    print("=" * 60)

    # coint() runs a two-step Engle-Granger test:
    #   1. Regress HDFC on ICICI
    #   2. Test if the residuals are stationary (ADF test on residuals)
    score, p_value, _ = coint(df["HDFC"], df["ICICI"])

    print(f"  Test statistic: {score:.4f}")
    print(f"  P-value: {p_value:.4f}")

    if p_value < 0.05:
        print("  ✓ Result: Pair IS cointegrated (p < 0.05)")
        print("    → The spread is mean-reverting. Strategy is viable.")
    else:
        print("  ✗ Result: Pair is NOT cointegrated (p >= 0.05)")
        print("    → WARNING: Strategy may not work well. Spread may not revert.")
    print()

    return p_value


# =============================================================================
# Step 3: Hedge Ratio Calculation
# =============================================================================

def calculate_hedge_ratio(df: pd.DataFrame) -> float:
    """
    Calculate the hedge ratio using OLS regression: HDFC = β × ICICI + ε

    The hedge ratio (β) tells us how many shares of ICICI to trade for every
    share of HDFC. For example, if β = 1.3, then for every 1 share of HDFC
    we go long, we short 1.3 shares of ICICI (or vice versa).

    This makes the combined position dollar-neutral to common market movements.
    """
    print("=" * 60)
    print("STEP 3: Hedge Ratio (OLS Regression)")
    print("=" * 60)

    # Add constant for the intercept term: HDFC = α + β × ICICI + ε
    X = add_constant(df["ICICI"])
    model = OLS(df["HDFC"], X).fit()
    hedge_ratio = model.params.iloc[1]  # β coefficient

    print(f"  Regression: HDFC = {model.params.iloc[0]:.4f} + {hedge_ratio:.4f} × ICICI")
    print(f"  Hedge Ratio (β): {hedge_ratio:.4f}")
    print(f"  R-squared: {model.rsquared:.4f}")
    print(f"  Interpretation: For every 1 share of HDFC, hedge with {hedge_ratio:.2f} shares of ICICI")
    print()

    return hedge_ratio


# =============================================================================
# Step 4: Spread Calculation
# =============================================================================

def calculate_spread(df: pd.DataFrame, hedge_ratio: float) -> pd.Series:
    """
    Calculate the spread: Spread = HDFC - (β × ICICI)

    The spread represents the "mispricing" between the two stocks.
    If the pair is truly cointegrated, this spread should be stationary —
    meaning it fluctuates around a stable mean and always reverts back.

    We verify stationarity with the Augmented Dickey-Fuller (ADF) test.
    """
    print("=" * 60)
    print("STEP 4: Spread Calculation & Stationarity Test")
    print("=" * 60)

    spread = df["HDFC"] - hedge_ratio * df["ICICI"]

    # ADF test: null hypothesis is "series has a unit root" (non-stationary)
    # If p-value < 0.05, we reject the null → spread IS stationary
    adf_result = adfuller(spread.dropna())
    adf_stat, adf_pvalue = adf_result[0], adf_result[1]

    print(f"  Spread mean: {spread.mean():.4f}")
    print(f"  Spread std dev: {spread.std():.4f}")
    print()
    print(f"  ADF Test for Stationarity:")
    print(f"    Test statistic: {adf_stat:.4f}")
    print(f"    P-value: {adf_pvalue:.4f}")

    if adf_pvalue < 0.05:
        print("    ✓ Spread IS stationary — mean-reversion strategy is justified")
    else:
        print("    ✗ Spread is NOT stationary — proceed with caution")
    print()

    return spread


# =============================================================================
# Step 5: Z-Score Calculation
# =============================================================================

def calculate_zscore(spread: pd.Series, window: int = 25) -> pd.Series:
    """
    Calculate the rolling Z-Score of the spread.

    Z-Score = (Spread - Rolling Mean) / Rolling Std Dev

    This normalizes the spread so we can set universal thresholds.
    A Z-Score of +2 means the spread is 2 standard deviations ABOVE its
    recent mean (HDFC is relatively expensive vs ICICI).
    A Z-Score of -2 means HDFC is relatively cheap vs ICICI.

    Window of 25 days ≈ 1 trading month. This balances responsiveness
    (detecting mispricings quickly) with stability (avoiding noise).
    """
    print("=" * 60)
    print("STEP 5: Z-Score Calculation")
    print("=" * 60)

    rolling_mean = spread.rolling(window=window).mean()
    rolling_std = spread.rolling(window=window).std()

    zscore = (spread - rolling_mean) / rolling_std

    print(f"  Rolling window: {window} days")
    print(f"  Z-Score range: [{zscore.min():.2f}, {zscore.max():.2f}]")
    print(f"  Current Z-Score: {zscore.iloc[-1]:.2f}")
    print()

    return zscore


# =============================================================================
# Step 6: Trading Signals
# =============================================================================

def generate_signals(zscore: pd.Series, entry_threshold: float = 2.0) -> pd.Series:
    """
    Generate trading signals based on Z-Score thresholds.

    Rules:
    - Z-Score < -2  → GO LONG the spread  (buy HDFC, sell ICICI)
      Rationale: spread is unusually low, expect it to increase
    - Z-Score > +2  → GO SHORT the spread (sell HDFC, buy ICICI)
      Rationale: spread is unusually high, expect it to decrease
    - Z-Score crosses 0 → EXIT (close all positions)
      Rationale: spread has reverted to mean, take profit

    Position values:
     +1 = long spread (long HDFC, short ICICI)
     -1 = short spread (short HDFC, long ICICI)
      0 = no position (flat)
    """
    print("=" * 60)
    print("STEP 6: Generating Trading Signals")
    print("=" * 60)

    positions = pd.Series(index=zscore.index, data=0.0)

    # Track current position state as we iterate through time
    current_position = 0.0

    for i in range(len(zscore)):
        z = zscore.iloc[i]

        if np.isnan(z):
            positions.iloc[i] = 0.0
            continue

        # Entry conditions: only enter if we're currently flat
        if current_position == 0:
            if z < -entry_threshold:
                current_position = 1.0   # Long spread
            elif z > entry_threshold:
                current_position = -1.0  # Short spread

        # Exit condition: Z-Score crosses zero (mean reversion achieved)
        elif current_position == 1.0 and z >= 0:
            current_position = 0.0
        elif current_position == -1.0 and z <= 0:
            current_position = 0.0

        positions.iloc[i] = current_position

    # Count trades (a trade = any position change)
    position_changes = positions.diff().fillna(0)
    num_entries = (position_changes != 0).sum()
    long_entries = ((positions == 1) & (positions.shift(1) != 1)).sum()
    short_entries = ((positions == -1) & (positions.shift(1) != -1)).sum()

    print(f"  Entry threshold: ±{entry_threshold} standard deviations")
    print(f"  Exit threshold: Z-Score crosses 0")
    print(f"  Total position changes: {num_entries}")
    print(f"  Long entries (buy spread): {long_entries}")
    print(f"  Short entries (sell spread): {short_entries}")
    print(f"  Days in market: {(positions != 0).sum()} / {len(positions)}")
    print()

    return positions


# =============================================================================
# Step 7: Backtesting
# =============================================================================

def backtest(df: pd.DataFrame, spread: pd.Series, positions: pd.Series) -> dict:
    """
    Calculate strategy performance metrics.

    P&L Calculation:
    - Daily P&L = Position(t-1) × (Spread(t) - Spread(t-1))
    - If we're long the spread and it goes up, we profit
    - If we're short the spread and it goes down, we profit

    We use spread CHANGES (not raw returns) because the spread itself
    is the thing we're trading. The position is taken at end of day
    and held until the next signal.
    """
    print("=" * 60)
    print("STEP 7: Backtesting Results")
    print("=" * 60)

    # Daily spread changes
    spread_changes = spread.diff()

    # Daily P&L: yesterday's position × today's spread change
    # We shift positions by 1 because we enter at close, so the P&L
    # accrues starting from the NEXT day
    daily_pnl = positions.shift(1) * spread_changes
    daily_pnl = daily_pnl.fillna(0)

    # Cumulative P&L
    cumulative_pnl = daily_pnl.cumsum()

    # --- Performance Metrics ---

    # Sharpe Ratio (annualized)
    # Only count days we're in the market to avoid diluting the ratio
    trading_days_pnl = daily_pnl[positions.shift(1) != 0]
    if len(trading_days_pnl) > 0 and trading_days_pnl.std() > 0:
        sharpe = (trading_days_pnl.mean() / trading_days_pnl.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max Drawdown
    running_max = cumulative_pnl.cummax()
    drawdown = cumulative_pnl - running_max
    max_drawdown = drawdown.min()

    # Win Rate: percentage of complete trades that were profitable
    # A "trade" = entry to exit, so we group by continuous position blocks
    trades = _extract_trades(positions, spread)
    if len(trades) > 0:
        winning_trades = sum(1 for t in trades if t > 0)
        win_rate = winning_trades / len(trades) * 100
    else:
        winning_trades = 0
        win_rate = 0.0

    # Total return as percentage of initial spread value
    total_pnl = cumulative_pnl.iloc[-1]

    results = {
        "daily_pnl": daily_pnl,
        "cumulative_pnl": cumulative_pnl,
        "total_pnl": total_pnl,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "num_trades": len(trades),
        "win_rate": win_rate,
        "winning_trades": winning_trades,
    }

    print(f"  Total P&L: ₹{total_pnl:.2f}")
    print(f"  Sharpe Ratio (annualized): {sharpe:.2f}")
    print(f"  Max Drawdown: ₹{max_drawdown:.2f}")
    print(f"  Number of round-trip trades: {len(trades)}")
    print(f"  Winning trades: {winning_trades} / {len(trades)}")
    print(f"  Win Rate: {win_rate:.1f}%")
    print()

    return results


def _extract_trades(positions: pd.Series, spread: pd.Series) -> list:
    """
    Extract individual round-trip trade P&Ls.

    A round-trip trade starts when we enter a position (0 → ±1)
    and ends when we exit (±1 → 0). The P&L of each trade is
    the spread change during the holding period, adjusted for direction.
    """
    trades = []
    entry_spread = None
    entry_direction = 0

    for i in range(1, len(positions)):
        prev_pos = positions.iloc[i - 1]
        curr_pos = positions.iloc[i]

        # Detect entry: flat → positioned
        if prev_pos == 0 and curr_pos != 0:
            entry_spread = spread.iloc[i]
            entry_direction = curr_pos

        # Detect exit: positioned → flat
        elif prev_pos != 0 and curr_pos == 0 and entry_spread is not None:
            exit_spread = spread.iloc[i]
            trade_pnl = entry_direction * (exit_spread - entry_spread)
            trades.append(trade_pnl)
            entry_spread = None
            entry_direction = 0

    return trades


# =============================================================================
# Step 8: Visualizations
# =============================================================================

def plot_results(
    df: pd.DataFrame,
    spread: pd.Series,
    zscore: pd.Series,
    positions: pd.Series,
    cumulative_pnl: pd.Series,
):
    """
    Generate 4 publication-quality charts:
    1. Normalized stock prices — shows how the two stocks move together
    2. Spread over time — the raw signal we're trading
    3. Z-Score with entry/exit markers — the decision layer
    4. Cumulative P&L — the bottom line
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(
        "Pairs Trading Backtest: HDFC Bank vs ICICI Bank",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # --- Plot 1: Normalized Prices ---
    # Normalize to 100 at start so both stocks are on the same scale
    ax1 = axes[0]
    norm_hdfc = df["HDFC"] / df["HDFC"].iloc[0] * 100
    norm_icici = df["ICICI"] / df["ICICI"].iloc[0] * 100
    ax1.plot(df.index, norm_hdfc, label="HDFC Bank", linewidth=1.2, color="#1f77b4")
    ax1.plot(df.index, norm_icici, label="ICICI Bank", linewidth=1.2, color="#ff7f0e")
    ax1.set_ylabel("Normalized Price (Base=100)")
    ax1.set_title("Normalized Stock Prices")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # --- Plot 2: Spread ---
    ax2 = axes[1]
    ax2.plot(spread.index, spread, color="#2ca02c", linewidth=1.0)
    ax2.axhline(spread.mean(), color="black", linestyle="--", alpha=0.5, label="Mean")
    ax2.set_ylabel("Spread (₹)")
    ax2.set_title("Spread: HDFC − (β × ICICI)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # --- Plot 3: Z-Score with Entry/Exit Points ---
    ax3 = axes[2]
    ax3.plot(zscore.index, zscore, color="#9467bd", linewidth=1.0, label="Z-Score")
    ax3.axhline(2.0, color="red", linestyle="--", alpha=0.7, label="Upper threshold (+2)")
    ax3.axhline(-2.0, color="green", linestyle="--", alpha=0.7, label="Lower threshold (−2)")
    ax3.axhline(0, color="black", linestyle="-", alpha=0.3)
    ax3.fill_between(zscore.index, 2.0, zscore.max() + 0.5, alpha=0.05, color="red")
    ax3.fill_between(zscore.index, -2.0, zscore.min() - 0.5, alpha=0.05, color="green")

    # Mark entry and exit points
    long_entries = (positions == 1) & (positions.shift(1) != 1)
    short_entries = (positions == -1) & (positions.shift(1) != -1)
    exits = (positions == 0) & (positions.shift(1) != 0)

    ax3.scatter(
        zscore.index[long_entries], zscore[long_entries],
        marker="^", color="green", s=80, zorder=5, label="Long entry"
    )
    ax3.scatter(
        zscore.index[short_entries], zscore[short_entries],
        marker="v", color="red", s=80, zorder=5, label="Short entry"
    )
    ax3.scatter(
        zscore.index[exits], zscore[exits],
        marker="x", color="black", s=60, zorder=5, label="Exit"
    )

    ax3.set_ylabel("Z-Score")
    ax3.set_title("Z-Score with Trading Signals")
    ax3.legend(loc="upper left", fontsize=8, ncol=3)
    ax3.grid(True, alpha=0.3)

    # --- Plot 4: Cumulative P&L ---
    ax4 = axes[3]
    ax4.plot(cumulative_pnl.index, cumulative_pnl, color="#d62728", linewidth=1.2)
    ax4.fill_between(
        cumulative_pnl.index, 0, cumulative_pnl,
        where=cumulative_pnl >= 0, alpha=0.15, color="green"
    )
    ax4.fill_between(
        cumulative_pnl.index, 0, cumulative_pnl,
        where=cumulative_pnl < 0, alpha=0.15, color="red"
    )
    ax4.axhline(0, color="black", linestyle="-", alpha=0.3)
    ax4.set_ylabel("Cumulative P&L (₹)")
    ax4.set_title("Cumulative Profit & Loss")
    ax4.set_xlabel("Date")
    ax4.grid(True, alpha=0.3)

    # Format x-axis dates
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    plt.savefig("pairs_backtest_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Chart saved to: pairs_backtest_results.png")


# =============================================================================
# Step 9: Summary Report
# =============================================================================

def print_summary(p_value: float, hedge_ratio: float, results: dict):
    """Print a formatted summary of all key metrics."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " PAIRS TRADING BACKTEST — SUMMARY REPORT ".center(58) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Pair: HDFC Bank / ICICI Bank".ljust(59) + "║")
    print(f"║  Strategy: Mean-Reversion (Z-Score ±2)".ljust(59) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Cointegration p-value:   {p_value:.4f}".ljust(59) + "║")
    coint_status = "Yes ✓" if p_value < 0.05 else "No ✗"
    print(f"║  Cointegrated:            {coint_status}".ljust(59) + "║")
    print(f"║  Hedge Ratio (β):         {hedge_ratio:.4f}".ljust(59) + "║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Number of Trades:        {results['num_trades']}".ljust(59) + "║")
    print(f"║  Winning Trades:          {results['winning_trades']}".ljust(59) + "║")
    print(f"║  Win Rate:                {results['win_rate']:.1f}%".ljust(59) + "║")
    print(f"║  Total P&L:               ₹{results['total_pnl']:.2f}".ljust(59) + "║")
    print(f"║  Sharpe Ratio:            {results['sharpe_ratio']:.2f}".ljust(59) + "║")
    print(f"║  Max Drawdown:            ₹{results['max_drawdown']:.2f}".ljust(59) + "║")
    print("╚" + "═" * 58 + "╝")


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """
    Orchestrate the full pairs trading backtest pipeline.

    Flow:
    1. Fetch historical price data
    2. Test for cointegration (statistical prerequisite)
    3. Calculate hedge ratio via OLS regression
    4. Compute the spread and verify stationarity
    5. Normalize spread into Z-Scores
    6. Generate entry/exit signals from Z-Score thresholds
    7. Backtest: calculate P&L and performance metrics
    8. Visualize everything
    9. Print summary report

    Usage:
        python3 pairs_backtest.py                              # cached CSV, full range
        python3 pairs_backtest.py --refresh                    # re-download from Yahoo
        python3 pairs_backtest.py --start 2024-01-01           # from Jan 2024 to latest
        python3 pairs_backtest.py --start 2024-01-01 --end 2024-12-31  # custom range
        python3 pairs_backtest.py --end 2025-06-30             # earliest to Jun 2025
    """
    parser = argparse.ArgumentParser(description="Pairs Trading Backtest")
    parser.add_argument(
        "--refresh", action="store_true",
        help="Re-download fresh price data from Yahoo Finance (ignores cached CSV)"
    )
    parser.add_argument(
        "--start", type=str, default=None,
        help="Start date for backtest range (YYYY-MM-DD). Default: earliest available"
    )
    parser.add_argument(
        "--end", type=str, default=None,
        help="End date for backtest range (YYYY-MM-DD). Default: latest available"
    )
    args = parser.parse_args()

    # Configuration
    TICKER_1 = "HDFCBANK.NS"
    TICKER_2 = "ICICIBANK.NS"
    ROLLING_WINDOW = 25        # ~1 trading month for Z-Score
    ENTRY_THRESHOLD = 2.0      # Enter when Z-Score exceeds ±2 std devs

    # Step 1: Fetch data (uses cache unless --refresh is passed)
    df = fetch_data(TICKER_1, TICKER_2, period="3y", refresh=args.refresh,
                    start=args.start, end=args.end)

    # Step 2: Test cointegration
    p_value = test_cointegration(df)

    # Step 3: Calculate hedge ratio
    hedge_ratio = calculate_hedge_ratio(df)

    # Step 4: Calculate spread
    spread = calculate_spread(df, hedge_ratio)

    # Step 5: Calculate Z-Score
    zscore = calculate_zscore(spread, window=ROLLING_WINDOW)

    # Step 6: Generate signals
    positions = generate_signals(zscore, entry_threshold=ENTRY_THRESHOLD)

    # Step 7: Backtest
    results = backtest(df, spread, positions)

    # Step 8: Visualize
    print("=" * 60)
    print("STEP 8: Generating Visualizations")
    print("=" * 60)
    plot_results(df, spread, zscore, positions, results["cumulative_pnl"])

    # Step 9: Summary
    print_summary(p_value, hedge_ratio, results)


if __name__ == "__main__":
    main()
