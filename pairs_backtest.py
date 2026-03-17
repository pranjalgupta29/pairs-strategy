"""
Pairs Trading (Statistical Arbitrage) Backtest
HDFC Bank vs ICICI Bank — mean-reversion on the cointegrated spread

Both stocks are in the same sector and tend to move together. When the spread
between them drifts too far from its mean, we bet on it coming back. Long one,
short the other, so broad market moves mostly cancel out.
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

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
    Results are cached to price_data.csv — pass refresh=True to re-download.

    3 years gives enough data for reliable cointegration testing (needs 250+
    observations) and enough trade cycles to be meaningful.

    Optional start/end let you filter to a specific date range after loading.
    Missing data is forward-filled then back-filled to avoid NaN gaps.
    """
    print("\n--- fetching data ---")

    if not refresh and os.path.exists(DATA_CSV):
        df = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
        print(f"  Loaded from cache: {DATA_CSV}")
    else:
        raw = yf.download([ticker1, ticker2], period=period, auto_adjust=True)
        close = raw["Close"]
        df = pd.DataFrame({
            "HDFC": close[ticker1],
            "ICICI": close[ticker2]
        })
        df = df.ffill().bfill()
        df = df.dropna()
        df.to_csv(DATA_CSV)
        print(f"  saved to {DATA_CSV}")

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
    Engle-Granger cointegration test.

    Both stocks are non-stationary on their own (prices wander), but if a linear
    combination of them IS stationary, the pair is cointegrated — they may drift
    apart temporarily but always come back. That's the whole basis for this trade.

    Null hypothesis: no cointegration. p < 0.05 means the pair passes.
    """
    print("\n--- cointegration test (Engle-Granger) ---")

    # Two-step test: regress HDFC on ICICI, then ADF test on the residuals
    score, p_value, _ = coint(df["HDFC"], df["ICICI"])

    print(f"  Test statistic: {score:.4f}")
    print(f"  P-value: {p_value:.4f}")

    if p_value < 0.05:
        print("  cointegrated (p < 0.05) — spread should mean-revert")
    else:
        print("  NOT cointegrated (p >= 0.05) — spread may not revert, be careful")
    print()

    return p_value


# =============================================================================
# Step 3: Hedge Ratio Calculation
# =============================================================================

def calculate_hedge_ratio(df: pd.DataFrame) -> float:
    """
    OLS regression to find the hedge ratio β: HDFC = α + β × ICICI + ε

    β tells us how many shares of ICICI to trade per share of HDFC to keep
    the combined position neutral to common market movements.
    """
    print("\n--- hedge ratio (OLS) ---")

    X = add_constant(df["ICICI"])
    model = OLS(df["HDFC"], X).fit()
    hedge_ratio = model.params.iloc[1]

    print(f"  Regression: HDFC = {model.params.iloc[0]:.4f} + {hedge_ratio:.4f} × ICICI")
    print(f"  Hedge Ratio (β): {hedge_ratio:.4f}")
    print(f"  R-squared: {model.rsquared:.4f}")
    print(f"  -> 1 share HDFC hedged with {hedge_ratio:.2f} shares ICICI")
    print()

    return hedge_ratio


# =============================================================================
# Step 4: Spread Calculation
# =============================================================================

def calculate_spread(df: pd.DataFrame, hedge_ratio: float) -> pd.Series:
    """
    Spread = HDFC − (β × ICICI)

    This is the "mispricing" signal. If the pair is cointegrated, the spread
    should be stationary — fluctuating around a stable mean. We verify this
    with an ADF test before trusting the strategy.
    """
    print("\n--- spread + stationarity check ---")

    spread = df["HDFC"] - hedge_ratio * df["ICICI"]

    # ADF test: reject the unit root hypothesis → spread is stationary
    adf_result = adfuller(spread.dropna())
    adf_stat, adf_pvalue = adf_result[0], adf_result[1]

    print(f"  Spread mean: {spread.mean():.4f}")
    print(f"  Spread std dev: {spread.std():.4f}")
    print()
    print(f"  ADF Test for Stationarity:")
    print(f"    Test statistic: {adf_stat:.4f}")
    print(f"    P-value: {adf_pvalue:.4f}")

    if adf_pvalue < 0.05:
        print("    spread is stationary, good")
    else:
        print("    spread not stationary, proceed with caution")
    print()

    return spread


# =============================================================================
# Step 5: Z-Score Calculation
# =============================================================================

def calculate_zscore(spread: pd.Series, window: int = 25) -> pd.Series:
    """
    Rolling Z-Score = (Spread − Rolling Mean) / Rolling Std Dev

    Normalizes the spread so we can use fixed thresholds. +2 means HDFC is
    expensive relative to ICICI; -2 means it's cheap. Window of 25 days (~1
    trading month) balances responsiveness with noise resistance.
    """
    print("\n--- z-score ---")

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
    Entry/exit logic based on Z-Score thresholds.

    Z < -2  → long spread (buy HDFC, sell ICICI) — spread is unusually low
    Z > +2  → short spread (sell HDFC, buy ICICI) — spread is unusually high
    Z crosses 0 → exit — spread reverted, take profit

    Position values: +1 = long, -1 = short, 0 = flat
    """
    print("\n--- generating signals ---")

    positions = pd.Series(index=zscore.index, data=0.0)
    current_position = 0.0

    for i in range(len(zscore)):
        z = zscore.iloc[i]

        if np.isnan(z):
            positions.iloc[i] = 0.0
            continue

        if current_position == 0:
            if z < -entry_threshold:
                current_position = 1.0
            elif z > entry_threshold:
                current_position = -1.0
        elif current_position == 1.0 and z >= 0:
            current_position = 0.0
        elif current_position == -1.0 and z <= 0:
            current_position = 0.0

        positions.iloc[i] = current_position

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
    Calculate P&L and performance metrics.

    Daily P&L = position(t-1) × spread_change(t)
    Positions are shifted by 1 since we enter at close and earn from the next day.
    Sharpe is calculated only on days we're actually in the market.
    """
    print("\n--- backtest ---")

    spread_changes = spread.diff()
    daily_pnl = positions.shift(1) * spread_changes
    daily_pnl = daily_pnl.fillna(0)
    cumulative_pnl = daily_pnl.cumsum()

    trading_days_pnl = daily_pnl[positions.shift(1) != 0]
    if len(trading_days_pnl) > 0 and trading_days_pnl.std() > 0:
        sharpe = (trading_days_pnl.mean() / trading_days_pnl.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    running_max = cumulative_pnl.cummax()
    drawdown = cumulative_pnl - running_max
    max_drawdown = drawdown.min()

    trades = _extract_trades(positions, spread)
    if len(trades) > 0:
        winning_trades = sum(1 for t in trades if t > 0)
        win_rate = winning_trades / len(trades) * 100
    else:
        winning_trades = 0
        win_rate = 0.0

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
    print(f"  Trades (round-trip): {len(trades)}")
    print(f"  Winning trades: {winning_trades} / {len(trades)}")
    print(f"  Win Rate: {win_rate:.1f}%")
    print()

    return results


def _extract_trades(positions: pd.Series, spread: pd.Series) -> list:
    """P&L for each round-trip trade (entry to exit)."""
    trades = []
    entry_spread = None
    entry_direction = 0

    for i in range(1, len(positions)):
        prev_pos = positions.iloc[i - 1]
        curr_pos = positions.iloc[i]

        if prev_pos == 0 and curr_pos != 0:
            entry_spread = spread.iloc[i]
            entry_direction = curr_pos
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
    """4-panel chart: normalized prices, spread, z-score with signals, cumulative P&L."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(
        "Pairs Trading Backtest: HDFC Bank vs ICICI Bank",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Normalized to 100 at start so both stocks are on the same scale
    ax1 = axes[0]
    norm_hdfc = df["HDFC"] / df["HDFC"].iloc[0] * 100
    norm_icici = df["ICICI"] / df["ICICI"].iloc[0] * 100
    ax1.plot(df.index, norm_hdfc, label="HDFC Bank", linewidth=1.2, color="#1f77b4")
    ax1.plot(df.index, norm_icici, label="ICICI Bank", linewidth=1.2, color="#ff7f0e")
    ax1.set_ylabel("Normalized Price (Base=100)")
    ax1.set_title("Normalized Stock Prices")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(spread.index, spread, color="#2ca02c", linewidth=1.0)
    ax2.axhline(spread.mean(), color="black", linestyle="--", alpha=0.5, label="Mean")
    ax2.set_ylabel("Spread (₹)")
    ax2.set_title("Spread: HDFC − (β × ICICI)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    ax3.plot(zscore.index, zscore, color="#9467bd", linewidth=1.0, label="Z-Score")
    ax3.axhline(2.0, color="red", linestyle="--", alpha=0.7, label="Upper threshold (+2)")
    ax3.axhline(-2.0, color="green", linestyle="--", alpha=0.7, label="Lower threshold (−2)")
    ax3.axhline(0, color="black", linestyle="-", alpha=0.3)
    ax3.fill_between(zscore.index, 2.0, zscore.max() + 0.5, alpha=0.05, color="red")
    ax3.fill_between(zscore.index, -2.0, zscore.min() - 0.5, alpha=0.05, color="green")

    long_entries = (positions == 1) & (positions.shift(1) != 1)
    short_entries = (positions == -1) & (positions.shift(1) != -1)
    exits = (positions == 0) & (positions.shift(1) != 0)

    ax3.scatter(zscore.index[long_entries], zscore[long_entries],
                marker="^", color="green", s=80, zorder=5, label="Long entry")
    ax3.scatter(zscore.index[short_entries], zscore[short_entries],
                marker="v", color="red", s=80, zorder=5, label="Short entry")
    ax3.scatter(zscore.index[exits], zscore[exits],
                marker="x", color="black", s=60, zorder=5, label="Exit")

    ax3.set_ylabel("Z-Score")
    ax3.set_title("Z-Score with Trading Signals")
    ax3.legend(loc="upper left", fontsize=8, ncol=3)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[3]
    ax4.plot(cumulative_pnl.index, cumulative_pnl, color="#d62728", linewidth=1.2)
    ax4.fill_between(cumulative_pnl.index, 0, cumulative_pnl,
                     where=cumulative_pnl >= 0, alpha=0.15, color="green")
    ax4.fill_between(cumulative_pnl.index, 0, cumulative_pnl,
                     where=cumulative_pnl < 0, alpha=0.15, color="red")
    ax4.axhline(0, color="black", linestyle="-", alpha=0.3)
    ax4.set_ylabel("Cumulative P&L (₹)")
    ax4.set_title("Cumulative Profit & Loss")
    ax4.set_xlabel("Date")
    ax4.grid(True, alpha=0.3)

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
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Pairs Trading Backtest")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-download fresh price data from Yahoo Finance")
    parser.add_argument("--start", type=str, default=None,
                        help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None,
                        help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    TICKER_1 = "HDFCBANK.NS"
    TICKER_2 = "ICICIBANK.NS"
    ROLLING_WINDOW = 25    # ~1 trading month
    ENTRY_THRESHOLD = 2.0  # enter at ±2 std devs

    df = fetch_data(TICKER_1, TICKER_2, period="3y", refresh=args.refresh,
                    start=args.start, end=args.end)
    p_value = test_cointegration(df)
    hedge_ratio = calculate_hedge_ratio(df)
    spread = calculate_spread(df, hedge_ratio)
    zscore = calculate_zscore(spread, window=ROLLING_WINDOW)
    positions = generate_signals(zscore, entry_threshold=ENTRY_THRESHOLD)
    results = backtest(df, spread, positions)

    print("\n--- plots ---")
    plot_results(df, spread, zscore, positions, results["cumulative_pnl"])
    print_summary(p_value, hedge_ratio, results)


if __name__ == "__main__":
    main()
