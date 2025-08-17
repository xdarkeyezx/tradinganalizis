import os
import pandas as pd
import matplotlib.pyplot as plt

from .config import (TICKER, START, END, INTERVAL, CV_SPLITS, FEATURES, HORIZON,
                     THRESHOLD, STOP_MULT, TP_MULT, KILL_DAILY_R_MULT,
                     FEE_BPS, SLIP_BPS, LEVERAGE)
from .data import load_ohlcv
from .features import make_features
from .labeling import label_next_up
from .model import walk_forward_proba
from .backtest import Frictions, Rules, simulate_long_only, performance

def periods_per_year(interval: str) -> int:
    if interval.endswith("d"):
        return 252
    if interval.endswith("h"):
        return 6 * 252  # ~6 hourly bars in RTH; crude
    if interval.endswith("m"):
        return 78 * 252  # ~78 five-minute bars in RTH for 5m; adjust as needed
    return 252

def main():
    print(f"Loading data: {TICKER} {START}→{END} interval={INTERVAL}")
    raw = load_ohlcv(TICKER, START, END, INTERVAL)
    df = make_features(raw)
    df = label_next_up(df, HORIZON)

    print("Training walk-forward model...")
    p_up, models = walk_forward_proba(df, FEATURES, "y", n_splits=CV_SPLITS)

    print("Simulating strategy...")
    fric = Frictions(fee_bps=FEE_BPS, slip_bps=SLIP_BPS, leverage=LEVERAGE)
    rules = Rules(threshold=THRESHOLD, stop_mult=STOP_MULT, tp_mult=TP_MULT, kill_daily_R_mult=KILL_DAILY_R_MULT)
    
    # Modify simulate_long_only to also return the trades dataframe
    bt, trades = simulate_long_only(df, p_up, fric, rules, return_trades=True)

    perf = performance(bt, periods_per_year(INTERVAL))
    print("Performance:", perf)
    
    # Print trade details
    print("\nTrades:")
    for i, trade in trades.iterrows():
        print(f"  Entry: {trade['entry_time']} @ {trade['entry_price']:.2f}")
        print(f"  Exit:  {trade['exit_time']} @ {trade['exit_price']:.2f}")
        print(f"  Profit/Loss: {trade['pnl']:.2f}\n")

    # Plotting
    ax = bt[["close"]].rename(columns={"close":"AAPL Close"}).plot(figsize=(12,6))
    bt[["equity"]].plot(ax=ax, secondary_y=True)
    
    # Plot entry and exit points on the main chart
    entry_prices = trades.set_index("entry_time")["entry_price"]
    exit_prices = trades.set_index("exit_time")["exit_price"]
    
    ax.scatter(entry_prices.index, entry_prices.values, marker='^', color='g', s=100, label='Entry')
    ax.scatter(exit_prices.index, exit_prices.values, marker='v', color='r', s=100, label='Exit')
    
    ax.set_title(f"AAPL Strategy vs Price — final {perf['final_multiple']:.2f}x, CAGR {perf['cagr']:.2%}")
    plt.legend()
    plt.tight_layout()

    # Save chart to Linux Pictures folder
    pictures_dir = os.path.expanduser("~/Pictures")
    os.makedirs(pictures_dir, exist_ok=True)
    save_path = os.path.join(pictures_dir, "aapl_equity.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved chart to {save_path}")

if __name__ == "__main__":
    main()