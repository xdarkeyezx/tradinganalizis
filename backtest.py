from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class Frictions:
    fee_bps: float = 3.0
    slip_bps: float = 3.0
    leverage: float = 1.0

@dataclass
class Rules:
    threshold: float = 0.56  # enter long if p_up >= threshold and uptrend == 1
    stop_mult: float = 1.5   # ATR multiples
    tp_mult: float = 2.0
    kill_daily_R_mult: float = -3.0

def simulate_long_only(df: pd.DataFrame, p_up: pd.Series, fric: Frictions, rules: Rules, return_trades=False) -> pd.DataFrame:
    fee = fric.fee_bps / 1e4
    slip = fric.slip_bps / 1e4

    eq = [1.0]
    in_pos = False
    entry_price = 0.0
    entry_time = None
    day = None
    daily_R = 0.0
    
    trades = [] # List to store trade records

    # Precompute stop/tp distances as fraction of price using ATR
    atr_frac = (df["atr"] / df["close"]).fillna(0.0)

    for i in range(1, len(df)):
        idx = df.index[i]
        price = df["close"].iloc[i]
        prev_idx = df.index[i-1]
        prev_price = df["close"].iloc[i-1]
        uptrend = df["uptrend"].iloc[i-1] > 0
        p = p_up.iloc[i-1]

        # Reset daily R (approximate) at session boundary (date change)
        cur_day = idx.date()
        if day is None or cur_day != day:
            day = cur_day
            daily_R = 0.0

        # Manage open position
        if in_pos:
            # Update R using log returns normalized by ATR risk unit
            atr_risk_unit = rules.stop_mult * atr_frac.iloc[i-1]
            atr_risk_unit = max(atr_risk_unit, 1e-6)
            r_increment = np.log(price / prev_price) / atr_risk_unit
            daily_R += r_increment

            # Check stops / take profit
            stop = entry_price * (1 - rules.stop_mult * atr_frac.iloc[i-1])
            tp   = entry_price * (1 + rules.tp_mult  * atr_frac.iloc[i-1])
            hit_stop = price <= stop
            hit_tp   = price >= tp

            if hit_stop or hit_tp:
                # exit with slippage + fee
                exit_price = price * (1 - slip)
                ret = (exit_price / entry_price) * (1 - fee)
                # apply leverage linearly to returns (simplified; ignores margin call mechanics)
                ret = 1 + fric.leverage * (ret - 1)
                eq.append(eq[-1] * ret)
                
                # Record the trade
                pnl = (exit_price - entry_price) * (1 - fee) # simplified pnl
                trades.append({
                    "entry_time": entry_time,
                    "entry_price": entry_price,
                    "exit_time": idx,
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "return": ret - 1,
                    "type": "stop" if hit_stop else "take_profit"
                })

                in_pos = False
                entry_price = 0.0
                entry_time = None
                continue
            else:
                # mark to market
                mtm = price / entry_price
                mtm = 1 + fric.leverage * (mtm - 1)
                eq.append(eq[-1] * mtm)
                continue

        # No position: evaluate entry
        if (not in_pos) and uptrend and (p >= rules.threshold) and (daily_R > rules.kill_daily_R_mult):
            # pay entry fee and slippage
            entry_price = price * (1 + slip)
            cost = (1 - fee)
            eq.append(eq[-1] * cost)
            in_pos = True
            entry_time = idx # Record entry time
        else:
            eq.append(eq[-1])

    out = df.copy()
    out["p_up"] = p_up
    out["equity"] = eq
    
    # Return both the main dataframe and the trades dataframe if requested
    if return_trades:
        trades_df = pd.DataFrame(trades)
        return out, trades_df
    else:
        return out

def performance(df: pd.DataFrame, periods_per_year: int) -> dict:
    eq = df["equity"].values
    total_return = eq[-1] - eq[0]
    n = len(eq)
    cagr = (eq[-1] / eq[0]) ** (periods_per_year / max(n, 1)) - 1 if n > 1 else 0.0
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    ret = np.diff(np.log(eq + 1e-9), prepend=np.log(eq[0] + 1e-9))
    vol = ret.std() * np.sqrt(periods_per_year)
    sharpe = (ret.mean() * periods_per_year) / (vol + 1e-12)
    return {
        "final_multiple": float(eq[-1]),
        "cagr": float(cagr),
        "max_drawdown": float(dd),
        "sharpe_like": float(sharpe),
        "n_periods": int(n)
    }