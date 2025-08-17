import pandas as pd

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # EMA
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["close"].ewm(span=200, adjust=False).mean()

    # Distance from EMAs
    out["ema20_dist"] = out["close"] / out["ema20"] - 1
    out["ema50_dist"] = out["close"] / out["ema50"] - 1
    out["ema200_dist"] = out["close"] / out["ema200"] - 1

    # RSI14
    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    out["rsi14"] = 100 - (100 / (1 + rs))

    # ATR (absolute)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - out["close"].shift()).abs(),
        (out["low"] - out["close"].shift()).abs()
    ], axis=1).max(axis=1)
    out["atr"] = tr

    # ATR percent (optional)
    out["atr_pct"] = tr / out["close"]

    # Return 1-period
    out["ret_1"] = out["close"].pct_change()

    # Uptrend target (binary)
    out["uptrend"] = (out["ret_1"].shift(-1) > 0).astype(int)

    return out.dropna()
