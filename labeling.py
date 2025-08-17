import pandas as pd

def label_next_up(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    out = df.copy()
    out["y"] = (out["close"].shift(-horizon) > out["close"]).astype(int)
    out = out.dropna()
    return out
