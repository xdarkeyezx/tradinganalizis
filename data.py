import yfinance as yf
import pandas as pd

def load_ohlcv(ticker: str = "TSLA", start: str = None, end: str = None, interval: str = "1m") -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

    # Flatten MultiIndex columns if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = [col.lower() for col in df.columns]

    # Keep only OHLCV
    df = df[["open", "high", "low", "close", "volume"]]

    # Remove timezone info
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)

    return df
