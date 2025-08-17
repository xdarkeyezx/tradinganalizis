# AAPL Probabilistic Strategy (Backtest)

This repo contains a **walk-forward, probability-driven** trading strategy for **Apple (AAPL)** built in pure Python.
It avoids non-deterministic LLM calls, models fees/slippage, and uses out-of-sample evaluation.

> ⚠️ No strategy can guarantee profits or a “200% return.” Use at your own risk.

## Features
- Data via `yfinance` (daily or intraday if supported)
- Feature set: returns, RSI(14), EMA(200), ATR(14), regime (uptrend)
- Label: next-bar up/down
- Model: Logistic Regression + probability calibration
- Walk-forward TimeSeriesSplit
- Trading logic with uptrend filter, probability threshold, ATR-based stop & take-profit
- Fees & slippage modeled, configurable leverage

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run backtest (defaults are in config.py)
python -m src.run_backtest
```

## Configuration
Edit values in `src/config.py`:

- `TICKER`, `START`, `END`, `INTERVAL`
- `FEE_BPS`, `SLIP_BPS`
- `LEVERAGE`
- `THRESHOLD` (probability to enter long)
- ATR-based `STOP_MULT`, `TP_MULT`
- `CV_SPLITS`

## Files
- `src/data.py` – download OHLCV from yfinance
- `src/features.py` – compute technical features + ATR/RSI/EMA
- `src/labeling.py` – create supervised target
- `src/model.py` – walk-forward training & calibration
- `src/backtest.py` – vectorized(ish) trading simulation with fees/slippage and ATR stops
- `src/run_backtest.py` – main entrypoint
- `src/config.py` – configuration

## Notes
- Intraday data from Yahoo may be limited historically.
- This project is for **research/backtesting only**. Not investment advice.
