from datetime import datetime

# Core
TICKER   = "PYPL"
START    = "2024-01-01"
END      = "2025-08-15"
INTERVAL = "1d"  # '1d', '1h', '30m', '15m', '5m' (intraday history limited on Yahoo)

# Modeling
CV_SPLITS  = 6          # walk-forward splits
FEATURES   = ["ret_1", "rsi14", "ema200_dist", "atr_pct", "uptrend"]
HORIZON    = 1          # label horizon in bars

# Trading
THRESHOLD  = 0.56       # enter long if P(up) >= THRESHOLD AND in uptrend
STOP_MULT  = 1.5        # stop = price - STOP_MULT * ATR
TP_MULT    = 2.0        # take-profit = price + TP_MULT * ATR
KILL_DAILY_R_MULT = -3  # daily risk multiple kill-switch (approx. based on ATR R)

# Frictions / leverage
FEE_BPS    = 3.0        # per trade side
SLIP_BPS   = 3.0        # estimated slippage per trade
LEVERAGE   = 1.0        # research only; >1 increases risk massively

# Seed for reproducibility of CV splits
RANDOM_STATE = 42
