from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit

def walk_forward_proba(df: pd.DataFrame, feature_cols: List[str], y_col: str, n_splits: int = 5,
                       random_state: int = 42) -> Tuple[pd.Series, list]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    proba = pd.Series(index=df.index, dtype=float)
    models = []
    for tr, te in tscv.split(df):
        Xtr, ytr = df.iloc[tr][feature_cols], df.iloc[tr][y_col]
        Xte = df.iloc[te][feature_cols]
        base = LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=random_state)
        clf = CalibratedClassifierCV(base, cv=3, method="isotonic")
        clf.fit(Xtr, ytr)
        proba.iloc[te] = clf.predict_proba(Xte)[:,1]
        models.append(clf)
    # Final refit on all data for possible future use
    final = CalibratedClassifierCV(LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced",
                                                      random_state=random_state), cv=3, method="isotonic")
    final.fit(df[feature_cols], df[y_col])
    models.append(final)
    return proba, models
