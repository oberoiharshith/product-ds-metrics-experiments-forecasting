from __future__ import annotations
import numpy as np
import pandas as pd

def moving_average_forecast(series: pd.Series, horizon: int = 28, window: int = 14) -> pd.DataFrame:
    y = series.astype(float).reset_index(drop=True)
    mu = y.rolling(window, min_periods=3).mean().iloc[-1]
    resid = y - y.rolling(window, min_periods=3).mean()
    sigma = float(resid.dropna().std()) if resid.dropna().shape[0] else float(y.std())

    preds=[]
    for i in range(1, horizon+1):
        preds.append(float(mu))
    out = pd.DataFrame({"t": range(1, horizon+1), "yhat": preds})
    out["p10"] = out["yhat"] - 1.28*sigma
    out["p90"] = out["yhat"] + 1.28*sigma
    return out
