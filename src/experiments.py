from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy import stats

@dataclass
class ABResult:
    metric: str
    control_mean: float
    treatment_mean: float
    uplift: float
    p_value: float
    ci_low: float
    ci_high: float
    n_control: int
    n_treatment: int

def welch_ttest(control: np.ndarray, treat: np.ndarray, alpha: float = 0.05):
    cm=float(np.mean(control)); tm=float(np.mean(treat))
    uplift=(tm-cm)/(cm if cm!=0 else 1.0)
    tstat, p = stats.ttest_ind(treat, control, equal_var=False, nan_policy="omit")
    diff=tm-cm
    se=np.sqrt(np.nanvar(treat, ddof=1)/len(treat) + np.nanvar(control, ddof=1)/len(control))
    z=stats.norm.ppf(1-alpha/2)
    lo, hi = diff - z*se, diff + z*se
    return cm, tm, uplift, float(p), float(lo), float(hi)

def activation_7d_user_level(users: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    e = events.copy()
    e["date"] = pd.to_datetime(e["event_time"]).dt.normalize()
    u = users.copy()
    u["signup_date_norm"] = pd.to_datetime(u["signup_date"]).dt.normalize()

    # activation: created file OR commented OR shared within 7 days of signup
    act_events = e[e["event_type"].isin(["file_create","comment","share"])][["user_id","date"]].copy()
    first_act = act_events.groupby("user_id")["date"].min().rename("first_act_date")
    df = u[["user_id","exp_group","signup_date_norm"]].merge(first_act, on="user_id", how="left")
    df["activated_7d"] = ((df["first_act_date"].notna()) & (df["first_act_date"] <= df["signup_date_norm"] + pd.Timedelta(days=7))).astype(int)
    return df[["user_id","exp_group","activated_7d"]]

def ab_test(df: pd.DataFrame, metric_col: str, group_col: str = "exp_group") -> ABResult:
    c = df[df[group_col]=="control"][metric_col].to_numpy(dtype=float)
    t = df[df[group_col]=="treatment"][metric_col].to_numpy(dtype=float)
    cm, tm, uplift, p, lo, hi = welch_ttest(c, t)
    return ABResult(metric=metric_col, control_mean=cm, treatment_mean=tm, uplift=uplift,
                    p_value=p, ci_low=lo, ci_high=hi, n_control=len(c), n_treatment=len(t))
