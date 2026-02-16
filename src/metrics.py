from __future__ import annotations

import numpy as np
import pandas as pd


def daily_product_kpis(events: pd.DataFrame, billing: pd.DataFrame) -> pd.DataFrame:
    e = events.copy()
    e["date"] = pd.to_datetime(e["event_time"]).dt.date

    daily = (
        e.groupby("date")
        .agg(
            dau=("user_id", "nunique"),
            file_creates=("event_type", lambda x: int((x == "file_create").sum())),
            shares=("event_type", lambda x: int((x == "share").sum())),
            comments=("event_type", lambda x: int((x == "comment").sum())),
        )
        .reset_index()
    )

    daily["collab_rate"] = np.where(
        daily["dau"] > 0, (daily["shares"] + daily["comments"]) / daily["dau"], 0.0
    )

    b = billing.copy()
    b["date"] = pd.to_datetime(b["date"]).dt.date

    rev = (
        b.groupby("date")
        .agg(seat_revenue=("seat_revenue", "sum"))
        .reset_index()
    )

    out = (
        daily.merge(rev, on="date", how="left")
        .fillna({"seat_revenue": 0.0})
        .sort_values("date")
    )

    # WAU approximation (for POC): rolling sum of DAU
    out["wau_approx"] = out["dau"].rolling(7, min_periods=1).sum()

    return out


def team_kpis(events: pd.DataFrame, billing: pd.DataFrame) -> pd.DataFrame:
    e = events.copy()
    e["date"] = pd.to_datetime(e["event_time"]).dt.date

    daily_team = (
        e.groupby(["date", "team_id"])
        .agg(
            active_users=("user_id", "nunique"),
            collab_events=("event_type", lambda x: int(((x == "share") | (x == "comment")).sum())),
            creates=("event_type", lambda x: int((x == "file_create").sum())),
        )
        .reset_index()
    )

    b = billing.copy()
    b["date"] = pd.to_datetime(b["date"]).dt.date

    out = (
        daily_team.merge(b, on=["date", "team_id"], how="left")
        .fillna({"seat_revenue": 0.0, "seats": 0})
    )

    out["collab_per_active"] = np.where(
        out["active_users"] > 0, out["collab_events"] / out["active_users"], 0.0
    )

    return out
