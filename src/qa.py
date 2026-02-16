from __future__ import annotations
from typing import Dict
import pandas as pd

def qa_report(users: pd.DataFrame, teams: pd.DataFrame, events: pd.DataFrame, billing: pd.DataFrame) -> Dict:
    report = {}
    report["row_counts"] = {
        "users": int(users.shape[0]),
        "teams": int(teams.shape[0]),
        "events": int(events.shape[0]),
        "billing_daily": int(billing.shape[0]),
    }
    report["nulls"] = {
        "events_null_event_type": int(events["event_type"].isna().sum()) if "event_type" in events.columns else None,
        "billing_null_plan": int(billing["plan_effective"].isna().sum()) if "plan_effective" in billing.columns else None,
    }
    # referential integrity: events.team_id exists in teams
    if not events.empty:
        report["events_team_fk_ok_pct"] = float(events["team_id"].isin(set(teams["team_id"])).mean())
    else:
        report["events_team_fk_ok_pct"] = 1.0
    return report
