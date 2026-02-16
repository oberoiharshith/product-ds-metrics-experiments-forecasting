from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd

@dataclass
class GenConfig:
    days: int = 84
    n_users: int = 60000
    n_teams: int = 9000
    seed: int = 7

def generate(cfg: GenConfig) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    end = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end, periods=cfg.days, freq="D")

    # Teams (workspaces)
    plans = ["free","pro","org"]
    team = pd.DataFrame({
        "team_id": np.arange(cfg.n_teams),
        "plan": rng.choice(plans, cfg.n_teams, p=[0.72,0.22,0.06]),
        "created_date": rng.choice(dates, cfg.n_teams, replace=True),
        "industry": rng.choice(["tech","media","education","agency","other"], cfg.n_teams, p=[0.32,0.20,0.18,0.18,0.12]),
    })

    # Users
    user = pd.DataFrame({
        "user_id": np.arange(cfg.n_users),
        "signup_date": rng.choice(dates, cfg.n_users, replace=True),
        "region": rng.choice(["NA","EU","APAC","LATAM"], cfg.n_users, p=[0.55,0.22,0.18,0.05]),
        "persona": rng.choice(["designer","pm","engineer","student","other"], cfg.n_users, p=[0.44,0.18,0.16,0.14,0.08]),
    })
    # Assign users to teams (power law)
    team_weights = rng.pareto(a=1.8, size=cfg.n_teams) + 0.05
    team_weights = team_weights / team_weights.sum()
    user["team_id"] = rng.choice(team["team_id"].values, cfg.n_users, p=team_weights)

    # Experiment group at user-level (onboarding prompt)
    user["exp_group"] = rng.choice(["control","treatment"], cfg.n_users, p=[0.5,0.5])

    # Event generation (activity depends on persona, plan, age)
    persona_mult = {"designer": 1.25, "pm": 1.00, "engineer": 0.95, "student": 1.10, "other": 0.85}
    plan_mult = {"free": 0.95, "pro": 1.05, "org": 1.12}

    events=[]
    for d in dates:
        # daily active probability increases with plan and team size; plus weekly seasonality
        dow = d.dayofweek
        weekday = 1.0 if dow < 5 else 0.78

        # sample active users
        # base daily activity: ~14% of users
        base_p = 0.14 * weekday
        # increase if older user (retained cohorts)
        age_days = (d - user["signup_date"]).dt.days.clip(lower=0)
        p = base_p * (1.0 + 0.25 * np.tanh(age_days / 20.0))
        # persona adjustment
        p = p * user["persona"].map(persona_mult).astype(float).values

        active_mask = rng.random(cfg.n_users) < np.clip(p, 0.01, 0.55)
        active_users = user.loc[active_mask, ["user_id","team_id","persona","exp_group","signup_date"]]

        # events per active user (poisson)
        for _, u in active_users.iterrows():
            uid=int(u["user_id"]); tid=int(u["team_id"])
            plan = team.loc[tid, "plan"] if tid in team.index else "free"
            mult = persona_mult[str(u["persona"])] * plan_mult[str(plan)]
            n = int(rng.poisson(lam=2.1 * mult))
            if n <= 0:
                continue

            # event mix
            # treatment slightly increases "file_create" and "share" for new users
            is_new = (d - pd.Timestamp(u["signup_date"])).days <= 7
            grp = str(u["exp_group"])
            create_boost = 1.18 if (grp=="treatment" and is_new) else 1.0
            share_boost = 1.10 if (grp=="treatment" and is_new) else 1.0

            for _i in range(n):
                r = rng.random()
                if r < 0.20*create_boost:
                    et="file_create"
                elif r < 0.55:
                    et="edit"
                elif r < 0.70*share_boost:
                    et="share"
                elif r < 0.83:
                    et="comment"
                else:
                    et="view"

                events.append({
                    "event_time": pd.Timestamp(d) + pd.Timedelta(minutes=int(rng.integers(0, 24*60))),
                    "user_id": uid,
                    "team_id": tid,
                    "event_type": et,
                    "exp_group": grp,
                })

    events = pd.DataFrame(events)

    # Billing: seats and revenue by team-day
    # seat count ~ team size, upgrades probability depends on activity + industry + plan
    # approximate team size from number of assigned users
    team_size = user.groupby("team_id")["user_id"].nunique().rename("team_size").reset_index()
    team2 = team.merge(team_size, on="team_id", how="left").fillna({"team_size": 1})
    team2["team_size"] = team2["team_size"].astype(int)

    # daily active by team for upgrade signals
    if not events.empty:
        events["event_date"] = pd.to_datetime(events["event_time"]).dt.date
        daily_team_act = events.groupby(["event_date","team_id"])["user_id"].nunique().rename("active_users").reset_index()
    else:
        daily_team_act = pd.DataFrame(columns=["event_date","team_id","active_users"])

    price = {"pro": 15.0, "org": 45.0}  # per seat per day approximation (monthly/30)
    billing=[]
    for d in dates:
        act = daily_team_act[daily_team_act["event_date"]==d.date()].set_index("team_id")["active_users"].to_dict()
        for _, t in team2.iterrows():
            tid=int(t["team_id"])
            plan=str(t["plan"])
            active=int(act.get(tid, 0))
            size=int(t["team_size"])

            # upgrade probability for free teams based on activity
            if plan=="free":
                p_up = min(0.12, 0.01 + 0.0015*active + (0.01 if t["industry"] in ["agency","tech"] else 0.0))
                if rng.random() < p_up:
                    plan = "pro" if rng.random() < 0.88 else "org"

            seats = max(1, int(np.clip(rng.normal(loc=max(1, size*0.35), scale=max(1, size*0.08)), 1, size)))
            rev = 0.0
            if plan in ["pro","org"]:
                rev = seats * price[plan]
            billing.append({
                "date": d.date(),
                "team_id": tid,
                "plan_effective": plan,
                "seats": seats,
                "seat_revenue": float(rev),
            })

    billing = pd.DataFrame(billing)
    return {"users": user, "teams": team2, "events": events, "billing_daily": billing}
