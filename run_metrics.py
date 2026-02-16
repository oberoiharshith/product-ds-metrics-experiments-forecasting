from __future__ import annotations
import os, json
import pandas as pd
import matplotlib.pyplot as plt

from src.metrics import daily_product_kpis, team_kpis
from src.qa import qa_report

def main():
    users = pd.read_csv("data/users.csv", parse_dates=["signup_date"])
    teams = pd.read_csv("data/teams.csv", parse_dates=["created_date"])
    events = pd.read_csv("data/events.csv", parse_dates=["event_time"])
    billing = pd.read_csv("data/billing_daily.csv")

    os.makedirs("outputs/metrics", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/qa", exist_ok=True)

    daily = daily_product_kpis(events, billing)
    daily.to_csv("outputs/metrics/daily_product_kpis.csv", index=False)

    tk = team_kpis(events, billing)
    tk.to_csv("outputs/metrics/team_kpis.csv", index=False)

    qa = qa_report(users, teams, events, billing)
    with open("outputs/qa/qa_report.json","w",encoding="utf-8") as f:
        json.dump(qa, f, indent=2, default=str)

    # plots
    plt.figure()
    plt.plot(pd.to_datetime(daily["date"]), daily["dau"])
    plt.title("DAU (synthetic)")
    plt.xlabel("Date"); plt.ylabel("DAU")
    plt.tight_layout()
    plt.savefig("outputs/plots/dau.png"); plt.close()

    plt.figure()
    plt.plot(pd.to_datetime(daily["date"]), daily["seat_revenue"])
    plt.title("Seat revenue (synthetic)")
    plt.xlabel("Date"); plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig("outputs/plots/seat_revenue.png"); plt.close()

    print("Wrote outputs/metrics/*, outputs/qa/*, outputs/plots/*")

if __name__ == "__main__":
    main()
