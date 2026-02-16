from __future__ import annotations
import argparse, os, json
import pandas as pd

from src.experiments import activation_7d_user_level, ab_test

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metric", type=str, default="activation_7d", choices=["activation_7d"])
    ap.add_argument("--seed", type=int, default=7)
    args=ap.parse_args()

    users = pd.read_csv("data/users.csv", parse_dates=["signup_date"])
    events = pd.read_csv("data/events.csv", parse_dates=["event_time"])

    os.makedirs("outputs/experiments", exist_ok=True)

    df = activation_7d_user_level(users, events)
    res = ab_test(df, "activated_7d")

    out = res.__dict__
    with open("outputs/experiments/ab_results.json","w",encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    md = "# Experiment report (Synthetic)\n\n"
    md += "Feature: improved onboarding prompt (treatment)\n\n"
    md += f"- Metric: activation_7d\n"
    md += f"- Control mean: {res.control_mean:.4f}\n"
    md += f"- Treatment mean: {res.treatment_mean:.4f}\n"
    md += f"- Uplift: {res.uplift*100:.2f}%\n"
    md += f"- p-value: {res.p_value:.4g}\n"
    md += f"- 95% CI (diff): [{res.ci_low:.4f}, {res.ci_high:.4f}]\n"
    md += f"- N (control/treatment): {res.n_control:,} / {res.n_treatment:,}\n\n"
    md += "## Notes\n- In production: SRM checks, instrumentation validation, and guardrails (collaboration rate, revenue).\n"
    with open("outputs/experiments/ab_report.md","w",encoding="utf-8") as f:
        f.write(md)

    print("Wrote outputs/experiments/*")

if __name__ == "__main__":
    main()
