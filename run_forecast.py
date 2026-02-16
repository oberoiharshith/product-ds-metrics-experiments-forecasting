from __future__ import annotations
import argparse, os
import pandas as pd
import matplotlib.pyplot as plt
from src.forecast import moving_average_forecast

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=28)
    args=ap.parse_args()

    daily = pd.read_csv("outputs/metrics/daily_product_kpis.csv")
    y = daily["seat_revenue"]

    fc = moving_average_forecast(y, horizon=args.horizon, window=14)
    os.makedirs("outputs/forecast", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)
    fc.to_csv("outputs/forecast/forecast.csv", index=False)

    plt.figure()
    plt.plot(range(len(y)), y, label="history")
    plt.plot(range(len(y), len(y)+len(fc)), fc["yhat"], label="forecast")
    plt.fill_between(range(len(y), len(y)+len(fc)), fc["p10"], fc["p90"], alpha=0.2)
    plt.title("Seat revenue forecast (moving average baseline)")
    plt.xlabel("Day index"); plt.ylabel("Revenue")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/revenue_forecast.png"); plt.close()

    print("Wrote outputs/forecast/forecast.csv and outputs/plots/revenue_forecast.png")

if __name__ == "__main__":
    main()
