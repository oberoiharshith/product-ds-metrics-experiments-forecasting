from __future__ import annotations
import argparse, os
from src.synth import GenConfig, generate

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=84)
    ap.add_argument("--seed", type=int, default=7)
    args=ap.parse_args()

    tables = generate(GenConfig(days=args.days, seed=args.seed))
    os.makedirs("data", exist_ok=True)
    for name, df in tables.items():
        df.to_csv(f"data/{name}.csv", index=False)
    print("Wrote data/*.csv")

if __name__ == "__main__":
    main()
