"""Exécution du pipeline de prévision sur données réelles Kaggle Online Retail (`data/data.csv`).

N'évalue que les métriques valides pour `simulatable=False` (MAPE prévision sur semaines >= t0).
N'affiche jamais les métriques d'avis placeholder comme des résultats réels.
"""
from __future__ import annotations

import argparse
import json

from ecom_agents.orchestrator import Orchestrator
from ecom_agents.real_data import build_online_retail_world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/data.csv")
    ap.add_argument("--reviews", default=None)
    ap.add_argument("--backend", default="light", choices=["light", "torch", "auto"])
    ap.add_argument("--test-weeks", type=int, default=8)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    world, cfg, meta = build_online_retail_world(
        csv_path=args.csv,
        test_weeks=args.test_weeks,
        window=args.window,
        seed=args.seed,
        reviews_path=args.reviews,
    )
    orch = Orchestrator(cfg, world, args.backend).fit()
    forecast = orch.demand.forecast_eval(world, orch.rep_hat)

    summary = {
        "n_products": cfg.n_products,
        "n_weeks": cfg.n_weeks,
        "t0": orch.t0,
        "test_weeks": cfg.test_weeks,
        "window": cfg.window,
        "demand_backend": orch.demand.model_name,
        "zero_sales_weeks_dropped": meta["zero_sales_weeks_dropped"],
        "reviews_is_placeholder": meta["reviews_is_placeholder"],
        "reviews_dropped_rows": meta["reviews_dropped_rows"],
        "forecast_mape_test": forecast,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
