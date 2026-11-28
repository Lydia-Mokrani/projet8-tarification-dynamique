"""Final test evaluation on real UK Online Retail (weeks [43, 51), 251 SKUs).

Notes:
- Models are fitted strictly on [:43] (`t0 = 43`) and evaluated once on [43, 51).
- Test weeks [43, 51) were previously observed once in earlier `run_real.py` runs.
- Test weeks [43, 51) correspond to Oct-Dec pre-Christmas demand (~20% higher average unit
  volume than validation weeks [35, 43)).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecom_agents.agents.demand import DemandAgent
from ecom_agents.agents.reputation import ReputationAgent
from ecom_agents.real_data import build_online_retail_world
from experiments.real_ablation import compute_metrics
from experiments.real_ridge_tuning import eval_ridge_grid


def eval_demand_agent_test(world, rep_hat, t0: int, n_weeks: int, window: int, seed: int, backend: str) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = copy.deepcopy(world.cfg)
    cfg.seed = seed
    cfg.window = window

    ag = DemandAgent(cfg, backend=backend).fit(world, rep_hat)
    F = ag.features(world.units_hist, world.price_hist, world.comp_price, rep_hat)

    m_preds, r_preds, n_preds, actuals = [], [], [], []
    for w in range(t0, n_weeks):
        X, E = ag._xe(F, world.price_hist, w)
        m_preds.append(np.exp(ag.predict_centered(X, E) + ag.mq))
        r_preds.append(np.exp(ag.linear.predict(ag._flat(X, E)) + ag.mq))
        n_preds.append(world.units_hist[:, w - 1])
        actuals.append(world.units_hist[:, w])

    m_mape, m_wape = compute_metrics(m_preds, actuals)
    r_mape, r_wape = compute_metrics(r_preds, actuals)
    n_mape, n_wape = compute_metrics(n_preds, actuals)
    return {
        "model_mape": m_mape, "model_wape": m_wape,
        "ridge_mape": r_mape, "ridge_wape": r_wape,
        "naive_mape": n_mape, "naive_wape": n_wape,
    }


def main():
    seeds = [1, 2, 3, 4, 5]
    window = 8
    world, cfg, meta = build_online_retail_world("data/data.csv", test_weeks=8, window=window, seed=42)
    t0 = meta["t0"]          # 43
    n_weeks = cfg.n_weeks    # 51
    t_val = t0 - 8           # 35

    rep_hat = ReputationAgent(cfg, backend="light").fit(world.reviews, t0).build_series(
        world.reviews, cfg.n_products, n_weeks
    )

    mean_tr = float(world.units_hist[:, :t_val].mean())
    mean_va = float(world.units_hist[:, t_val:t0].mean())
    mean_te = float(world.units_hist[:, t0:n_weeks].mean())
    shift_pct = 100.0 * (mean_te / mean_va - 1.0)

    lstm_runs = [eval_demand_agent_test(world, rep_hat, t0, n_weeks, window, s, "torch") for s in seeds]
    mlp_runs = [eval_demand_agent_test(world, rep_hat, t0, n_weeks, window, s, "light") for s in seeds]

    naive_mape, naive_wape = float(lstm_runs[0]["naive_mape"]), float(lstm_runs[0]["naive_wape"])
    ridge_orig_mape, ridge_orig_wape = float(lstm_runs[0]["ridge_mape"]), float(lstm_runs[0]["ridge_wape"])
    ridge_tuned_mape, ridge_tuned_wape = eval_ridge_grid(world, rep_hat, t0, n_weeks, window, alpha=1, n_harm=1)

    mlp_m = [r["model_mape"] for r in mlp_runs]
    mlp_w = [r["model_wape"] for r in mlp_runs]
    lstm_m = [r["model_mape"] for r in lstm_runs]
    lstm_w = [r["model_wape"] for r in lstm_runs]

    print(f"Final TEST evaluation: {cfg.n_products} UK SKUs | fit on [:43], test weeks [{t0}, {n_weeks}) | seeds={seeds}")
    print(f"Mean units/SKU-week: train [0,35)={mean_tr:.2f}, val [35,43)={mean_va:.2f}, test [43,51)={mean_te:.2f} (+{shift_pct:.1f}% vs val)")
    print("Note: Test weeks [43, 51) were already seen once in the earlier run_real.py run (~20% pre-Christmas volume shift vs validation).\n")
    print(f"{'Model':<38} | {'Test MAPE':<21} | {'Test WAPE'}")
    print("-" * 85)
    print(f"{'naive (det.)':<38} | {naive_mape:<21.5f} | {naive_wape:.5f}")
    print(f"{'Ridge original (w=8, harm=3, alpha=1)':<38} | {ridge_orig_mape:<21.5f} | {ridge_orig_wape:.5f}")
    print(f"{'Ridge tuned (w=8, harm=1, alpha=1)':<38} | {ridge_tuned_mape:<21.5f} | {ridge_tuned_wape:.5f}")
    print(f"{'MLP (w=8, 5 seeds)':<38} | {np.mean(mlp_m):.5f} +/- {np.std(mlp_m):.5f}   | {np.mean(mlp_w):.5f} +/- {np.std(mlp_w):.5f}")
    print(f"{'0_lstm_w8 (w=8, 5 seeds)':<38} | {np.mean(lstm_m):.5f} +/- {np.std(lstm_m):.5f}   | {np.mean(lstm_w):.5f} +/- {np.std(lstm_w):.5f}")

    out_path = Path(__file__).resolve().parent / "real_test_results.json"
    out_data = {
        "n_products": int(cfg.n_products),
        "train_weeks": [0, t0],
        "test_weeks": [t0, n_weeks],
        "window": window,
        "seeds": seeds,
        "mean_units_per_sku_week": {
            "train_0_35": mean_tr,
            "val_35_43": mean_va,
            "test_43_51": mean_te,
            "test_vs_val_pct": shift_pct,
        },
        "caveats": [
            "Test weeks [43, 51) were already observed once in earlier run_real.py runs.",
            "Test weeks [43, 51) reflect pre-Christmas demand (~20% more units than validation weeks [35, 43)).",
        ],
        "results": {
            "naive": {"mape": naive_mape, "wape": naive_wape},
            "ridge_original_w8_h3_a1": {"mape": ridge_orig_mape, "wape": ridge_orig_wape},
            "ridge_tuned_w8_h1_a1": {"mape": ridge_tuned_mape, "wape": ridge_tuned_wape},
            "mlp_w8": {
                "mape_mean": float(np.mean(mlp_m)), "mape_std": float(np.std(mlp_m)), "mape_per_seed": mlp_m,
                "wape_mean": float(np.mean(mlp_w)), "wape_std": float(np.std(mlp_w)), "wape_per_seed": mlp_w,
            },
            "0_lstm_w8": {
                "mape_mean": float(np.mean(lstm_m)), "mape_std": float(np.std(lstm_m)), "mape_per_seed": lstm_m,
                "wape_mean": float(np.mean(lstm_w)), "wape_std": float(np.std(lstm_w)), "wape_per_seed": lstm_w,
            },
        },
    }
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
