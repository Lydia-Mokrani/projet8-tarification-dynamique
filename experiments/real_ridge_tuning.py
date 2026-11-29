"""Validation-only Ridge tuning (alpha x harmonics) on real UK Online Retail (weeks [35, 43)).

Test weeks [43, 51) are strictly excluded via `slice_pretest_world`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecom_agents.agents.demand import DemandAgent
from ecom_agents.agents.reputation import ReputationAgent
from ecom_agents.real_data import build_online_retail_world
from experiments.real_ablation import compute_metrics, eval_via_demand_agent, slice_pretest_world


def harmonics_k(w, n_harm: int) -> np.ndarray:
    w = np.atleast_1d(w).astype(float)
    if n_harm == 0:
        return np.empty((len(w), 0), dtype=float)
    return np.stack(
        [f(2 * np.pi * k * w / 52) for k in range(1, n_harm + 1) for f in (np.sin, np.cos)],
        axis=1,
    )


def eval_ridge_grid(world_val, rep_hat, t_val: int, t0: int, window: int, alpha: float, n_harm: int) -> tuple[float, float]:
    ag = DemandAgent(world_val.cfg, backend="light")
    ag.mq = ag._safe_log_means(world_val.units_hist[:, :t_val])
    ag.mp = ag._safe_log_means(world_val.price_hist[:, :t_val])
    ag.mc = ag._safe_log_means(world_val.comp_price[:, :t_val])
    F = ag.features(world_val.units_hist, world_val.price_hist, world_val.comp_price, rep_hat)
    n = F.shape[0]

    def build_flat(w_start: int, w_end: int):
        Xs, ys = [], []
        for w in range(w_start, w_end):
            X, _ = ag._xe(F, world_val.price_hist, w)
            dlogp = np.log(world_val.price_hist[:, w]) - np.log(world_val.price_hist[:, w - 1])
            hk = np.repeat(harmonics_k(w, n_harm), n, axis=0)
            E = np.concatenate([dlogp[:, None], hk], axis=1)
            Xs.append(ag._flat(X, E))
            ys.append(F[:, w, 0])
        return np.concatenate(Xs), np.concatenate(ys)

    X_tr, y_tr = build_flat(window, t_val)
    reg = Ridge(alpha=alpha).fit(X_tr, y_tr)

    preds, actuals = [], []
    for w in range(t_val, t0):
        X, _ = ag._xe(F, world_val.price_hist, w)
        dlogp = np.log(world_val.price_hist[:, w]) - np.log(world_val.price_hist[:, w - 1])
        hk = np.repeat(harmonics_k(w, n_harm), n, axis=0)
        E = np.concatenate([dlogp[:, None], hk], axis=1)
        preds.append(np.exp(reg.predict(ag._flat(X, E)) + ag.mq))
        actuals.append(world_val.units_hist[:, w])
    return compute_metrics(preds, actuals)


def main():
    seeds = [1, 2, 3, 4, 5]
    alphas = [1, 10, 100, 1000]
    harmonics_list = [0, 1, 3]
    window = 8

    world_full, _, meta = build_online_retail_world("data/data.csv", test_weeks=8, window=window, seed=42)
    t0 = meta["t0"]          # 43 (test weeks [43, 51) untouched)
    val_weeks = 8
    t_val = t0 - val_weeks   # 35 (validation weeks [35, 43))

    world_val, cfg_val = slice_pretest_world(world_full, t0=t0, val_weeks=val_weeks, window=window)
    rep_hat = ReputationAgent(cfg_val, backend="light").fit(world_val.reviews, t_val).build_series(
        world_val.reviews, cfg_val.n_products, t0
    )

    # Reference: Naive (det.) and 0_lstm_w8 (5 seeds)
    lstm_runs = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, window, s, "torch", False) for s in seeds]
    naive_mape = float(lstm_runs[0]["naive_mape"])
    naive_wape = float(lstm_runs[0]["naive_wape"])
    lstm_mape_mean = float(np.mean([r["model_mape"] for r in lstm_runs]))
    lstm_mape_std = float(np.std([r["model_mape"] for r in lstm_runs]))
    lstm_wape_mean = float(np.mean([r["model_wape"] for r in lstm_runs]))
    lstm_wape_std = float(np.std([r["model_wape"] for r in lstm_runs]))

    grid_rows = []
    for n_harm in harmonics_list:
        for alpha in alphas:
            mape, wape = eval_ridge_grid(world_val, rep_hat, t_val, t0, window, alpha, n_harm)
            grid_rows.append({"alpha": alpha, "harmonics": n_harm, "mape": mape, "wape": wape})

    best_ridge = min(grid_rows, key=lambda r: r["wape"])

    print(f"Validation weeks [{t_val}, {t0}) | {cfg_val.n_products} UK SKUs | window={window}")
    print(f"Reference Naive     : MAPE={naive_mape:.5f}, WAPE={naive_wape:.5f}")
    print(f"Reference 0_lstm_w8 : MAPE={lstm_mape_mean:.5f} +/- {lstm_mape_std:.5f}, WAPE={lstm_wape_mean:.5f} +/- {lstm_wape_std:.5f}\n")
    print(f"{'harmonics':<10} | {'alpha':<7} | {'Val MAPE':<10} | {'Val WAPE':<10} | {'Note'}")
    print("-" * 58)
    for r in grid_rows:
        note = "<-- BEST (by WAPE)" if r is best_ridge else ""
        print(f"{r['harmonics']:<10} | {r['alpha']:<7} | {r['mape']:<10.5f} | {r['wape']:<10.5f} | {note}")

    out_path = Path(__file__).resolve().parent / "real_ridge_tuning_val_results.json"
    out_data = {
        "n_products": int(cfg_val.n_products),
        "validation_weeks": [t_val, t0],
        "window": window,
        "reference": {
            "naive": {"mape": naive_mape, "wape": naive_wape},
            "0_lstm_w8": {
                "seeds": seeds,
                "mape_mean": lstm_mape_mean,
                "mape_std": lstm_mape_std,
                "wape_mean": lstm_wape_mean,
                "wape_std": lstm_wape_std,
            },
        },
        "grid": grid_rows,
        "best_ridge_by_wape": best_ridge,
    }
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nBest Ridge by WAPE: alpha={best_ridge['alpha']}, harmonics={best_ridge['harmonics']} "
          f"(MAPE={best_ridge['mape']:.5f}, WAPE={best_ridge['wape']:.5f})")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
