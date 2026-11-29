"""Breakdown of final real-data test predictions on weeks [43, 51).

Reports for `naive`, `Ridge tuned (w=8, harm=1, alpha=1)`, and `0_lstm_w8`:
1. MAE in units per SKU-week.
2. WAPE by volume tertile (defined strictly on training weeks [:43]).
3. Error on total catalogue units per week summed over all 251 SKUs.

Writes results to `experiments/real_test_breakdown.json` without tuning or modifying
any existing module.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecom_agents.agents.demand import DemandAgent
from ecom_agents.agents.reputation import ReputationAgent
from ecom_agents.real_data import build_online_retail_world
from experiments.real_ridge_tuning import harmonics_k


def summarize_pred(pred_mat: np.ndarray, actual: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    mae_sku_wk = float(np.mean(np.abs(pred_mat - actual)))
    wape_by_grp = {
        gname: float(np.sum(np.abs(pred_mat[mask] - actual[mask])) / np.sum(actual[mask]))
        for gname, mask in groups.items()
    }
    tot_actual = actual.sum(axis=0)
    tot_pred = pred_mat.sum(axis=0)
    tot_abs_err = np.abs(tot_pred - tot_actual)
    return {
        "mae_units_per_sku_week": mae_sku_wk,
        "wape_by_volume_group": wape_by_grp,
        "total_weekly": {
            "actual": tot_actual.tolist(),
            "predicted": tot_pred.tolist(),
            "mae_total_units_per_week": float(np.mean(tot_abs_err)),
            "wape_total_weekly": float(np.sum(tot_abs_err) / np.sum(tot_actual)),
            "mape_total_weekly": float(np.mean(tot_abs_err / tot_actual)),
            "mean_signed_bias_units_per_week": float(np.mean(tot_pred - tot_actual)),
        },
    }


def agg_seeds(items: list[dict], groups: dict[str, np.ndarray]) -> dict:
    return {
        "mae_units_per_sku_week": {
            "mean": float(np.mean([x["mae_units_per_sku_week"] for x in items])),
            "std": float(np.std([x["mae_units_per_sku_week"] for x in items])),
        },
        "wape_by_volume_group": {
            g: {
                "mean": float(np.mean([x["wape_by_volume_group"][g] for x in items])),
                "std": float(np.std([x["wape_by_volume_group"][g] for x in items])),
            }
            for g in groups
        },
        "total_weekly": {
            "mae_total_units_per_week": {
                "mean": float(np.mean([x["total_weekly"]["mae_total_units_per_week"] for x in items])),
                "std": float(np.std([x["total_weekly"]["mae_total_units_per_week"] for x in items])),
            },
            "wape_total_weekly": {
                "mean": float(np.mean([x["total_weekly"]["wape_total_weekly"] for x in items])),
                "std": float(np.std([x["total_weekly"]["wape_total_weekly"] for x in items])),
            },
            "mape_total_weekly": {
                "mean": float(np.mean([x["total_weekly"]["mape_total_weekly"] for x in items])),
                "std": float(np.std([x["total_weekly"]["mape_total_weekly"] for x in items])),
            },
            "mean_signed_bias_units_per_week": {
                "mean": float(np.mean([x["total_weekly"]["mean_signed_bias_units_per_week"] for x in items])),
                "std": float(np.std([x["total_weekly"]["mean_signed_bias_units_per_week"] for x in items])),
            },
            "mean_predicted_across_seeds": np.mean([x["total_weekly"]["predicted"] for x in items], axis=0).tolist(),
        },
    }


def main():
    seeds = [1, 2, 3, 4, 5]
    window = 8
    world, cfg, meta = build_online_retail_world("data/data.csv", test_weeks=8, window=window, seed=42)
    t0 = meta["t0"]       # 43
    n_weeks = cfg.n_weeks # 51

    rep_hat = ReputationAgent(cfg, backend="light").fit(world.reviews, t0).build_series(
        world.reviews, cfg.n_products, n_weeks
    )

    # Volume groups defined strictly on training weeks [:t0] (no test leakage)
    train_mean_units = world.units_hist[:, :t0].mean(axis=1)
    q1, q2 = np.quantile(train_mean_units, [1.0 / 3.0, 2.0 / 3.0])
    groups = {
        "low": train_mean_units <= q1,
        "medium": (train_mean_units > q1) & (train_mean_units <= q2),
        "high": train_mean_units > q2,
    }

    actual = world.units_hist[:, t0:n_weeks]     # (251, 8)
    naive_pred = world.units_hist[:, t0 - 1:n_weeks - 1]

    # Ridge tuned (w=8, harm=1, alpha=1)
    ag_r = DemandAgent(cfg, backend="light")
    ag_r.mq = ag_r._safe_log_means(world.units_hist[:, :t0])
    ag_r.mp = ag_r._safe_log_means(world.price_hist[:, :t0])
    ag_r.mc = ag_r._safe_log_means(world.comp_price[:, :t0])
    F_r = ag_r.features(world.units_hist, world.price_hist, world.comp_price, rep_hat)
    n = F_r.shape[0]
    Xs, ys = [], []
    for w in range(window, t0):
        X, _ = ag_r._xe(F_r, world.price_hist, w)
        dlogp = np.log(world.price_hist[:, w]) - np.log(world.price_hist[:, w - 1])
        hk = np.repeat(harmonics_k(w, 1), n, axis=0)
        Xs.append(ag_r._flat(X, np.concatenate([dlogp[:, None], hk], axis=1)))
        ys.append(F_r[:, w, 0])
    reg_tuned = Ridge(alpha=1.0).fit(np.concatenate(Xs), np.concatenate(ys))
    r_cols = []
    for w in range(t0, n_weeks):
        X, _ = ag_r._xe(F_r, world.price_hist, w)
        dlogp = np.log(world.price_hist[:, w]) - np.log(world.price_hist[:, w - 1])
        hk = np.repeat(harmonics_k(w, 1), n, axis=0)
        r_cols.append(np.exp(reg_tuned.predict(ag_r._flat(X, np.concatenate([dlogp[:, None], hk], axis=1))) + ag_r.mq))
    ridge_tuned_pred = np.stack(r_cols, axis=1)

    # 0_lstm_w8 across 5 seeds
    lstm_preds = []
    for s in seeds:
        np.random.seed(s)
        torch.manual_seed(s)
        cfg_s = copy.deepcopy(cfg)
        cfg_s.seed = s
        ag = DemandAgent(cfg_s, backend="torch").fit(world, rep_hat)
        F = ag.features(world.units_hist, world.price_hist, world.comp_price, rep_hat)
        l_cols = [np.exp(ag.predict_centered(*ag._xe(F, world.price_hist, w)) + ag.mq) for w in range(t0, n_weeks)]
        lstm_preds.append(np.stack(l_cols, axis=1))

    naive_sum = summarize_pred(naive_pred, actual, groups)
    ridge_sum = summarize_pred(ridge_tuned_pred, actual, groups)
    lstm_seed_sums = [summarize_pred(p, actual, groups) for p in lstm_preds]
    lstm_agg = agg_seeds(lstm_seed_sums, groups)

    out_path = Path(__file__).resolve().parent / "real_test_breakdown.json"
    out = {
        "test_weeks": [t0, n_weeks],
        "n_products": int(cfg.n_products),
        "volume_groups_train_[:43]": {
            "thresholds_mean_units_per_week": {"q33": float(q1), "q67": float(q2)},
            "counts": {g: int(m.sum()) for g, m in groups.items()},
        },
        "actual_total_units_by_week": actual.sum(axis=0).tolist(),
        "naive": naive_sum,
        "ridge_tuned_w8_h1_a1": ridge_sum,
        "0_lstm_w8": {**lstm_agg, "per_seed": lstm_seed_sums},
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("Volume groups (train [:43] mean units/week): q33=%.2f, q67=%.2f | counts=%s" % (
        q1, q2, {g: int(m.sum()) for g, m in groups.items()}
    ))
    print("Actual weekly total units [43..50]:", [round(x, 1) for x in out["actual_total_units_by_week"]])
    print("\n1) MAE (units / SKU-week):")
    print("  naive      : %.2f" % naive_sum["mae_units_per_sku_week"])
    print("  Ridge tuned: %.2f" % ridge_sum["mae_units_per_sku_week"])
    print("  0_lstm_w8  : %.2f +/- %.2f" % (
        lstm_agg["mae_units_per_sku_week"]["mean"], lstm_agg["mae_units_per_sku_week"]["std"]
    ))
    print("\n2) WAPE by volume group:")
    for g in ("low", "medium", "high"):
        print("  %-6s | naive=%.5f | Ridge_tuned=%.5f | 0_lstm_w8=%.5f +/- %.5f" % (
            g, naive_sum["wape_by_volume_group"][g], ridge_sum["wape_by_volume_group"][g],
            lstm_agg["wape_by_volume_group"][g]["mean"], lstm_agg["wape_by_volume_group"][g]["std"]
        ))
    print("\n3) Error on TOTAL units per week (summed over 251 SKUs):")
    print("  naive      : MAE=%.1f | WAPE=%.5f | MAPE=%.5f | mean_bias=%.1f" % (
        naive_sum["total_weekly"]["mae_total_units_per_week"], naive_sum["total_weekly"]["wape_total_weekly"],
        naive_sum["total_weekly"]["mape_total_weekly"], naive_sum["total_weekly"]["mean_signed_bias_units_per_week"]
    ))
    print("  Ridge tuned: MAE=%.1f | WAPE=%.5f | MAPE=%.5f | mean_bias=%.1f" % (
        ridge_sum["total_weekly"]["mae_total_units_per_week"], ridge_sum["total_weekly"]["wape_total_weekly"],
        ridge_sum["total_weekly"]["mape_total_weekly"], ridge_sum["total_weekly"]["mean_signed_bias_units_per_week"]
    ))
    print("  0_lstm_w8  : MAE=%.1f +/- %.1f | WAPE=%.5f +/- %.5f | MAPE=%.5f +/- %.5f | mean_bias=%.1f +/- %.1f" % (
        lstm_agg["total_weekly"]["mae_total_units_per_week"]["mean"],
        lstm_agg["total_weekly"]["mae_total_units_per_week"]["std"],
        lstm_agg["total_weekly"]["wape_total_weekly"]["mean"],
        lstm_agg["total_weekly"]["wape_total_weekly"]["std"],
        lstm_agg["total_weekly"]["mape_total_weekly"]["mean"],
        lstm_agg["total_weekly"]["mape_total_weekly"]["std"],
        lstm_agg["total_weekly"]["mean_signed_bias_units_per_week"]["mean"],
        lstm_agg["total_weekly"]["mean_signed_bias_units_per_week"]["std"],
    ))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
