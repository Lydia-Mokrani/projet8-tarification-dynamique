"""Validation ablation for real Online Retail data (weeks [35, 43) only).

Methodological notes & safeguards:
- Test weeks [43, 51) are strictly excluded from this script (never loaded into the
  validation World). Note also that pre-Christmas test weeks [43, 51) average ~20% higher
  unit volume than pre-test weeks [0, 43), so validation [35, 43) may not fully reflect
  the test-period level shift.
- Step (0) builds Ridge, MLP, and LSTM directly through `DemandAgent` so any kept change
  reproduces identically in `run_real.py`.
- In Step (1) (p95 capping), each product's 95th percentile is computed strictly on training
  weeks [:t_val] and applied both to the training series AND to the lag inputs fed at
  validation/test time, while MAPE and WAPE are always evaluated against uncapped actuals.
- Naive and Ridge are deterministic given the dataset; 5-seed std measures training
  randomness (weight initialization / mini-batch shuffling) for MLP and LSTM.
- A change is kept only when its validation gain exceeds the 5-seed std AND improves at
  least 3/5 seeds. Ensemble weights are fixed at 0.5 / 0.5 without tuning.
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

from ecom_agents.agents.demand import DemandAgent, harmonics
from ecom_agents.agents.reputation import ReputationAgent
from ecom_agents.config import Config
from ecom_agents.data import World
from ecom_agents.nn_models import predict_lstm, train_lstm
from ecom_agents.real_data import build_online_retail_world


def slice_pretest_world(world_full: World, t0: int, val_weeks: int, window: int) -> tuple[World, Config]:
    """Slice World strictly to [:t0] so test weeks >= t0 cannot be touched."""
    cfg = copy.deepcopy(world_full.cfg)
    cfg.n_weeks = t0
    cfg.test_weeks = val_weeks
    cfg.window = window
    rev = world_full.reviews[world_full.reviews["week"] < t0].copy()
    w = World(
        cfg=cfg,
        products=world_full.products.copy(),
        p_ref=world_full.p_ref.copy(),
        cost=world_full.cost.copy(),
        units_hist=world_full.units_hist[:, :t0].copy(),
        price_hist=world_full.price_hist[:, :t0].copy(),
        comp_price=world_full.comp_price[:, :t0].copy(),
        reviews=rev,
        simulatable=False,
    )
    return w, cfg


def cap_units_p95(world_val: World, t_val: int) -> World:
    """Apply training-only [:t_val] 95th percentile cap to training series and lag inputs."""
    p95 = np.percentile(world_val.units_hist[:, :t_val], 95, axis=1, keepdims=True)
    w_cap = copy.copy(world_val)
    w_cap.units_hist = np.minimum(world_val.units_hist, p95)
    return w_cap


def compute_metrics(preds: list[np.ndarray], actuals: list[np.ndarray]) -> tuple[float, float]:
    p = np.concatenate(preds)
    a = np.concatenate(actuals)
    mape = float(np.mean(np.abs(p - a) / a))
    wape = float(np.sum(np.abs(p - a)) / np.sum(a))
    return mape, wape


def eval_via_demand_agent(
    world_raw: World,
    rep_hat: np.ndarray,
    t_val: int,
    t0: int,
    window: int,
    seed: int,
    backend: str,
    cap_p95: bool,
) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = copy.deepcopy(world_raw.cfg)
    cfg.seed = seed
    cfg.window = window
    w_in = cap_units_p95(world_raw, t_val) if cap_p95 else world_raw
    w_in.cfg = cfg

    ag = DemandAgent(cfg, backend=backend).fit(w_in, rep_hat)
    F = ag.features(w_in.units_hist, w_in.price_hist, w_in.comp_price, rep_hat)

    m_preds, r_preds, n_preds, actuals = [], [], [], []
    for w in range(t_val, t0):
        X, E = ag._xe(F, w_in.price_hist, w)
        m_preds.append(np.exp(ag.predict_centered(X, E) + ag.mq))
        r_preds.append(np.exp(ag.linear.predict(ag._flat(X, E)) + ag.mq))
        n_preds.append(world_raw.units_hist[:, w - 1])
        actuals.append(world_raw.units_hist[:, w])

    m_mape, m_wape = compute_metrics(m_preds, actuals)
    r_mape, r_wape = compute_metrics(r_preds, actuals)
    n_mape, n_wape = compute_metrics(n_preds, actuals)
    e_preds = [0.5 * r + 0.5 * m for r, m in zip(r_preds, m_preds)]
    e_mape, e_wape = compute_metrics(e_preds, actuals)

    return {
        "model_mape": m_mape, "model_wape": m_wape,
        "ridge_mape": r_mape, "ridge_wape": r_wape,
        "naive_mape": n_mape, "naive_wape": n_wape,
        "ens_mape": e_mape, "ens_wape": e_wape,
    }


def eval_lstm_mean4(
    world_raw: World,
    rep_hat: np.ndarray,
    t_val: int,
    t0: int,
    window: int,
    seed: int,
    cap_p95: bool,
) -> dict:
    """LSTM-only ablation adding causal 4-week rolling centered log-demand mean to E."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = copy.deepcopy(world_raw.cfg)
    cfg.seed = seed
    cfg.window = window
    w_in = cap_units_p95(world_raw, t_val) if cap_p95 else world_raw

    def build_xe_mean4(stat_end: int, w_start: int, w_end: int):
        ag = DemandAgent(cfg, backend="torch")
        ag.mq = ag._safe_log_means(w_in.units_hist[:, :stat_end])
        ag.mp = ag._safe_log_means(w_in.price_hist[:, :stat_end])
        ag.mc = ag._safe_log_means(w_in.comp_price[:, :stat_end])
        F = ag.features(w_in.units_hist, w_in.price_hist, w_in.comp_price, rep_hat)
        Xs, Es, ys = [], [], []
        for w in range(w_start, w_end):
            X, E = ag._xe(F, w_in.price_hist, w)
            m4 = F[:, w - 4:w, 0].mean(axis=1, keepdims=True)
            Xs.append(X)
            Es.append(np.concatenate([E, m4], axis=1))
            ys.append(F[:, w, 0])
        return np.concatenate(Xs), np.concatenate(Es), np.concatenate(ys), ag, F

    val_es = min(cfg.test_weeks, max(4, (t_val - window) // 5))
    t_es = t_val - val_es
    X_tr, E_tr, y_tr, _, _ = build_xe_mean4(t_es, window, t_es)
    X_va, E_va, y_va, _, _ = build_xe_mean4(t_es, t_es, t_val)
    _, best_epoch = train_lstm(
        X_tr, E_tr, y_tr, seed, epochs=cfg.lstm_epochs,
        X_val=X_va, E_val=E_va, y_val=y_va, return_best_epoch=True,
    )
    X_full, E_full, y_full, ag, F = build_xe_mean4(t_val, window, t_val)
    net = train_lstm(X_full, E_full, y_full, seed, epochs=best_epoch)

    # Ridge stays unchanged (without mean4) for fair 0.5/0.5 ensemble comparison
    ag_base = DemandAgent(cfg, backend="torch")
    X_rb, E_rb, y_rb = ag_base._build_windows(w_in, rep_hat, window, t_val, t_val)
    ridge = Ridge(alpha=1.0).fit(ag_base._flat(X_rb, E_rb), y_rb)

    m_preds, r_preds, actuals = [], [], []
    for w in range(t_val, t0):
        X, E = ag._xe(F, w_in.price_hist, w)
        m4 = F[:, w - 4:w, 0].mean(axis=1, keepdims=True)
        E_m4 = np.concatenate([E, m4], axis=1)
        m_preds.append(np.exp(predict_lstm(net, X, E_m4) + ag.mq))
        r_preds.append(np.exp(ridge.predict(ag_base._flat(X, E)) + ag.mq))
        actuals.append(world_raw.units_hist[:, w])

    m_mape, m_wape = compute_metrics(m_preds, actuals)
    e_preds = [0.5 * r + 0.5 * m for r, m in zip(r_preds, m_preds)]
    e_mape, e_wape = compute_metrics(e_preds, actuals)
    return {"model_mape": m_mape, "model_wape": m_wape, "ens_mape": e_mape, "ens_wape": e_wape}


def summarize_step(name: str, per_seed: list[dict], ref_per_seed: list[dict] | None, metric_prefix: str = "model") -> dict:
    mapes = [r[f"{metric_prefix}_mape"] for r in per_seed]
    wapes = [r[f"{metric_prefix}_wape"] for r in per_seed]
    m_mean, m_std = float(np.mean(mapes)), float(np.std(mapes))
    w_mean, w_std = float(np.mean(wapes)), float(np.std(wapes))
    row = {
        "step": name,
        "mape_mean": m_mean, "mape_std": m_std, "mape_per_seed": mapes,
        "wape_mean": w_mean, "wape_std": w_std, "wape_per_seed": wapes,
        "decision": "BASELINE", "disagree": False, "wins_mape": 0, "wins_wape": 0,
    }
    if ref_per_seed is not None:
        ref_m = [r["model_mape"] for r in ref_per_seed]
        ref_w = [r["model_wape"] for r in ref_per_seed]
        dm = float(np.mean(ref_m)) - m_mean
        dw = float(np.mean(ref_w)) - w_mean
        wins_m = sum(b > a for a, b in zip(mapes, ref_m))
        wins_w = sum(b > a for a, b in zip(wapes, ref_w))
        disagree = (dm > 0 and dw <= 0) or (dw > 0 and dm <= 0)
        keep_m = dm > m_std and wins_m >= 3
        keep_w = dw > w_std and wins_w >= 3
        row.update({
            "delta_mape": -dm, "delta_wape": -dw,
            "wins_mape": wins_m, "wins_wape": wins_w,
            "disagree": disagree,
            "decision": "KEEP" if (keep_m and keep_w) else "DROP",
        })
    return row


def main():
    seeds = [1, 2, 3, 4, 5]
    world_full, _, meta = build_online_retail_world("data/data.csv", test_weeks=8, window=8, seed=42)
    t0 = meta["t0"]          # 43 (test weeks [43, 51) untouched)
    val_weeks = 8
    t_val = t0 - val_weeks   # 35 (validation weeks [35, 43))

    world_val, cfg_val = slice_pretest_world(world_full, t0=t0, val_weeks=val_weeks, window=8)
    rep_hat = ReputationAgent(cfg_val, backend="light").fit(world_val.reviews, t_val).build_series(
        world_val.reviews, cfg_val.n_products, t0
    )

    # Pre-test volume context (note: test weeks [43, 51) are NOT accessed)
    mean_tr_units = float(world_val.units_hist[:, :t_val].mean())
    mean_va_units = float(world_val.units_hist[:, t_val:t0].mean())

    # Step 0: Baselines (Ridge, MLP, LSTM, Naive) via DemandAgent
    s0_lstm = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, 8, s, "torch", False) for s in seeds]
    s0_mlp = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, 8, s, "light", False) for s in seeds]

    rows = []
    # Deterministic baselines
    naive_row = summarize_step("0_naive (det.)", s0_lstm, None, "naive")
    ridge_row = summarize_step("0_ridge_w8 (det.)", s0_lstm, None, "ridge")
    mlp_row = summarize_step("0_mlp_w8", s0_mlp, None, "model")
    lstm_row = summarize_step("0_lstm_w8", s0_lstm, None, "model")
    rows.extend([naive_row, ridge_row, mlp_row, lstm_row])

    best_lstm = s0_lstm
    best_cfg = {"cap_p95": False, "window": 8, "mean4": False}

    # Step 1: p95 capping (training-only p95 applied to training series and val lag inputs)
    s1_lstm = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, 8, s, "torch", True) for s in seeds]
    s1_ridge_row = summarize_step("1_ridge_w8_cap95 (det.)", s1_lstm, None, "ridge")
    s1_lstm_row = summarize_step("1_lstm_w8_cap95", s1_lstm, best_lstm, "model")
    rows.extend([s1_ridge_row, s1_lstm_row])
    if s1_lstm_row["decision"] == "KEEP":
        best_lstm = s1_lstm
        best_cfg["cap_p95"] = True

    # Step 2: Window sweep (4, 6, 8)
    win_candidates = {}
    for w_cand in (4, 6):
        res_w = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, w_cand, s, "torch", best_cfg["cap_p95"]) for s in seeds]
        r_row = summarize_step(f"2_ridge_w{w_cand} (det.)", res_w, None, "ridge")
        l_row = summarize_step(f"2_lstm_w{w_cand}", res_w, best_lstm, "model")
        rows.extend([r_row, l_row])
        win_candidates[w_cand] = (l_row, res_w)

    # Pick winning window if any strictly satisfies KEEP and beats the other
    kept_wins = [(w_c, info[0], info[1]) for w_c, info in win_candidates.items() if info[0]["decision"] == "KEEP"]
    if kept_wins:
        w_best, _, res_best = min(kept_wins, key=lambda x: x[1]["wape_mean"])
        best_cfg["window"] = w_best
        best_lstm = res_best

    # Step 3: 4-week rolling mean feature (LSTM only; skip if window == 4)
    if best_cfg["window"] == 4:
        rows.append({
            "step": "3_lstm_mean4", "mape_mean": np.nan, "mape_std": np.nan, "wape_mean": np.nan, "wape_std": np.nan,
            "decision": "SKIP (redundant w=4)", "disagree": False, "wins_mape": 0, "wins_wape": 0,
        })
    else:
        s3_lstm = [
            eval_lstm_mean4(world_val, rep_hat, t_val, t0, best_cfg["window"], s, best_cfg["cap_p95"])
            for s in seeds
        ]
        s3_row = summarize_step(f"3_lstm_w{best_cfg['window']}_mean4", s3_lstm, best_lstm, "model")
        rows.append(s3_row)
        if s3_row["decision"] == "KEEP":
            best_lstm = s3_lstm
            best_cfg["mean4"] = True

    # Step 4: Fixed 0.5 / 0.5 average of Ridge + kept LSTM (compare vs best single model on validation)
    # Determine best single reference (deterministic Ridge at kept window/cap vs kept LSTM)
    if best_cfg["mean4"]:
        # Compare against best single between Ridge (at kept window/cap) and s3_lstm
        s_ridge_ref = [eval_via_demand_agent(world_val, rep_hat, t_val, t0, best_cfg["window"], s, "torch", best_cfg["cap_p95"]) for s in seeds]
        ridge_ref_mape = float(np.mean([r["ridge_mape"] for r in s_ridge_ref]))
        ridge_ref_wape = float(np.mean([r["ridge_wape"] for r in s_ridge_ref]))
    else:
        ridge_ref_mape = float(np.mean([r["ridge_mape"] for r in best_lstm]))
        ridge_ref_wape = float(np.mean([r["ridge_wape"] for r in best_lstm]))

    ens_mapes = [r["ens_mape"] for r in best_lstm]
    ens_wapes = [r["ens_wape"] for r in best_lstm]
    lstm_m = [r["model_mape"] for r in best_lstm]
    lstm_w = [r["model_wape"] for r in best_lstm]
    best_single_mape = min(ridge_ref_mape, float(np.mean(lstm_m)))
    best_single_wape = min(ridge_ref_wape, float(np.mean(lstm_w)))
    e_m_mean, e_m_std = float(np.mean(ens_mapes)), float(np.std(ens_mapes))
    e_w_mean, e_w_std = float(np.mean(ens_wapes)), float(np.std(ens_wapes))
    wins_vs_best_m = sum(em < min(ridge_ref_mape, lm) for em, lm in zip(ens_mapes, lstm_m))
    wins_vs_best_w = sum(ew < min(ridge_ref_wape, lw) for ew, lw in zip(ens_wapes, lstm_w))
    dm_e = best_single_mape - e_m_mean
    dw_e = best_single_wape - e_w_mean
    ens_row = {
        "step": f"4_ens_0.5_ridge_lstm_w{best_cfg['window']}",
        "mape_mean": e_m_mean, "mape_std": e_m_std, "mape_per_seed": ens_mapes,
        "wape_mean": e_w_mean, "wape_std": e_w_std, "wape_per_seed": ens_wapes,
        "delta_mape": -dm_e, "delta_wape": -dw_e,
        "wins_mape": wins_vs_best_m, "wins_wape": wins_vs_best_w,
        "disagree": (dm_e > 0 and dw_e <= 0) or (dw_e > 0 and dm_e <= 0),
        "decision": "KEEP" if (dm_e > e_m_std and dw_e > e_w_std and wins_vs_best_m >= 3 and wins_vs_best_w >= 3) else "DROP",
    }
    rows.append(ens_row)

    print(f"Real UK Online Retail validation: {cfg_val.n_products} SKUs | weeks [35, 43) | seeds={seeds}")
    print(f"Mean units/SKU-week: train [0,35)={mean_tr_units:.2f}, val [35,43)={mean_va_units:.2f} "
          "(note: test [43,51) pre-Christmas is ~20% higher and untouched).")
    print("Note: Naive and Ridge are deterministic; seed std reflects MLP/LSTM training randomness only.\n")
    print(f"{'Step':<26} | {'Val MAPE':<19} | {'Val WAPE':<19} | {'Wins(M/W)':<9} | {'Decision'}")
    print("-" * 98)
    for r in rows:
        if np.isnan(r["mape_mean"]):
            print(f"{r['step']:<26} | {'-':<19} | {'-':<19} | {'-':<9} | {r['decision']}")
            continue
        m_str = f"{r['mape_mean']:.5f} +/- {r['mape_std']:.5f}"
        w_str = f"{r['wape_mean']:.5f} +/- {r['wape_std']:.5f}"
        win_str = f"{r['wins_mape']}/5,{r['wins_wape']}/5" if r["decision"] in ("KEEP", "DROP") else "-"
        flag = " [DISAGREE]" if r.get("disagree") else ""
        print(f"{r['step']:<26} | {m_str:<19} | {w_str:<19} | {win_str:<9} | {r['decision']}{flag}")

    out_path = Path(__file__).resolve().parent / "real_ablation_val_results.json"
    out_data = {
        "n_products": int(cfg_val.n_products),
        "validation_weeks": [t_val, t0],
        "seeds": seeds,
        "best_lstm_config": best_cfg,
        "ensemble_kept": ens_row["decision"] == "KEEP",
        "rows": rows,
    }
    out_path.write_text(json.dumps(out_data, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x), encoding="utf-8")
    print(f"\nBest LSTM config on validation: {best_cfg} | Ensemble kept: {ens_row['decision'] == 'KEEP'}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
