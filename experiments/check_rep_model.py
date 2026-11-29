"""Quick sanity check and timing benchmark for local fine-tuned DistilBERT (REP_MODEL)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["REP_MODEL"] = (
    r"C:\Users\hp\Downloads\projet8_tarification_dynamique\projet8-tarification-dynamique"
    r"\ecom_agents\models\distilbert_ft_amazon"
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from ecom_agents.agents.reputation import HF_MODEL, TransformerSentiment


def main():
    df = pd.read_csv("data/reviews_for_project.csv", dtype={"product_id": str})
    pre = df[df["week"] < 43]
    pos = pre[pre["rating"] >= 4].sample(n=100, random_state=0)
    neg = pre[pre["rating"] <= 2].sample(n=100, random_state=0)

    print(f"HF_MODEL: {HF_MODEL}")
    print(f"Total rows in CSV: {len(df)} | Sampled: {len(pos)} pos + {len(neg)} neg (weeks < 43, seed=0)")

    t0 = time.perf_counter()
    clf = TransformerSentiment(backend="torch").fit([], [])
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_pos = clf.predict_proba(pos["text"].astype(str).to_numpy())
    p_neg = clf.predict_proba(neg["text"].astype(str).to_numpy())
    t_score = time.perf_counter() - t1

    n_total = len(pos) + len(neg)
    sec_per_rev = t_score / n_total
    est_all = sec_per_rev * 53848

    acc_pos = float(np.mean(p_pos > 0.5))
    acc_neg = float(np.mean(p_neg <= 0.5))

    print(f"Model load time        : {t_load:.2f}s")
    print(f"Scoring time (200 rev) : {t_score:.2f}s ({sec_per_rev:.4f} s/review)")
    print(f"Estimated for 53,848   : {est_all:.1f}s ({est_all / 60:.1f} min)")
    print(f"Mean P(pos) | pos grp  : {float(np.mean(p_pos)):.4f} (correct share: {acc_pos:.2%})")
    print(f"Mean P(pos) | neg grp  : {float(np.mean(p_neg)):.4f} (correct share: {acc_neg:.2%})")


if __name__ == "__main__":
    main()
