"""Cached DistilBERT scoring and real-data pipeline runner (no edits to reputation.py).

Stages:
  --stage score  : Score unique review texts sorted by length (512 truncation, batch_size=64),
                   checkpointing every 2,000 texts to data/review_scores_partial.csv, then
                   writing data/review_scores.csv.
  --stage run    : Run `run_real.py --backend torch` using data/review_scores.csv via an
                   in-process patch of `TransformerSentiment.fit` and `.predict_proba`.
  --stage report : Evaluate accuracy and negative-class precision/recall/F1 from
                   data/review_scores.csv against ratings in data/reviews_for_project.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "REP_MODEL",
    r"C:\Users\hp\Downloads\projet8_tarification_dynamique\projet8-tarification-dynamique"
    r"\ecom_agents\models\distilbert_ft_amazon",
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import run_real
from ecom_agents.agents.reputation import TransformerSentiment


def score_unique_reviews(
    reviews_path: Path,
    scores_path: Path,
    partial_path: Path,
    chunk_size: int = 2000,
) -> None:
    df = pd.read_csv(reviews_path, dtype={"product_id": str})
    unique_texts = df["text"].astype(str).unique().tolist()

    done_texts: set[str] = set()
    if partial_path.exists():
        part_df = pd.read_csv(partial_path)
        done_texts = set(part_df["text"].astype(str).tolist())
        print(f"[score] Resuming from {partial_path}: {len(done_texts)}/{len(unique_texts)} already scored")

    remaining = [t for t in unique_texts if t not in done_texts]
    remaining.sort(key=len)
    print(f"[score] Remaining unique texts to score: {len(remaining)} (sorted by length)")

    if remaining:
        clf = TransformerSentiment(backend="torch").fit([], [])
        t_start = time.perf_counter()
        scored_now = 0
        for start in range(0, len(remaining), chunk_size):
            chunk = remaining[start:start + chunk_size]
            probs = clf.predict_proba(np.asarray(chunk, dtype=object))
            chunk_df = pd.DataFrame({"text": chunk, "prob_pos": probs.astype(float)})
            write_header = not partial_path.exists()
            chunk_df.to_csv(partial_path, mode="a", header=write_header, index=False, encoding="utf-8")

            scored_now += len(chunk)
            elapsed = time.perf_counter() - t_start
            rate = elapsed / scored_now
            eta = rate * (len(remaining) - scored_now)
            total_done = len(done_texts) + scored_now
            print(
                f"[score] {total_done}/{len(unique_texts)} ({100.0 * total_done / len(unique_texts):.1f}%) "
                f"| elapsed={elapsed:.1f}s | ETA={eta:.1f}s ({eta / 60:.1f} min)",
                flush=True,
            )

    final_df = pd.read_csv(partial_path).drop_duplicates(subset=["text"], keep="last").reset_index(drop=True)
    final_df.to_csv(scores_path, index=False, encoding="utf-8")
    print(f"[score] Wrote {len(final_df)} unique scores to {scores_path}")


def run_with_cached_scores(
    reviews_path: Path,
    scores_path: Path,
    csv_path: Path,
    test_weeks: int,
    window: int,
    seed: int,
) -> None:
    scores_df = pd.read_csv(scores_path)
    score_map = dict(zip(scores_df["text"].astype(str), scores_df["prob_pos"].astype(float)))

    def _noop_fit(self, texts, y):
        return self

    def _cached_predict_proba(self, texts) -> np.ndarray:
        return np.array([score_map[str(t)] for t in texts], dtype=float)

    TransformerSentiment.fit = _noop_fit
    TransformerSentiment.predict_proba = _cached_predict_proba

    sys.argv = [
        "run_real.py",
        "--csv", str(csv_path),
        "--reviews", str(reviews_path),
        "--backend", "torch",
        "--test-weeks", str(test_weeks),
        "--window", str(window),
        "--seed", str(seed),
    ]
    run_real.main()


def report_score_metrics(reviews_path: Path, scores_path: Path, t0: int = 43) -> None:
    rev = pd.read_csv(reviews_path, dtype={"product_id": str})
    scores = pd.read_csv(scores_path)
    merged = rev.merge(scores, on="text", how="inner")
    merged = merged[merged["rating"] != 3].copy()
    merged["y_true"] = (merged["rating"] >= 4).astype(int)
    merged["y_pred"] = (merged["prob_pos"] > 0.5).astype(int)

    for label, sub in (("All rows (rating != 3)", merged), (f"Weeks < {t0} (rating != 3)", merged[merged["week"] < t0])):
        acc = float(accuracy_score(sub["y_true"], sub["y_pred"]))
        prec_neg, rec_neg, f1_neg, _ = precision_recall_fscore_support(
            sub["y_true"], sub["y_pred"], pos_label=0, average="binary", zero_division=0
        )
        n_neg = int((sub["y_true"] == 0).sum())
        n_pos = int((sub["y_true"] == 1).sum())
        print(
            f"[{label}] n={len(sub)} (pos={n_pos}, neg={n_neg}) | "
            f"accuracy={acc:.4f} | neg_precision={prec_neg:.4f} | neg_recall={rec_neg:.4f} | neg_F1={f1_neg:.4f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["score", "run", "report"])
    ap.add_argument("--csv", default="data/data.csv")
    ap.add_argument("--reviews", default="data/reviews_for_project.csv")
    ap.add_argument("--scores", default="data/review_scores.csv")
    ap.add_argument("--partial", default="data/review_scores_partial.csv")
    ap.add_argument("--test-weeks", type=int, default=8)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    reviews_path = Path(args.reviews)
    scores_path = Path(args.scores)
    partial_path = Path(args.partial)

    if args.stage == "score":
        score_unique_reviews(reviews_path, scores_path, partial_path)
    elif args.stage == "run":
        run_with_cached_scores(reviews_path, scores_path, Path(args.csv), args.test_weeks, args.window, args.seed)
    elif args.stage == "report":
        report_score_metrics(reviews_path, scores_path)


if __name__ == "__main__":
    main()
