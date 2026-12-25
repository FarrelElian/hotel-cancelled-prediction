"""Evaluasi model pada split validasi atau uji.

Contoh:
    python -m src.evaluate --model xgb --split val
    python -m src.evaluate --model dummy --split val        # E0
    python -m src.evaluate --model fnn --split test --breakdown
Split uji sebaiknya dijalankan SEKALI, setelah semua keputusan dibuat dari data validasi.
"""
import argparse
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from src.config import FEATURE_SETS, FIGURES_DIR, METRICS_CSV, REPORTS_DIR, TARGET
from src.logger import get_logger
from src.metrics import compute_metrics
from src.predict import Predictor
from src.preprocessing import read_processed

METRIC_COLS = ["pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1", "brier", "threshold"]


def _append(rows):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if METRICS_CSV.exists():
        new = pd.concat([pd.read_csv(METRICS_CSV), new], ignore_index=True)
    new.to_csv(METRICS_CSV, index=False)


def _breakdown(df, proba, thr, tag):
    d = df.copy()
    d["pred"] = (proba >= thr).astype(int)
    d["lead_time_bin"] = pd.cut(d["lead_time"], [-1, 7, 30, 90, 180, 10_000],
                                labels=["0-7", "8-30", "31-90", "91-180", ">180"])
    out = []
    for col in ("hotel", "lead_time_bin", "market_segment"):
        for key, g in d.groupby(col, observed=True):
            m = compute_metrics(g[TARGET], proba[g.index], thr) if g[TARGET].nunique() > 1 else {}
            out.append({"group": col, "value": str(key), "n": len(g),
                        "cancel_rate": g[TARGET].mean(), "precision": m.get("precision"),
                        "recall": m.get("recall"), "f1": m.get("f1"), "pr_auc": m.get("pr_auc")})
    path = REPORTS_DIR / f"breakdown_{tag}.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["xgb", "fnn", "tabnet", "dummy"], required=True)
    ap.add_argument("--features", choices=FEATURE_SETS, default="main")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--breakdown", action="store_true")
    args = ap.parse_args()

    tag = f"{args.model}_{args.features}_{args.split}"
    log = get_logger(f"evaluate_{tag}")
    if args.split == "test":
        log.warning("Split UJI: jalankan sekali, setelah model dan threshold dipilih dari validasi.")
    df = read_processed(args.split)
    y = df[TARGET].to_numpy()
    now = datetime.now().isoformat(timespec="seconds")
    rows, per_seed = [], {}

    if args.model == "dummy":      # E0: selalu menebak kelas mayoritas data latih
        train_rate = read_processed("train")[TARGET].mean()
        proba = np.full(len(y), train_rate)
        thr = 0.5 if train_rate < 0.5 else 0.0
        m = compute_metrics(y, proba, thr)
        rows.append({"timestamp": now, "model": "dummy", "features": "-", "split": args.split,
                     "seed": 0, **{k: m[k] for k in METRIC_COLS}})
        per_seed[0] = (proba, thr, m)
    else:
        for seed in Predictor(args.model, args.features).bundle["seeds"]:
            p = Predictor(args.model, args.features, seed)
            proba = p.predict_proba_df(df)
            m = compute_metrics(y, proba, p.threshold)
            per_seed[seed] = (proba, p.threshold, m)
            rows.append({"timestamp": now, "model": args.model, "features": args.features,
                         "split": args.split, "seed": seed, **{k: m[k] for k in METRIC_COLS}})
            log.info("Seed %d | %s", seed, {k: round(v, 4) for k, v in m.items()})

    arr = pd.DataFrame(rows)[METRIC_COLS]
    for k in METRIC_COLS[:-1]:
        log.info("%-10s mean=%.4f std=%.4f", k, arr[k].mean(), arr[k].std(ddof=0))
    _append(rows)

    # gambar untuk seed dengan PR-AUC tertinggi
    best = max(per_seed, key=lambda s: per_seed[s][2]["pr_auc"])
    proba, thr, _ = per_seed[best]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, (proba >= thr).astype(int), ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix: {tag}")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"cm_{tag}.png", dpi=150); plt.close(fig)
    if args.model != "dummy":
        fig, ax = plt.subplots(figsize=(4.5, 4))
        PrecisionRecallDisplay.from_predictions(y, proba, ax=ax)
        ax.set_title(f"Kurva PR: {tag}")
        fig.tight_layout(); fig.savefig(FIGURES_DIR / f"pr_{tag}.png", dpi=150); plt.close(fig)
    if args.breakdown and args.model != "dummy":
        log.info("Breakdown: %s", _breakdown(df, proba, thr, tag))
    log.info("Selesai. Ringkasan ditambahkan ke %s", METRICS_CSV)


if __name__ == "__main__":
    main()
