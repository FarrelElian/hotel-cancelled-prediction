"""Latih satu model: random search di data validasi, lalu beberapa seed.

Contoh:
    python -m src.train --model xgb
    python -m src.train --model fnn --features plus_deposit --trials 10
    python -m src.train --model tabnet --class-weight
    python -m src.train --model xgb --quick        # uji cepat alur kerja
"""
import argparse
import importlib
import importlib.metadata as md
import platform
import time
from datetime import datetime

import joblib
import numpy as np

from src.config import (FEATURE_SETS, MODEL_MODULES, MODELS_DIR, SEED, TARGET)
from src.logger import get_logger
from src.metrics import best_f1_threshold, compute_metrics
from src.preprocessing import Preprocessor, read_processed


def _versions():
    out = {"python": platform.python_version()}
    for p in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "pytorch-tabnet", "shap"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_MODULES, required=True)
    ap.add_argument("--features", choices=FEATURE_SETS, default="main")
    ap.add_argument("--trials", type=int, default=10, help="jumlah percobaan random search")
    ap.add_argument("--seeds", type=int, default=None, help="default: 1 untuk xgb, 3 untuk fnn/tabnet")
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--quick", action="store_true", help="uji cepat: epoch/pohon sedikit")
    args = ap.parse_args()

    log = get_logger(f"train_{args.model}_{args.features}")
    mod = importlib.import_module(MODEL_MODULES[args.model])
    n_seeds = args.seeds or (1 if args.model == "xgb" else 3)
    trials = 2 if args.quick else args.trials
    log.info("Argumen: %s", vars(args))
    log.info("Versi: %s", _versions())

    train = read_processed("train")
    val = read_processed("val")
    num_cols, cat_cols = FEATURE_SETS[args.features]
    log.info("Train %s | Val %s", train.shape, val.shape)
    log.info("Fitur numerik (%d): %s", len(num_cols), num_cols)
    log.info("Fitur kategori (%d): %s", len(cat_cols), cat_cols)
    log.info("Tingkat pembatalan train=%.4f val=%.4f", train[TARGET].mean(), val[TARGET].mean())

    pre = Preprocessor(num_cols, cat_cols).fit(train)
    log.info("Dimensi kategori (termasuk 'Other'): %s", dict(zip(cat_cols, pre.cat_dims)))
    tr = (*pre.transform_index(train), train[TARGET].to_numpy())
    va = (*pre.transform_index(val), val[TARGET].to_numpy())

    # ---- tuning: random search, kriteria = PR-AUC validasi
    rng = np.random.default_rng(SEED)
    best_params, best_score = None, -1.0
    for t in range(1, trials + 1):
        params = mod.sample_params(rng)
        t0 = time.time()
        model = mod.fit(params, pre, tr, va, SEED, args.class_weight, args.quick, log)
        score = compute_metrics(va[2], mod.predict_proba(model, pre, va[0], va[1]), 0.5)["pr_auc"]
        log.info("Trial %d/%d | val_pr_auc=%.4f | %.1fs | %s", t, trials, score, time.time() - t0, params)
        if score > best_score:
            best_params, best_score = params, score
    log.info("Parameter terbaik: %s (val_pr_auc=%.4f)", best_params, best_score)

    # ---- latih ulang dengan beberapa seed
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = str(MODELS_DIR / f"{args.model}_{args.features}")
    seeds = [SEED + i for i in range(n_seeds)]
    val_scores, thresholds, seconds = {}, {}, {}
    for s in seeds:
        t0 = time.time()
        model = mod.fit(best_params, pre, tr, va, s, args.class_weight, args.quick, log)
        seconds[s] = time.time() - t0
        proba = mod.predict_proba(model, pre, va[0], va[1])
        thresholds[s] = best_f1_threshold(va[2], proba)
        val_scores[s] = compute_metrics(va[2], proba, thresholds[s])
        mod.save(model, f"{prefix}_seed{s}")
        log.info("Seed %d | %.1fs | val: %s", s, seconds[s], val_scores[s])

    best_seed = max(seeds, key=lambda s: val_scores[s]["pr_auc"])
    bundle = {
        "model": args.model, "features": args.features, "pre": pre, "params": best_params,
        "class_weight": args.class_weight, "seeds": seeds, "best_seed": best_seed,
        "thresholds": thresholds, "val_scores": val_scores, "train_seconds": seconds,
        "background": pre.to_shap(train.sample(min(50, len(train)), random_state=SEED)),
        "trained_at": datetime.now().isoformat(timespec="seconds"), "versions": _versions(),
    }
    joblib.dump(bundle, prefix + ".joblib")
    pr = [val_scores[s]["pr_auc"] for s in seeds]
    log.info("Selesai. PR-AUC validasi: %.4f +- %.4f (seed terbaik=%d). Bundle: %s.joblib",
             np.mean(pr), np.std(pr), best_seed, prefix)


if __name__ == "__main__":
    main()
