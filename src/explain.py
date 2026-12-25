"""Penjelasan global (SHAP) untuk satu model.

Contoh:  python -m src.explain --model xgb --n 100
SHAP KernelExplainer lambat untuk FNN dan TabNet; kecilkan --n dan --nsamples jika perlu.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (FEATURE_LABELS, FEATURE_SETS, FIGURES_DIR, REPORTS_DIR,
                        SEED)
from src.logger import get_logger
from src.predict import Predictor
from src.preprocessing import read_processed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["xgb", "fnn", "tabnet"], required=True)
    ap.add_argument("--features", choices=FEATURE_SETS, default="main")
    ap.add_argument("--n", type=int, default=100, help="jumlah baris data validasi yang dijelaskan")
    ap.add_argument("--nsamples", type=int, default=150)
    args = ap.parse_args()

    tag = f"{args.model}_{args.features}"
    log = get_logger(f"explain_{tag}")
    p = Predictor(args.model, args.features)
    df = read_processed("val")
    df = df.sample(min(args.n, len(df)), random_state=SEED).reset_index(drop=True)
    z = p.pre.to_shap(df)
    names = [FEATURE_LABELS.get(n, n) for n in p.pre.feature_names]

    explainer = shap.KernelExplainer(p._proba_shap, p.bundle["background"])
    log.info("Menghitung SHAP untuk %d baris...", len(z))
    sv = np.asarray(explainer.shap_values(z, nsamples=args.nsamples, silent=True))
    sv = sv.reshape(len(z), -1)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(sv, z, feature_names=names, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"shap_bar_{tag}.png", dpi=150); plt.close()
    plt.figure()
    shap.summary_plot(sv, z, feature_names=names, show=False)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"shap_summary_{tag}.png", dpi=150); plt.close()

    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(REPORTS_DIR / f"shap_importance_{tag}.csv", index=False)
    log.info("Fitur teratas:\n%s", imp.head(10).to_string(index=False))

    if args.model == "tabnet":     # feature importance bawaan TabNet
        fi = p.model.feature_importances_
        order = list(p.pre.num_cols) + list(p.pre.cat_cols)
        out = pd.DataFrame({"feature": order, "tabnet_importance": fi}) \
            .sort_values("tabnet_importance", ascending=False)
        out.to_csv(REPORTS_DIR / f"tabnet_importance_{tag}.csv", index=False)
        log.info("Importance TabNet disimpan.")
    log.info("Selesai. Gambar ada di %s", FIGURES_DIR)


if __name__ == "__main__":
    main()
