"""Satu jalur prediksi untuk notebook, evaluasi, dan Flask."""
import importlib

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_LABELS, MODEL_MODULES, MODELS_DIR
from src.preprocessing import build_row_frame


class Predictor:
    def __init__(self, model: str = "xgb", features: str = "main", seed: int | None = None):
        self.name, self.features = model, features
        self.prefix = str(MODELS_DIR / f"{model}_{features}")
        self.bundle = joblib.load(self.prefix + ".joblib")
        self.pre = self.bundle["pre"]
        self.mod = importlib.import_module(MODEL_MODULES[model])
        self.seed = seed if seed is not None else self.bundle["best_seed"]
        self.model = self.mod.load(f"{self.prefix}_seed{self.seed}", self.pre)
        self._explainer = None

    @property
    def threshold(self) -> float:
        return float(self.bundle["thresholds"][self.seed])

    # ---- batch
    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        x_num, x_cat = self.pre.transform_index(df)
        return self.mod.predict_proba(self.model, self.pre, x_num, x_cat)

    def _proba_shap(self, z: np.ndarray) -> np.ndarray:
        x_num, x_cat = self.pre.from_shap(z)
        return self.mod.predict_proba(self.model, self.pre, x_num, x_cat)

    # ---- satu reservasi (dipakai web)
    def predict_one(self, record: dict) -> dict:
        p = float(self.predict_proba_df(build_row_frame(record))[0])
        thr = self.threshold
        level = "tinggi" if p >= thr else ("sedang" if p >= 0.6 * thr else "rendah")
        return {"probability": p, "threshold": thr, "predicted_cancel": bool(p >= thr),
                "risk_level": level, "model": self.name}

    def explain_one(self, record: dict, nsamples: int = 200, top: int = 8) -> list:
        df = build_row_frame(record)
        z = self.pre.to_shap(df)
        if self._explainer is None:
            self._explainer = shap.KernelExplainer(self._proba_shap, self.bundle["background"])
        sv = np.asarray(self._explainer.shap_values(z, nsamples=nsamples, silent=True))
        sv = sv.reshape(sv.shape[0], -1)[0]
        names = self.pre.feature_names
        n_num = len(self.pre.num_cols)
        rows = []
        for i, (name, val) in enumerate(zip(names, sv)):
            if i < n_num:
                shown = df[name].iloc[0]
                shown = shown.item() if hasattr(shown, "item") else shown
            else:
                shown = str(df[name].iloc[0])
            rows.append({"feature": name, "label": FEATURE_LABELS.get(name, name),
                         "value": shown, "shap": float(val)})
        rows.sort(key=lambda r: abs(r["shap"]), reverse=True)
        return rows[:top]

    def options(self) -> dict:
        """Pilihan kategori yang dikenal model (dari data latih)."""
        return {c: ["None"] + [k for k in m if k != "None"] if c in ("agent", "company") else list(m)
                for c, m in self.pre.cat_maps.items()}
