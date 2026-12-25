"""Aplikasi web Flask.  Jalankan:  python -m app.app   (dari folder utama proyek)"""
import os

import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.config import METRICS_CSV, MODEL_MODULES, MODELS_DIR
from src.predict import Predictor

app = Flask(__name__)
FEATURES = "main"          # web hanya memakai model utama (tanpa deposit_type dan adr)
MODEL_LABELS = {"xgb": "XGBoost (baseline)", "fnn": "Feedforward Neural Network", "tabnet": "TabNet"}
_cache: dict = {}


def available_models() -> list:
    return [m for m in MODEL_MODULES if (MODELS_DIR / f"{m}_{FEATURES}.joblib").exists()]


def get_predictor(name: str) -> Predictor:
    if name not in available_models():
        raise ValueError(f"Model '{name}' belum dilatih atau tidak tersedia.")
    if name not in _cache:
        _cache[name] = Predictor(name, FEATURES)
    return _cache[name]


def _payload():
    data = request.get_json(silent=True) or {}
    return data.get("model", "xgb"), data.get("record", {})


@app.get("/")
def index():
    return render_template("index.html", active="predict")


@app.get("/api/options")
def api_options():
    models = available_models()
    if not models:
        return jsonify(error="Belum ada model. Jalankan python -m src.train terlebih dahulu."), 503
    return jsonify(models=[{"id": m, "label": MODEL_LABELS[m]} for m in models],
                   options=get_predictor(models[0]).options())


@app.post("/api/predict")
def api_predict():
    try:
        name, record = _payload()
        return jsonify(get_predictor(name).predict_one(record))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/explain")
def api_explain():
    try:
        name, record = _payload()
        return jsonify(drivers=get_predictor(name).explain_one(record))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.get("/compare")
def compare():
    rows, note = [], None
    if METRICS_CSV.exists():
        df = pd.read_csv(METRICS_CSV)
        cols = ["pr_auc", "f1", "recall", "precision", "accuracy", "brier"]
        g = df.groupby(["split", "features", "model"])[cols].agg(["mean", "std"]).reset_index()
        for _, r in g.iterrows():
            row = {"split": r[("split", "")], "features": r[("features", "")],
                   "model": MODEL_LABELS.get(r[("model", "")], r[("model", "")]), "n": None}
            for c in cols:
                m, s = r[(c, "mean")], r[(c, "std")]
                row[c] = f"{m:.3f}" + (f" ± {s:.3f}" if pd.notna(s) and s > 0 else "")
            rows.append(row)
        rows.sort(key=lambda r: (r["split"] != "test", r["split"], r["features"], r["model"]))
        if not any(r["split"] == "test" for r in rows):
            note = "Belum ada hasil pada data uji. Angka di bawah berasal dari data validasi."
    else:
        note = "Belum ada hasil evaluasi. Jalankan python -m src.evaluate terlebih dahulu."
    return render_template("compare.html", rows=rows, note=note, active="compare")


@app.get("/health")
def health():
    return jsonify(status="ok", models=available_models())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
