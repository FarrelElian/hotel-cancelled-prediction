"""Aplikasi web Flask (Mode Operator & Mode Analis).
Jalankan dari folder utama proyek:
    python -m app.app
"""
from datetime import date, timedelta
import json
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

import ast, re
from src.config import DATA_PROCESSED, FEATURE_SETS, LOGS_DIR, METRICS_CSV, MODEL_MODULES, MODELS_DIR
from src.predict import Predictor

app = Flask(__name__)
FEATURES = "main"
MODEL_LABELS = {
    "xgb": "XGBoost",
    "fnn": "FNN (Neural Network)",
    "tabnet": "TabNet",
}
MODEL_DESCS = {
    "fnn": "Feed-forward Neural Network dengan layer dense & dropout; kuat di Precision, Accuracy, dan Brier.",
    "tabnet": "Arsitektur attention tabular; menangkap fitur relevan dinamis dengan Recall tinggi di split test.",
    "xgb": "Gradient boosted decision trees; unggul pada PR-AUC dan F1 di split validasi maupun uji.",
}
SETTINGS_FILE = DATA_PROCESSED / "app_settings.json"
BOOKINGS_FILE = DATA_PROCESSED / "operator_bookings.json"
_cache: dict = {}

FEATURE_DESC = {
    "main": "Baseline utama tanpa deposit_type dan adr: jadwal kedatangan, lead time, lama inap, tamu, riwayat, permintaan khusus, segmen, kanal, tipe kamar, tipe pelanggan, agen, dan perusahaan.",
    "plus_adr": "Set fitur main ditambah tarif harian rata-rata per malam (adr).",
    "plus_deposit": "Set fitur main ditambah tipe deposit (deposit_type). Waspadai risiko leakage pada kategori Non Refund.",
    "no_requests": "Ablasi: set fitur main tanpa total_of_special_requests.",
    "no_customer_type": "Ablasi: set fitur main tanpa customer_type.",
    "reduced": "Set fitur main tanpa total_of_special_requests dan customer_type (fitur yang dapat berubah setelah booking).",
}
FEATURE_NOTES = {
    "main": "Baseline direkomendasikan.",
    "plus_adr": "Perubahan PR-AUC sangat kecil dibanding main.",
    "plus_deposit": "PR-AUC naik tajam, tetapi rawan bias/leakage.",
    "no_requests": "Mengukur dampak penghapusan permintaan khusus (#1 SHAP).",
    "no_customer_type": "Mengukur dampak penghapusan tipe pelanggan (#2 SHAP).",
    "reduced": "Performa turun signifikan karena kehilangan 2 fitur SHAP teratas.",
}


def available_models() -> list:
    return [m for m in MODEL_MODULES if (MODELS_DIR / f"{m}_{FEATURES}.joblib").exists()]


def get_predictor(name: str) -> Predictor:
    if name not in available_models():
        raise ValueError(f"Model '{name}' belum dilatih atau tidak tersedia.")
    if name not in _cache:
        _cache[name] = Predictor(name, FEATURES)
    return _cache[name]


def _load_latest_metrics_df() -> pd.DataFrame:
    if not METRICS_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(METRICS_CSV)
    if df.empty:
        return df
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["model", "features", "split", "seed"], keep="last"
    )
    return df


def _default_thresholds_for(model_id: str) -> dict:
    fallback = {"fnn": 36.1, "tabnet": 28.4, "xgb": 25.8}
    med = fallback.get(model_id, 35.0)
    df = _load_latest_metrics_df()
    if not df.empty:
        sub = df[(df["model"] == model_id) & (df["features"] == "main") & (df["seed"] == 42)]
        if not sub.empty and "threshold" in sub.columns:
            val = float(sub.iloc[0]["threshold"]) * 100.0
            if 5.0 <= val <= 85.0:
                med = round(val, 1)
    return {"med": med, "high": 60.0}


def load_settings() -> dict:
    models = available_models() or ["fnn", "tabnet", "xgb"]
    default_model = "fnn" if "fnn" in models else models[0]
    default = {
        "active_model": default_model,
        "thresholds": _default_thresholds_for(default_model),
    }
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if saved.get("active_model") in MODEL_MODULES:
                th = saved.get("thresholds", {})
                med = float(th.get("med", default["thresholds"]["med"]))
                high = float(th.get("high", default["thresholds"]["high"]))
                if 0 < med < high < 100:
                    return {"active_model": saved["active_model"], "thresholds": {"med": round(med, 1), "high": round(high, 1)}}
        except Exception:
            pass
    return default


def save_settings(cfg: dict) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _seed_bookings() -> list:
    today = date.today()
    def d(offset): return (today + timedelta(days=offset)).isoformat()
    return [
        {
            "id": "RSV-1042", "guest_name": "Dewi Sartika", "arrival_date": d(2),
            "lead_time": 118, "stays_in_week_nights": 2, "stays_in_weekend_nights": 1,
            "hotel": "City Hotel", "meal": "BB", "reserved_room_type": "A",
            "adults": 2, "children": 0, "babies": 0, "customer_type": "Transient",
            "total_of_special_requests": 0, "market_segment": "Online TA",
            "distribution_channel": "TA/TO", "agent": "9", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 2, "previous_bookings_not_canceled": 0,
            "base_risk": 82.4, "status": "Belum ditindaklanjuti", "note": "",
        },
        {
            "id": "RSV-1048", "guest_name": "Raka Pratama", "arrival_date": d(3),
            "lead_time": 96, "stays_in_week_nights": 2, "stays_in_weekend_nights": 2,
            "hotel": "City Hotel", "meal": "HB", "reserved_room_type": "D",
            "adults": 3, "children": 0, "babies": 0, "customer_type": "Transient-Party",
            "total_of_special_requests": 0, "market_segment": "Groups",
            "distribution_channel": "TA/TO", "agent": "14", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 1, "previous_bookings_not_canceled": 0,
            "base_risk": 74.8, "status": "Belum ditindaklanjuti", "note": "",
        },
        {
            "id": "RSV-1051", "guest_name": "Siti Rahma", "arrival_date": d(4),
            "lead_time": 84, "stays_in_week_nights": 1, "stays_in_weekend_nights": 1,
            "hotel": "Resort Hotel", "meal": "BB", "reserved_room_type": "E",
            "adults": 2, "children": 1, "babies": 0, "customer_type": "Transient",
            "total_of_special_requests": 0, "market_segment": "Online TA",
            "distribution_channel": "TA/TO", "agent": "240", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 1, "previous_bookings_not_canceled": 1,
            "base_risk": 66.2, "status": "Deposit diminta", "note": "Tautan deposit sudah dikirim.",
        },
        {
            "id": "RSV-1059", "guest_name": "Intan Permata", "arrival_date": d(5),
            "lead_time": 65, "stays_in_week_nights": 3, "stays_in_weekend_nights": 2,
            "hotel": "Resort Hotel", "meal": "HB", "reserved_room_type": "A",
            "adults": 2, "children": 2, "babies": 0, "customer_type": "Transient",
            "total_of_special_requests": 1, "market_segment": "Offline TA/TO",
            "distribution_channel": "TA/TO", "agent": "241", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
            "base_risk": 52.4, "status": "Belum ditindaklanjuti", "note": "",
        },
        {
            "id": "RSV-1062", "guest_name": "Arif Hidayat", "arrival_date": d(6),
            "lead_time": 42, "stays_in_week_nights": 1, "stays_in_weekend_nights": 1,
            "hotel": "City Hotel", "meal": "BB", "reserved_room_type": "A",
            "adults": 1, "children": 0, "babies": 0, "customer_type": "Transient",
            "total_of_special_requests": 1, "market_segment": "Online TA",
            "distribution_channel": "TA/TO", "agent": "9", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 1,
            "base_risk": 43.1, "status": "Pengingat dikirim", "note": "Pengingat otomatis terkirim.",
        },
        {
            "id": "RSV-1071", "guest_name": "Rina Marlina", "arrival_date": d(3),
            "lead_time": 14, "stays_in_week_nights": 1, "stays_in_weekend_nights": 1,
            "hotel": "Resort Hotel", "meal": "BB", "reserved_room_type": "D",
            "adults": 2, "children": 1, "babies": 0, "customer_type": "Transient",
            "total_of_special_requests": 2, "market_segment": "Direct",
            "distribution_channel": "Direct", "agent": "None", "company": "None",
            "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 2,
            "base_risk": 24.5, "status": "Terkonfirmasi hadir", "note": "",
        },
        {
            "id": "RSV-1074", "guest_name": "Hendra Gunawan", "arrival_date": d(7),
            "lead_time": 9, "stays_in_week_nights": 3, "stays_in_weekend_nights": 0,
            "hotel": "City Hotel", "meal": "BB", "reserved_room_type": "A",
            "adults": 1, "children": 0, "babies": 0, "customer_type": "Contract",
            "total_of_special_requests": 1, "market_segment": "Corporate",
            "distribution_channel": "Corporate", "agent": "None", "company": "40",
            "is_repeated_guest": 1, "previous_cancellations": 0, "previous_bookings_not_canceled": 5,
            "base_risk": 14.2, "status": "Belum ditindaklanjuti", "note": "",
        },
    ]


def load_bookings() -> list:
    if BOOKINGS_FILE.exists():
        try:
            data = json.loads(BOOKINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return _seed_bookings()


def save_bookings(items: list) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    BOOKINGS_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def _payload():
    data = request.get_json(silent=True) or {}
    return data.get("model", load_settings()["active_model"]), data.get("record", {})


@app.get("/")
def index():
    return render_template("index.html", active="operator", settings=load_settings())


@app.get("/compare")
def compare():
    return render_template("compare.html", active="analyst", settings=load_settings())


@app.get("/api/options")
def api_options():
    models = available_models()
    if not models:
        return jsonify(error="Belum ada model. Jalankan python -m src.train terlebih dahulu."), 503
    return jsonify(
        models=[{"id": m, "label": MODEL_LABELS[m], "desc": MODEL_DESCS.get(m, "")} for m in models],
        options=get_predictor(models[0]).options(),
        settings=load_settings(),
    )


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


@app.get("/api/settings")
def api_get_settings():
    presets = {m: _default_thresholds_for(m) for m in MODEL_MODULES}
    return jsonify(
        settings=load_settings(),
        presets=presets,
        models=[{"id": m, "label": MODEL_LABELS[m], "desc": MODEL_DESCS.get(m, "")} for m in MODEL_MODULES],
    )


@app.post("/api/settings")
def api_save_settings():
    data = request.get_json(silent=True) or {}
    model = data.get("active_model", "fnn")
    th = data.get("thresholds") or {}
    try:
        med = float(th.get("med"))
        high = float(th.get("high"))
    except (TypeError, ValueError):
        return jsonify(error="Batas risiko harus berupa angka."), 400
    if model not in MODEL_MODULES:
        return jsonify(error="Model tidak dikenali."), 400
    if not (0 < med < high < 100):
        return jsonify(error="Pastikan 0 < batas Sedang < batas Tinggi < 100."), 400
    cfg = {"active_model": model, "thresholds": {"med": round(med, 1), "high": round(high, 1)}}
    save_settings(cfg)
    return jsonify(ok=True, settings=cfg)


@app.get("/api/bookings")
def api_bookings():
    return jsonify(bookings=load_bookings(), settings=load_settings())


@app.post("/api/bookings")
def api_add_booking():
    data = request.get_json(silent=True) or {}
    items = load_bookings()
    next_id = f"RSV-{1080 + len(items)}"
    booking = {
        "id": next_id,
        "guest_name": (data.get("guest_name") or f"Tamu Baru #{1080 + len(items)}").strip(),
        "arrival_date": data.get("arrival_date", date.today().isoformat()),
        "lead_time": int(data.get("lead_time", 0) or 0),
        "stays_in_week_nights": int(data.get("stays_in_week_nights", 1) or 0),
        "stays_in_weekend_nights": int(data.get("stays_in_weekend_nights", 0) or 0),
        "hotel": data.get("hotel", "City Hotel"),
        "meal": data.get("meal", "BB"),
        "reserved_room_type": data.get("reserved_room_type", "A"),
        "adults": int(data.get("adults", 2) or 1),
        "children": int(data.get("children", 0) or 0),
        "babies": int(data.get("babies", 0) or 0),
        "customer_type": data.get("customer_type", "Transient"),
        "total_of_special_requests": int(data.get("total_of_special_requests", 0) or 0),
        "market_segment": data.get("market_segment", "Online TA"),
        "distribution_channel": data.get("distribution_channel", "TA/TO"),
        "agent": str(data.get("agent", "None")),
        "company": str(data.get("company", "None")),
        "is_repeated_guest": int(data.get("is_repeated_guest", 0) or 0),
        "previous_cancellations": int(data.get("previous_cancellations", 0) or 0),
        "previous_bookings_not_canceled": int(data.get("previous_bookings_not_canceled", 0) or 0),
        "base_risk": float(data.get("base_risk", 50.0)),
        "status": "Belum ditindaklanjuti",
        "note": "",
    }
    items.insert(0, booking)
    save_bookings(items)
    return jsonify(ok=True, booking=booking), 201


@app.post("/api/bookings/<booking_id>/followup")
def api_followup(booking_id: str):
    data = request.get_json(silent=True) or {}
    items = load_bookings()
    for b in items:
        if b["id"] == booking_id:
            b["status"] = data.get("status", b["status"])
            b["note"] = (data.get("note") or "").strip()
            save_bookings(items)
            return jsonify(ok=True, booking=b)
    return jsonify(error="Reservasi tidak ditemukan."), 404


@app.get("/api/metrics")
def api_metrics():
    df = _load_latest_metrics_df()
    if df.empty:
        return jsonify(models={}, features=[], note="Belum ada reports/metrics.csv.")
    cols = ["pr_auc", "f1", "recall", "precision", "accuracy", "brier"]
    result_models = {"val": [], "test": []}
    for split in ["val", "test"]:
        for m in ["fnn", "tabnet", "xgb"]:
            sub = df[(df["split"] == split) & (df["features"] == "main") & (df["model"] == m)]
            if sub.empty:
                continue
            row = {"id": m, "label": MODEL_LABELS.get(m, m)}
            for c in cols:
                row[c] = round(float(sub[c].mean()), 4)
            result_models[split].append(row)

    feat_rows = []
    for fkey in ["main", "plus_adr", "plus_deposit", "no_requests", "no_customer_type", "reduced"]:
        if fkey not in FEATURE_SETS:
            continue
        num_c, cat_c = FEATURE_SETS[fkey]
        per_model = {}
        for m in ["fnn", "tabnet", "xgb"]:
            sub = df[(df["split"] == "val") & (df["features"] == fkey) & (df["model"] == m)]
            if not sub.empty:
                per_model[m] = {
                    "pr_auc": round(float(sub["pr_auc"].mean()), 4),
                    "f1": round(float(sub["f1"].mean()), 4),
                    "brier": round(float(sub["brier"].mean()), 4),
                }
        feat_rows.append({
            "id": fkey,
            "count": len(num_c) + len(cat_c),
            "desc": FEATURE_DESC.get(fkey, ""),
            "note": FEATURE_NOTES.get(fkey, ""),
            "metrics": per_model,
        })

    return jsonify(models=result_models, features=feat_rows, note=None)




@app.get("/api/tuning")
def api_tuning():
    """Membaca riwayat 10 trial random search terbaru dari folder logs/."""
    pat = re.compile(r"Trial (\d+)/(\d+) \| val_pr_auc=([0-9.]+) \| ([0-9.]+)s \| (\{.*\})")
    out = {}
    for m_id, label in [("fnn", "FNN"), ("tabnet", "TabNet"), ("xgb", "XGBoost")]:
        matches = sorted(LOGS_DIR.glob(f"*_train_{m_id}_main.log"))
        trials = []
        if matches:
            for line in matches[-1].read_text(encoding="utf-8", errors="ignore").splitlines():
                hit = pat.search(line)
                if hit:
                    params = ast.literal_eval(hit.group(5))
                    clean = {k: (round(v, 5) if isinstance(v, float) and abs(v) < 0.01 else round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}
                    trials.append({"trial": int(hit.group(1)), "val_pr_auc": float(hit.group(3)), "seconds": float(hit.group(4)), "params": clean})
        out[label] = trials
    return jsonify(tuning=out)



@app.get("/api/shap")
def api_shap():
    """Membaca tabel mean(|SHAP|) dari reports/shap_importance_*_main.csv."""
    from src.config import REPORTS_DIR
    out = {}
    for m_id, label in [("fnn", "FNN"), ("tabnet", "TabNet"), ("xgb", "XGBoost")]:
        csv_path = REPORTS_DIR / f"shap_importance_{m_id}_main.csv"
        rows = []
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for _, r in df.head(15).iterrows():
                rows.append({"feature": str(r["feature"]), "mean_abs_shap": round(float(r["mean_abs_shap"]), 5)})
        out[label] = rows
    return jsonify(shap=out)


@app.get("/api/shap-figure/<kind>/<model_id>")
def api_shap_figure(kind: str, model_id: str):
    """Menyajikan gambar plot SHAP (bar / summary) dari reports/figures/."""
    from src.config import FIGURES_DIR
    if kind not in {"bar", "summary"} or model_id not in {"fnn", "tabnet", "xgb"}:
        return jsonify(error="Parameter gambar SHAP tidak valid."), 400
    filename = f"shap_{kind}_{model_id}_main.png"
    if not (FIGURES_DIR / filename).exists():
        return jsonify(error="Gambar SHAP belum tersedia."), 404
    return send_from_directory(FIGURES_DIR, filename)


@app.get("/health")
def health():
    return jsonify(status="ok", models=available_models())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
