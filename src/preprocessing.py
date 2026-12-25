"""Cleaning, fitur turunan, split berbasis waktu, dan Preprocessor.

Jalankan:  python -m src.preprocessing
"""
import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (DATA_PROCESSED, DATA_RAW, EXCLUDED_COLUMNS, REQUIRED_COLUMNS,
                        TARGET, TRAIN_END, VAL_END)
from src.logger import get_logger

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
MONTH_NAMES = {v: k for k, v in MONTHS.items()}


# --------------------------------------------------------------------------- data
def load_data(path=DATA_RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan di CSV: {missing}")
    return df


def read_processed(name: str) -> pd.DataFrame:
    """Baca train/val/test.csv. 'None' (agent/company) harus tetap string, bukan NaN."""
    return pd.read_csv(DATA_PROCESSED / f"{name}.csv", keep_default_na=False,
                       dtype={"agent": str, "company": str})


def _id_to_str(v) -> str:
    if pd.isna(v):
        return "None"          # NULL pada agent/company berarti 'tidak berlaku'
    s = str(v)
    return s[:-2] if s.endswith(".0") else s


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_company"] = (df["company"].astype(str) != "None").astype(int)
    return df


def clean(df: pd.DataFrame, log: logging.Logger | None = None) -> pd.DataFrame:
    log = log or logging.getLogger(__name__)
    n0 = len(df)
    df = df.copy()
    df["children"] = df["children"].fillna(0).astype(int)
    for c in ("agent", "company"):
        df[c] = df[c].map(_id_to_str)
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"],
        month=df["arrival_date_month"].map(MONTHS),
        day=df["arrival_date_day_of_month"]))

    no_guest = (df["adults"] + df["children"] + df["babies"]) == 0
    bad_adr = (df["adr"] < 0) | (df["adr"] > 1000)
    log.info("Baris tanpa tamu: %d | adr negatif atau > 1000: %d", no_guest.sum(), bad_adr.sum())
    df = df[~(no_guest | bad_adr)]
    log.info("Baris duplikat (dicatat, TIDAK dihapus): %d", df.drop(columns=["arrival_date"]).duplicated().sum())
    log.info("Cleaning: %d -> %d baris", n0, len(df))
    return add_features(df).reset_index(drop=True)


def split_by_time(df: pd.DataFrame):
    d = df["arrival_date"]
    train = df[d <= pd.Timestamp(TRAIN_END)]
    val = df[(d > pd.Timestamp(TRAIN_END)) & (d <= pd.Timestamp(VAL_END))]
    test = df[d > pd.Timestamp(VAL_END)]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ----------------------------------------------------------------------- web input
_INT_FIELDS = {  # nama: (min, max)
    "lead_time": (0, 800), "stays_in_weekend_nights": (0, 30), "stays_in_week_nights": (0, 50),
    "adults": (0, 10), "children": (0, 10), "babies": (0, 5), "is_repeated_guest": (0, 1),
    "previous_cancellations": (0, 30), "previous_bookings_not_canceled": (0, 80),
    "total_of_special_requests": (0, 5),
}
_STR_FIELDS = ["hotel", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "customer_type", "agent", "company"]


def validate_record(record: dict) -> dict:
    """Validasi input web. Melempar ValueError berisi pesan yang bisa dibaca pengguna."""
    out = {}
    for name, (lo, hi) in _INT_FIELDS.items():
        try:
            v = int(float(record.get(name, 0) or 0))
        except (TypeError, ValueError):
            raise ValueError(f"Nilai '{name}' harus berupa angka.")
        if not lo <= v <= hi:
            raise ValueError(f"Nilai '{name}' harus antara {lo} dan {hi}.")
        out[name] = v
    for name in _STR_FIELDS:
        v = str(record.get(name, "") or "").strip()
        if not v:
            raise ValueError(f"Isi '{name}' terlebih dahulu.")
        out[name] = v
    if out["adults"] + out["children"] + out["babies"] < 1:
        raise ValueError("Minimal harus ada satu tamu.")
    if out["stays_in_weekend_nights"] + out["stays_in_week_nights"] < 1:
        raise ValueError("Minimal harus ada satu malam menginap.")
    try:
        out["arrival_date"] = pd.Timestamp(record.get("arrival_date"))
    except Exception:
        raise ValueError("Tanggal kedatangan tidak valid.")
    if pd.isna(out["arrival_date"]):
        raise ValueError("Tanggal kedatangan tidak valid.")
    for opt in ("arrival_date_week_number", "adr"):
        if record.get(opt) not in (None, ""):
            out[opt] = float(record[opt])
    out["deposit_type"] = str(record.get("deposit_type") or "No Deposit")
    return out


def build_row_frame(record: dict) -> pd.DataFrame:
    """Ubah satu input web menjadi DataFrame berkolom sama dengan data latih."""
    d = validate_record(record)
    date = d["arrival_date"]
    row = {k: d[k] for k in list(_INT_FIELDS) + _STR_FIELDS}
    row.update({
        "arrival_date_month": MONTH_NAMES[date.month],
        "arrival_date_week_number": int(d.get("arrival_date_week_number") or date.isocalendar().week),
        "arrival_date_day_of_month": int(date.day),
        "deposit_type": d["deposit_type"],
        "adr": float(d.get("adr", 0.0)),
    })
    return add_features(pd.DataFrame([row]))


# ------------------------------------------------------------------- preprocessor
class Preprocessor:
    """Di-fit HANYA pada data latih.

    - numerik  : StandardScaler
    - kategori : indeks integer; kategori langka (< min_freq) dan yang belum pernah
                 terlihat dipetakan ke 0 ('Other').
    """

    def __init__(self, num_cols, cat_cols, min_freq: int = 100):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.min_freq = min_freq

    def fit(self, df: pd.DataFrame):
        self.scaler = StandardScaler().fit(df[self.num_cols].to_numpy(dtype=float))
        self.cat_maps = {}
        for c in self.cat_cols:
            counts = df[c].astype(str).value_counts()
            keep = counts[counts >= self.min_freq].index.tolist()
            self.cat_maps[c] = {v: i + 1 for i, v in enumerate(keep)}
        return self

    @property
    def cat_dims(self):
        return [len(self.cat_maps[c]) + 1 for c in self.cat_cols]

    def transform_index(self, df: pd.DataFrame):
        """-> (X_num terskala float32, X_cat indeks int64)."""
        x_num = self.scaler.transform(df[self.num_cols].to_numpy(dtype=float)).astype("float32")
        cols = [df[c].astype(str).map(self.cat_maps[c]).fillna(0).astype("int64").to_numpy()
                for c in self.cat_cols]
        x_cat = np.stack(cols, axis=1) if cols else np.zeros((len(df), 0), dtype="int64")
        return x_num, x_cat

    def to_matrix(self, x_num, x_cat):
        """One-hot dense, untuk XGBoost."""
        parts = [x_num]
        for i, d in enumerate(self.cat_dims):
            oh = np.zeros((len(x_cat), d), dtype="float32")
            oh[np.arange(len(x_cat)), x_cat[:, i]] = 1.0
            parts.append(oh)
        return np.hstack(parts)

    # representasi untuk SHAP: [numerik mentah..., indeks kategori...] -> 1 kolom per fitur asli
    def to_shap(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.num_cols].to_numpy(dtype=float)
        _, x_cat = self.transform_index(df)
        return np.hstack([num, x_cat.astype(float)])

    def from_shap(self, z: np.ndarray):
        z = np.atleast_2d(z)
        n = len(self.num_cols)
        x_num = self.scaler.transform(z[:, :n]).astype("float32")
        x_cat = np.rint(z[:, n:]).astype("int64")
        for i, d in enumerate(self.cat_dims):
            x_cat[:, i] = np.clip(x_cat[:, i], 0, d - 1)
        return x_num, x_cat

    @property
    def feature_names(self):
        return self.num_cols + self.cat_cols

    def decode_cat(self, col: str, idx: int) -> str:
        inv = {v: k for k, v in self.cat_maps[col].items()}
        return inv.get(int(idx), "Other")


# --------------------------------------------------------------------------- main
def main():
    log = get_logger("preprocessing")
    df = load_data()
    log.info("Data mentah: %s baris, %s kolom", *df.shape)
    log.info("Kolom yang tidak dipakai sebagai fitur: %s", EXCLUDED_COLUMNS)
    df = clean(df, log)
    train, val, test = split_by_time(df)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(DATA_PROCESSED / f"{name}.csv", index=False)
        log.info("%-5s | %7d baris | %s sampai %s | tingkat pembatalan %.4f",
                 name, len(part), part["arrival_date"].min().date() if len(part) else "-",
                 part["arrival_date"].max().date() if len(part) else "-",
                 part[TARGET].mean() if len(part) else float("nan"))
        if len(part) == 0:
            log.warning("Split '%s' kosong. Periksa TRAIN_END dan VAL_END di config.py.", name)
    log.info("Selesai. File ada di %s", DATA_PROCESSED)


if __name__ == "__main__":
    main()
