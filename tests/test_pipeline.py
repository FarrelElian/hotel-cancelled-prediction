"""Tes dasar. Jalankan:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.config import (DATA_PROCESSED, EXCLUDED_COLUMNS, FEATURE_SETS, LEAK_COLUMNS,
                        MODELS_DIR, TARGET)
from src.preprocessing import Preprocessor, build_row_frame, read_processed, split_by_time


def test_feature_sets_never_use_excluded_columns():
    for name, (num, cat) in FEATURE_SETS.items():
        used = set(num) | set(cat)
        assert not used & set(EXCLUDED_COLUMNS), f"{name} memakai kolom terlarang"
        assert not used & set(LEAK_COLUMNS)
        assert TARGET not in used


def test_main_feature_set_excludes_deposit_and_adr():
    num, cat = FEATURE_SETS["main"]
    assert "deposit_type" not in cat and "adr" not in num


def test_split_by_time_has_no_overlap():
    dates = pd.date_range("2015-07-01", "2017-08-31", freq="7D")
    df = pd.DataFrame({"arrival_date": dates, "x": range(len(dates))})
    tr, va, te = split_by_time(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr["arrival_date"].max() < va["arrival_date"].min()
    assert va["arrival_date"].max() < te["arrival_date"].min()


def test_shap_representation_roundtrip():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10, 20, 30, 40],
                       "c": ["x", "y", "x", "z"]})
    pre = Preprocessor(["a", "b"], ["c"], min_freq=1).fit(df)
    xn, xc = pre.transform_index(df)
    xn2, xc2 = pre.from_shap(pre.to_shap(df))
    assert np.allclose(xn, xn2, atol=1e-5)
    assert (xc == xc2).all()
    assert pre.to_matrix(xn, xc).shape == (4, 2 + pre.cat_dims[0])


def test_unseen_category_maps_to_other():
    df = pd.DataFrame({"a": [1.0, 2.0], "c": ["x", "x"]})
    pre = Preprocessor(["a"], ["c"], min_freq=1).fit(df)
    _, xc = pre.transform_index(pd.DataFrame({"a": [1.0], "c": ["baru"]}))
    assert xc[0, 0] == 0


def test_invalid_record_raises_readable_error():
    with pytest.raises(ValueError):
        build_row_frame({"hotel": "City Hotel"})


@pytest.mark.skipif(not (MODELS_DIR / "xgb_main.joblib").exists()
                    or not (DATA_PROCESSED / "test.csv").exists(),
                    reason="model atau data olahan belum ada")
def test_web_path_matches_batch_path():
    """Prediksi lewat jalur web harus sama dengan jalur batch (notebook/evaluasi)."""
    from src.predict import Predictor
    p = Predictor("xgb", "main")
    df = read_processed("test").head(5)
    batch = p.predict_proba_df(df)
    for i, row in df.iterrows():
        rec = {k: row[k] for k in ["hotel", "lead_time", "stays_in_weekend_nights",
                                   "stays_in_week_nights", "adults", "children", "babies", "meal",
                                   "market_segment", "distribution_channel", "customer_type",
                                   "reserved_room_type", "agent", "company", "is_repeated_guest",
                                   "previous_cancellations", "previous_bookings_not_canceled",
                                   "total_of_special_requests", "arrival_date_week_number"]}
        rec["arrival_date"] = str(row["arrival_date"])[:10]
        assert p.predict_one(rec)["probability"] == pytest.approx(batch[i], abs=1e-6)
