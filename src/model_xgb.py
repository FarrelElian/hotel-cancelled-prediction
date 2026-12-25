"""XGBoost (baseline, bukan Deep Learning)."""
import numpy as np
from xgboost import XGBClassifier


def sample_params(rng) -> dict:
    return {
        "max_depth": int(rng.integers(3, 10)),
        "learning_rate": float(10 ** rng.uniform(-2, -0.7)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "min_child_weight": int(rng.integers(1, 10)),
        "reg_lambda": float(10 ** rng.uniform(-1, 1.5)),
    }


def fit(params, pre, tr, va, seed, class_weight, quick, log):
    xtr, ytr = pre.to_matrix(tr[0], tr[1]), tr[2]
    xva, yva = pre.to_matrix(va[0], va[1]), va[2]
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1)) if class_weight else 1.0
    model = XGBClassifier(
        n_estimators=60 if quick else 1500, early_stopping_rounds=10 if quick else 50,
        eval_metric="aucpr", tree_method="hist", random_state=seed, n_jobs=-1,
        scale_pos_weight=spw, **params)
    model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    log.info("XGB best_iteration=%s best_val_aucpr=%.4f", model.best_iteration,
             model.best_score)
    return model


def predict_proba(model, pre, x_num, x_cat) -> np.ndarray:
    return model.predict_proba(pre.to_matrix(x_num, x_cat))[:, 1]


def save(model, prefix: str):
    model.save_model(prefix + ".json")


def load(prefix: str, pre):
    model = XGBClassifier()
    model.load_model(prefix + ".json")
    return model
