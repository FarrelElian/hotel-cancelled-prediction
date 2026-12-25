"""TabNet (pytorch-tabnet). Kolom kategori dikirim sebagai indeks integer."""
import numpy as np
import torch
from pytorch_tabnet.metrics import Metric
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import average_precision_score


class PRAUC(Metric):
    def __init__(self):
        self._name = "prauc"
        self._maximize = True

    def __call__(self, y_true, y_score):
        return float(average_precision_score(y_true, y_score[:, 1]))


def _stack(x_num, x_cat):
    return np.hstack([x_num, x_cat.astype(np.float32)]).astype(np.float32)


def sample_params(rng) -> dict:
    return {
        "n_d": int(rng.choice([8, 16, 32])),
        "n_steps": int(rng.integers(3, 7)),
        "gamma": float(rng.uniform(1.0, 1.8)),
        "lambda_sparse": float(10 ** rng.uniform(-5, -3)),
        "lr": float(10 ** rng.uniform(-2.5, -1.5)),
    }


def fit(params, pre, tr, va, seed, class_weight, quick, log):
    xn_tr, xc_tr, ytr = tr
    xn_va, xc_va, yva = va
    n_num = xn_tr.shape[1]
    cat_dims = pre.cat_dims
    clf = TabNetClassifier(
        n_d=params["n_d"], n_a=params["n_d"], n_steps=params["n_steps"],
        gamma=params["gamma"], lambda_sparse=params["lambda_sparse"],
        cat_idxs=list(range(n_num, n_num + len(cat_dims))), cat_dims=cat_dims,
        cat_emb_dim=[min(8, max(2, (d + 1) // 2)) for d in cat_dims],
        optimizer_fn=torch.optim.Adam, optimizer_params={"lr": params["lr"]},
        seed=seed, verbose=0)
    loss_fn = None
    if class_weight:
        ratio = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, ratio], dtype=torch.float32).to(clf.device))
    clf.fit(
        X_train=_stack(xn_tr, xc_tr), y_train=ytr,
        eval_set=[(_stack(xn_va, xc_va), yva)], eval_name=["val"], eval_metric=[PRAUC],
        max_epochs=3 if quick else 100, patience=3 if quick else 10,
        batch_size=1024, virtual_batch_size=128, num_workers=0, drop_last=False,
        loss_fn=loss_fn)
    for i, v in enumerate(clf.history["val_prauc"], start=1):
        log.info("TabNet epoch %02d | val_pr_auc=%.4f", i, v)
    return clf


def predict_proba(model, pre, x_num, x_cat) -> np.ndarray:
    return model.predict_proba(_stack(x_num, x_cat))[:, 1]


def save(model, prefix: str):
    model.save_model(prefix)          # menghasilkan prefix + ".zip"


def load(prefix: str, pre):
    clf = TabNetClassifier()
    clf.load_model(prefix + ".zip")
    return clf
