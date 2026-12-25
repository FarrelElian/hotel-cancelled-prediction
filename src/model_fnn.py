"""Feedforward Neural Network (PyTorch) dengan entity embedding untuk kolom kategori."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    def __init__(self, n_num, cat_dims, hidden, dropout):
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(d, min(16, max(2, (d + 1) // 2))) for d in cat_dims])
        in_dim = n_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num, x_cat):
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat(parts, dim=1)).squeeze(1)


def sample_params(rng) -> dict:
    hidden_options = [[256, 128, 64], [128, 64], [512, 256, 128]]
    return {
        "hidden": hidden_options[int(rng.integers(0, len(hidden_options)))],
        "dropout": float(rng.uniform(0.1, 0.5)),
        "lr": float(10 ** rng.uniform(-3.7, -2.5)),
        "weight_decay": float(10 ** rng.uniform(-6, -3)),
        "batch_size": int(rng.choice([256, 512, 1024])),
    }


@torch.no_grad()
def _predict(model, x_num, x_cat, batch=8192):
    model.eval()
    out = []
    for i in range(0, len(x_num), batch):
        xn = torch.as_tensor(x_num[i:i + batch], dtype=torch.float32, device=DEVICE)
        xc = torch.as_tensor(x_cat[i:i + batch], dtype=torch.long, device=DEVICE)
        out.append(torch.sigmoid(model(xn, xc)).cpu().numpy())
    return np.concatenate(out)


def fit(params, pre, tr, va, seed, class_weight, quick, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xn_tr, xc_tr, ytr = tr
    xn_va, xc_va, yva = va
    model = Net(xn_tr.shape[1], pre.cat_dims, params["hidden"], params["dropout"]).to(DEVICE)
    model.meta = {"n_num": int(xn_tr.shape[1]), "cat_dims": [int(d) for d in pre.cat_dims],
                  "hidden": [int(h) for h in params["hidden"]], "dropout": float(params["dropout"])}
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    pos_weight = None
    if class_weight:
        pos_weight = torch.tensor([float((ytr == 0).sum() / max((ytr == 1).sum(), 1))], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    t_xn = torch.as_tensor(xn_tr, dtype=torch.float32, device=DEVICE)
    t_xc = torch.as_tensor(xc_tr, dtype=torch.long, device=DEVICE)
    t_y = torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)
    n, bs = len(t_y), params["batch_size"]
    max_epochs, patience = (3, 3) if quick else (60, 6)
    best_score, best_state, bad = -1.0, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:            # BatchNorm butuh minimal 2 sampel
                continue
            opt.zero_grad()
            loss = loss_fn(model(t_xn[idx], t_xc[idx]), t_y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        score = average_precision_score(yva, _predict(model, xn_va, xc_va))
        log.info("FNN epoch %02d | train_loss=%.4f | val_pr_auc=%.4f", epoch, total / n, score)
        if score > best_score:
            best_score, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log.info("FNN early stopping di epoch %d", epoch)
                break
    model.load_state_dict(best_state)
    return model


def predict_proba(model, pre, x_num, x_cat) -> np.ndarray:
    return _predict(model, x_num, x_cat)


def save(model, prefix: str):
    torch.save({"state": model.state_dict(), "meta": model.meta}, prefix + ".pt")


def load(prefix: str, pre):
    ckpt = torch.load(prefix + ".pt", map_location=DEVICE, weights_only=True)
    m = ckpt["meta"]
    model = Net(m["n_num"], m["cat_dims"], m["hidden"], m["dropout"]).to(DEVICE)
    model.load_state_dict(ckpt["state"])
    model.meta = m
    model.eval()
    return model
