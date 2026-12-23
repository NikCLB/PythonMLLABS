import copy

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import array, chunks


def scaler(c, mode):
    s = StandardScaler()
    counts = np.zeros(2)
    for a in chunks(c, "train", mode):
        s.partial_fit(a[:, :-1])
        counts += np.bincount(a[:, -1].astype(int), minlength=2)
    return s, counts.sum() / (2 * counts)


def fit_ml(c, mode):
    s, w = scaler(c, mode)
    v = array(c, "val")
    options = []
    for alpha in c.alpha:
        clf = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            random_state=c.seed,
            shuffle=False,
            learning_rate="constant",
            eta0=0.01,
        )
        for _ in range(12):
            for a in chunks(c, "train", mode):
                y = a[:, -1].astype(int)
                clf.partial_fit(
                    s.transform(a[:, :-1]), y, classes=[0, 1], sample_weight=w[y]
                )
        pipe = make_pipeline(s, clf)
        options.append(
            (
                average_precision_score(v[:, -1], pipe.predict_proba(v[:, :-1])[:, 1]),
                pipe,
            )
        )
    return max(options, key=lambda item: item[0])[1]


def network(c):
    from torch import nn

    a, b = c.hidden
    return nn.Sequential(
        nn.Linear(30, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 2)
    )


def fit_dl(c, mode, fixed=True):
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = c.seed if fixed else torch.seed()
    torch.manual_seed(seed)
    s, w = scaler(c, mode)

    class Stream(IterableDataset):
        def __iter__(self):
            for a in chunks(c, "train", mode):
                yield from zip(
                    torch.tensor(s.transform(a[:, :-1]), dtype=torch.float32),
                    torch.tensor(a[:, -1], dtype=torch.long),
                )

    loader = DataLoader(Stream(), batch_size=c.batch)
    model = network(c)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    loss = torch.nn.CrossEntropyLoss(weight=torch.Tensor(w))
    v = array(c, "val")
    vx = torch.Tensor(s.transform(v[:, :-1]))
    vy = torch.LongTensor(v[:, -1])
    best = float("inf")
    history = []
    for epoch in range(c.epochs):
        model.train()
        losses = []
        for x, y in loader:
            opt.zero_grad()
            l = loss(model(x), y)
            l.backward()
            opt.step()
            losses.append(l.item())
        model.eval()
        with torch.no_grad():
            out = model(vx)
            score = loss(out, vy).item()
            history.append(
                [
                    epoch + 1,
                    np.mean(losses),
                    score,
                    (out.argmax(1) == vy).float().mean().item(),
                ]
            )
        if score < best:
            best = score
            state = copy.deepcopy(model.state_dict())
            stop = epoch + c.patience
        elif epoch >= stop:
            break
    return {
        "state": state,
        "mean": s.mean_.tolist(),
        "scale": s.scale_.tolist(),
        "history": np.array(history).tolist(),
        "seed": seed,
    }


def predict_dl(c, m, x, device="cpu"):
    import torch

    model = network(c)
    model.load_state_dict(m["state"])
    model.to(device).eval()
    with torch.no_grad():
        t = torch.Tensor((x - m["mean"]) / m["scale"]).to(device)
        return model(t).softmax(1)[:, 1].cpu().numpy()


def fit_validator(c, mode):
    s, _ = scaler(c, mode)
    return {
        "mean": s.mean_,
        "scale": s.scale_,
        "limit": c.limit,
        "confidence": c.confidence,
    }


def reject(m, x, prob):
    dist = np.sqrt(np.mean(((x - m["mean"]) / m["scale"]) ** 2, axis=1))
    score = np.maximum(dist / m["limit"], m["confidence"] / np.maximum(prob, 1 - prob))
    return score > 1, score


def load_ml(p):
    return joblib.load(p)
