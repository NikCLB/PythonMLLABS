import argparse
from pathlib import Path

import joblib
import numpy as np

from .base import array, config, folder, mlflow, pd, run, save, sha
from .generator import generate as simulate
from .models import fit_dl, fit_ml, fit_validator
from .train import evaluate as score


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--source", choices=("real", "synthetic"), default="real")
    a = parser.parse_args()
    return config(a.config), a.source


def source_data(c, source):
    if source == "real":
        return c
    work = Path("runtime/synthetic")
    work.mkdir(exist_ok=True, parents=True)
    for i, split in enumerate(["train", "val"]):
        frame = simulate(
            c.model_copy(
                update={"seed": c.seed + i, "size": c.size if i == 0 else 256}
            ),
            validation=split == "val",
        )
        frame.to_csv(work / (split + ".csv"), index=False)
    training = pd.read_csv(work / "train.csv")
    validation = pd.read_csv(work / "val.csv")
    overlap = len(training.merge(validation, on=list(training.columns[:-1])))
    assert overlap == 0
    save(
        folder(8) / "synthetic_split.json",
        {
            "train": len(training),
            "val": len(validation),
            "overlap": overlap,
            "seed": c.seed,
        },
    )
    (work / "test.csv").write_bytes((c.path / "test.csv").read_bytes())
    return c.model_copy(update={"path": work})


def fit(n, c, source):
    import torch

    path = Path("runtime") / source
    path.mkdir(exist_ok=True, parents=True)
    mode = "full" if c.loader == "full" else "chunk"
    model = {2: fit_ml, 3: fit_dl, 4: fit_validator}[n](c, mode)
    if n == 2:
        joblib.dump(model, path / "ml_model.joblib")
    elif n == 3:
        torch.save(model, path / "dl_model.pt")
    else:
        np.savez(path / "validator_params.npz", **model)
    return model


def train(n):
    c, source = options()
    c = source_data(c, source)
    with run(8, f"{source}-train-{n}", c):
        fit(n, c, source)
        print("Saved", source, n)


def train_ml():
    train(2)


def train_dl():
    train(3)


def train_validator():
    train(4)


def generate():
    c, source = options()
    with run(8, source + "-generate", c):
        frame = (
            simulate(c) if source == "synthetic" else pd.read_csv(c.path / "train.csv")
        )
        path = Path("runtime") / (source + ".csv")
        path.parent.mkdir(exist_ok=True)
        frame.to_csv(path, index=False)
        print(path, len(frame), sha(path))


def experiment(c, source):
    import time

    c = source_data(c, source)
    rows = []
    with run(8, "e2e-" + source, c) as r:
        test = array(c, "test")
        for n in [2, 3, 4]:
            t = time.perf_counter()
            m = fit(n, c, source)
            if n == 2:
                ml = m
            values, pred = score(n, c, m, test, ml)
            elapsed = time.perf_counter() - t
            mlflow.log_metrics({f"lab{n}_{k}": float(v) for k, v in values.items()})
            rows.append(
                dict(
                    source=source,
                    model=["ML", "DL", "validator"][n - 2],
                    seconds=elapsed,
                    count=len(test),
                    positive=int((pred >= 0.5).sum()),
                    run=r.info.run_id,
                    **values,
                )
            )
        save(folder(8) / (source + ".json"), rows)
    return rows


def evaluate():
    c, source = options()
    print(experiment(c, source))


def serve():
    import uvicorn

    from .service import build

    c, source = options()
    uvicorn.run(build(c, Path("runtime") / source), host="127.0.0.1", port=8133)


def monitor():
    from . import monitor as monitoring

    c, source = options()
    monitoring.profile = {"source": source, "psi": c.psi, "csi": c.csi}
    monitoring.serve()


def compare():
    rows = []
    for source in ["real", "synthetic"]:
        first = experiment(config(), source)
        second = experiment(config(), source)
        for a, b in zip(first, second):
            assert all(a[k] == b[k] for k in a if k not in ("seconds", "run"))
        rows.extend(first + second)
    pd.DataFrame(rows).to_csv(folder(8) / "comparison.csv", index=False)


if __name__ == "__main__":
    compare()
