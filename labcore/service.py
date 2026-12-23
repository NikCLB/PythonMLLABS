import functools
import operator
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from joblib.externals.loky.process_executor import TerminatedWorkerError
from pydantic import BaseModel, ConfigDict, Field

from .base import config, folder, save, sha
from .models import network, reject
from .worker import prepare


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    x: list[Annotated[float, Field(ge=0, le=100000, allow_inf_nan=False)]] = Field(
        min_length=30, max_length=30
    )


class Output(BaseModel):
    version: str
    probability: float
    rejected: bool


class Batch(BaseModel):
    rows: list[Input] = Field(min_length=1, max_length=4096)
    workers: int = Field(gt=0, le=os.cpu_count() or 1)


class Switch(BaseModel):
    version: Literal["ml", "dl"]
    reason: str = Field(min_length=1)
    workers: int = Field(default=1, ge=1, le=os.cpu_count() or 1)


def build(c, root=None, drill=False):
    import torch

    torch.set_num_threads(1)
    app = FastAPI()
    lock = threading.RLock()
    paths = {"ml": folder(2) / "ml_model.joblib", "dl": folder(3) / "dl_model.pt"}
    if root is not None:
        paths = {k: root / v.name for k, v in paths.items()}
    registry = {}
    for v, path in paths.items():
        metrics = pd.read_csv(
            folder(2 if v == "ml" else 3) / (v + "_metrics.csv")
        ).query("mode=='full'")
        registry[v] = {
            "path": path.as_posix(),
            "sha256": sha(path),
            "metrics": dict(zip(metrics.metric, metrics.value)),
            "status": "рабочая" if v == "ml" else "пробная",
        }
    history = []
    params = dict(np.load((root or folder(4)) / "validator_params.npz"))
    ml = joblib.load(paths["ml"])
    weights = torch.load(paths["dl"], map_location="cpu", weights_only=True)
    net = network(c)
    net.load_state_dict(weights["state"])
    net.eval()
    active = ("ml", 1)
    stats = {"requests": 0, "rejected": 0, "worker_failures": 0, "hash_failures": 0}
    runtime = root if drill else Path("runtime")
    runtime.mkdir(exist_ok=True)

    def infer(x, version):
        if version == "ml":
            p = ml.predict_proba(x)[:, 1]
        else:
            with torch.inference_mode():
                t = torch.Tensor((x - weights["mean"]) / weights["scale"])
                p = net(t).softmax(1)[:, 1].numpy()
        flags, _ = reject(params, x, p)
        return [
            Output(version=version, probability=float(q), rejected=bool(f))
            for q, f in zip(p, flags)
        ]

    @app.get("/health")
    def health():
        return {"status": "ok", "active": active}

    @app.get("/metrics")
    def metrics():
        return stats.copy()

    @app.get("/models")
    def models():
        with lock:
            return {"versions": registry, "history": history[-8:]}

    @app.post("/predict", response_model=Output)
    def predict(req: Input):
        version, _workers = active
        result = infer(np.array([req.x]), version)[0]
        with lock:
            stats["requests"] += 1
            stats["rejected"] += int(result.rejected)
        return result

    @app.post("/predict/batch", response_model=list[Output])
    def batch(req: Batch):
        version, _ = active
        x = np.array([row.x for row in req.rows])
        count = min(len(x), req.workers)

        try:
            fail = runtime / "stop_worker"
            if drill and count > 1 and fail.exists():
                fail.unlink()
                x = np.vstack(
                    joblib.Parallel(n_jobs=count, backend="loky")(
                        joblib.delayed(prepare)(a, i == 0)
                        for i, a in enumerate(np.array_split(x, count))
                    )
                )
            parts = joblib.Parallel(n_jobs=count, prefer="threads")(
                joblib.delayed(infer)(a, version) for a in np.array_split(x, count)
            )
            results = functools.reduce(operator.iadd, parts, [])
        except TerminatedWorkerError:
            with lock:
                stats["worker_failures"] += 1
            results = infer(x, version)
        with lock:
            stats["requests"] += len(x)
            stats["rejected"] += sum(i.rejected for i in results)
        return results

    @app.post("/promote")
    @app.post("/rollback")
    def switch(req: Switch):
        nonlocal active
        v = req.version
        path = paths[v]
        if sha(path) != registry[v]["sha256"]:
            stats["hash_failures"] += 1
            raise HTTPException(409, "SHA-256 mismatch")
        with lock:
            old = active[0]
            active = (v, req.workers)
            registry[old]["status"] = "снята"
            registry[v]["status"] = "рабочая"
            history.append(
                {
                    "time": time.time(),
                    "previous": old,
                    "version": v,
                    "reason": req.reason,
                    "workers": req.workers,
                }
            )
            save(runtime / "active.json", active)
            return health()

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        build(config()),
        host="127.0.0.1",
        port=int(os.getenv("LAB_PORT", "8133")),
        timeout_keep_alive=int(os.getenv("LAB_KEEP_ALIVE", "5")),
        access_log=False,
    )
