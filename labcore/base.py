import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seed: int = Field(ge=0, lt=2**32)
    chunk: int = Field(gt=0)
    batch: int = Field(gt=0)
    epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    hidden: tuple[int, int]
    lr: float = Field(gt=0)
    alpha: list[float] = Field(min_length=1)
    path: Path
    model: Literal["logistic"]
    features: Literal[30]
    distance: Literal["rms"]
    limit: float = Field(gt=0)
    confidence: float = Field(ge=0.5, lt=1)
    mode: Literal["similar", "random"]
    size: int = Field(gt=0)
    shift: float = Field(ge=0, le=20)
    prior: float | None = Field(ge=0, le=1)
    flip: float = Field(ge=0, le=1)
    window: int = Field(gt=0)
    step: int = Field(gt=0)
    psi: float = Field(gt=0)
    csi: float = Field(gt=0)
    workers: int = Field(gt=0)
    loader: Literal["full", "chunk", "both"] = "both"
    schema_out: Literal["wdbc"] = "wdbc"


def config(file="configs/base.json", **kw):
    return Settings(**(json.loads(Path(file).read_text()) | kw))


def folder(n):
    p = Path(f"reports/LAB{n}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    Path(p).write_bytes(
        (json.dumps(v, indent=2, ensure_ascii=False, default=str) + "\n").encode()
    )


def run(n, name, c):
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment(f"LAB{n}")
    r = mlflow.start_run(run_name=name)
    mlflow.log_params(c.model_dump(mode="json"))
    return r


def report(n, title, body):
    rev = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if Path(".git").exists()
        else "Экспорт без истории Git"
    )
    head = f"""# ЛР {n}. {title}

Вариант 03 · {datetime.date.today()} · Автор скрыт по запросу

Код `{rev}` · SHA-256 исходных данных `{sha("data/raw.csv")}`

[Конфигурация](../../configs/base.json) · [Манифест данных](../LAB1/hash_manifest.json)

"""
    (folder(n) / f"lab{n}_report.md").write_bytes((head + body).encode())


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".5g")


def chunks(c, split, mode):
    path = c.path / (split + ".csv")
    if mode == "full":
        x = pd.read_csv(path).values
        for i in range(0, len(x), c.chunk):
            yield x[i : i + c.chunk]
    else:
        with pd.read_csv(path, chunksize=c.chunk) as reader:
            for part in reader:
                yield part.values


def array(c, split):
    return pd.read_csv(c.path / (split + ".csv")).values


def stat_frame(x):
    return pd.DataFrame(x)
