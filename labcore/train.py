import time
import tracemalloc

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import average_precision_score, roc_auc_score

from .base import array, config, folder, mlflow, report, run, sha, table
from .models import fit_dl, fit_ml, fit_validator, network, predict_dl, reject, scaler


def metrics(y, p):
    z = p >= 0.5
    return {
        "accuracy": np.mean(z == y),
        "recall": z[y == 1].mean(),
        "precision": y[z].mean() if z.any() else 0,
        "AP": average_precision_score(y, p),
        "ROC": roc_auc_score(y, p),
    }


def bootstrap(y, p, seed):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(400):
        idx = rng.integers(len(y), size=len(y))
        if len(set(y[idx])) == 2:
            vals.append(metrics(y[idx], p[idx]))
    return pd.DataFrame(vals).quantile([0.025, 0.975])


def evaluate(n, c, m, test, ml):
    x, y = test[:, :-1], test[:, -1]
    if n < 4:
        prob = m.predict_proba(x)[:, 1] if n == 2 else predict_dl(c, m, x)
        return metrics(y, prob), prob
    foreign = x + 7 * m["scale"]
    both = np.vstack([x, foreign])
    flags, s = reject(m, both, ml.predict_proba(both)[:, 1])
    a, b = np.split(flags, 2)
    return {
        "precision": b.sum() / max(1, flags.sum()),
        "recall": b.mean(),
        "false_reject": a.mean(),
        "ROC": roc_auc_score(np.repeat([0, 1], len(x)), s),
    }, flags


def negatives(c, n):
    logs = []
    for k, v in [("chunk", 0), ("epochs", -1), ("lr", 0)]:
        try:
            config(**{k: v})
        except ValidationError as exc:
            logs.append(str(exc))
        else:
            raise AssertionError(k)
    if n == 2:
        mean = array(c, "train")[:, :-1].mean(0)
        leaked = np.vstack([array(c, k) for k in ("train", "val", "test")])[
            :, :-1
        ].mean(0)
        assert np.allclose(scaler(c, "chunk")[0].mean_, mean) and not np.allclose(
            leaked, mean
        )
        logs.append(f"LEAK caught: max mean offset {max(abs(leaked - mean))}")
    (folder(n) / "config_negative_test.log").write_bytes("\n".join(logs).encode())


def main(n, c):
    p = folder(n)
    name = {2: "ml", 3: "dl", 4: "validator"}[n]
    artifact = (
        p / {2: "ml_model.joblib", 3: "dl_model.pt", 4: "validator_params.npz"}[n]
    )
    fit = {2: fit_ml, 3: fit_dl, 4: fit_validator}[n]
    if n == 3:
        import torch

        torch.set_num_threads(1)
        torch.optim.Adam(network(c).parameters())
    ml = joblib.load(folder(2) / "ml_model.joblib") if n == 4 else None
    negatives(c, n)
    rows = []
    times = []
    preds = []
    test = array(c, "test")
    extra = ""
    for mode in ["full", "chunk", "repeat"] + (["unseeded"] if n == 3 else []):
        actual = "chunk" if mode == "chunk" else "full"
        with run(n, mode, c) as r:
            tracemalloc.start()
            start = time.perf_counter()
            m = fit(c, actual, False) if mode == "unseeded" else fit(c, actual)
            sec = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            vals, pred = evaluate(n, c, m, test, ml)
            preds.append(pred)
            meta = {
                "mode": mode,
                "seconds": sec,
                "peak_MiB": peak,
                "run": r.info.run_id,
            }
            times.append(meta)
            mlflow.log_metrics(vals | {"seconds": sec, "peak_MiB": peak})
            if n == 3:
                mlflow.set_tag("actual_seed", str(m["seed"]))
            if n < 4:
                ci = bootstrap(test[:, -1], pred, c.seed)
                for k, v in vals.items():
                    rows.append(
                        meta
                        | {
                            "metric": k,
                            "value": v,
                            "low": ci[k].iloc[0],
                            "high": ci[k].iloc[1],
                        }
                    )
            else:
                rows.append(meta | vals)
            if mode == "full":
                first = m
                if n == 2:
                    joblib.dump(m, artifact)
                    restored = joblib.load(artifact)
                    extra = f"Выбран alpha {m[-1].alpha} по максимуму AP на validation. Постоянный прогноз доброкачественного класса дал accuracy {np.mean(test[:, -1] == 0):.4f} и нулевую полноту. [Базовая модель с интервалами](baseline.csv)."
                if n == 3:
                    torch.save(m, artifact)
                    restored = torch.load(artifact, weights_only=True)
                    hist = pd.DataFrame(
                        m["history"],
                        columns=["epoch", "train_loss", "val_loss", "val_accuracy"],
                    )
                    hist.to_csv(p / "curves.csv", index=False)
                    hist.plot(x="epoch").figure.savefig(p / "curves.png")
                    plt.close("all")
                    delta = "нет ускорителя"
                    if torch.cuda.is_available():
                        torch.backends.cuda.matmul.allow_tf32 = False
                        delta = float(
                            max(abs(pred - predict_dl(c, m, test[:, :-1], "cuda")))
                        )
                        mlflow.log_metric("cuda_delta", delta)
                        assert delta <= 1e-5
                    ref = pd.read_csv(folder(2) / "ml_metrics.csv")
                    extra = f"""MLP 30 → {c.hidden} → 2, ReLU, {sum(t.numel() for t in network(c).parameters())} параметров. Adam, lr {c.lr}, batch {c.batch}, взвешенная CE, patience {c.patience} по validation loss. Лучшая эпоха {hist.val_loss.idxmin() + 1}.

![Кривые](curves.png)

| Устройства | max Δ вероятности | допуск |
|---|---:|---:|
| CPU / CUDA FP32 | {delta} | 1e-5 |

В ЛР 2 AP равна {ref.query("mode=='full' and metric=='AP'").value.iloc[0]:.5f}, здесь {vals["AP"]:.5f}. Обе оценки относятся к одному разбиению."""
                if n == 4:
                    np.savez(artifact, **m)
                    restored = dict(np.load(artifact))
                    log = pd.DataFrame(
                        {
                            "id": range(len(test)),
                            "expected": "reject",
                            "actual": np.where(pred[len(test) :], "reject", "accept"),
                        }
                    )
                    log.to_csv(p / "validator_negative.log", index=False)
                    assert vals["recall"] >= 0.9 and vals["false_reject"] <= 0.1
                assert np.array_equal(pred, evaluate(n, c, restored, test, ml)[1])
                mlflow.log_artifact(str(artifact))
            if mode == "chunk" and n == 4:
                delta = max(np.max(abs(m[k] - first[k])) for k in ["mean", "scale"])
                assert delta < 1e-9
                extra = f"Максимальная разница статистик {delta:.3g} при допуске 1e-9. [Чужеродные входы](validator_negative.log)."
    assert np.array_equal(preds[0], preds[2])
    if n == 3:
        extra += f" Без закрепления зерна максимальное изменение вероятности {max(abs(preds[0] - preds[3])):.6f}."
    df = pd.DataFrame(rows)
    df.to_csv(p / f"{name}_metrics.csv", index=False)
    pd.DataFrame(times).to_csv(p / "memory_compare.csv", index=False)
    text = {
        2: "StandardScaler и логистическая регрессия SGD с весами, обратными частоте классов. 12 проходов в фиксированном порядке, шаг 0.01. Ловушка сравнивает среднее с эталоном train.",
        3: "До оценки выбран режим точного совпадения на CPU с детерминированными операциями PyTorch. В потоковом режиме IterableDataset читает CSV с диска через DataLoader.",
        4: f"Отказ при RMS стандартизованных признаков выше {c.limit} или уверенности ML ниже {c.confidence}. Чужеродные данные сдвинуты на 7 стандартных отклонений. Цель recall ≥ 0.90 и ложный отказ ≤ 0.10.",
    }[n]
    body = f"""[Программа](../../labcore/train.py) · [Модели](../../labcore/models.py) · [Схема Pydantic](../../labcore/base.py) · [Отказы конфигурации](config_negative_test.log)

{text} SHA-256 после сохранения и проверки загрузки `{sha(artifact)}`.

{extra}

## Результаты
Размер чанка {c.chunk}. Время обучения в секундах, пик выделений Python по tracemalloc в МиБ, без нативной памяти. Полный режим материализует train, чанки читаются последовательно. Validation и test фиксированы. {"95% интервалы по 400 бутстрэп-выборкам тестовых пар. AP — ступенчатая площадь под PR-кривой." if n < 4 else "Положительный исход — отказ чужеродному примеру."}

{table(rows)}

Повтор с фиксированным зерном дал те же ответы. Различие full и chunk по числу несовпавших ответов — {np.count_nonzero(preds[0] != preds[1])}. Порядок порций сохранён. Оценка относится к отложенным данным без подбора по ним.
"""
    report(
        n,
        {
            "ml": "Логистическая регрессия",
            "dl": "Нейронная сеть",
            "validator": "Проверка применимости",
        }[name],
        body,
    )
    if n == 3:
        (p / "dl_report.md").write_bytes(body.encode())


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:]:
        main(int(n), config())
