"""Extra evidence for controls, baseline and reproducibility."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .base import array, config, folder, mlflow, run, table
from .train import bootstrap, metrics


def main():
    c = config()
    with run(2, "baseline", c) as r:
        y = array(c, "test")[:, -1]
        p = np.zeros_like(y)
        vals = metrics(y, p)
        ci = bootstrap(y, p, c.seed)
        df = pd.DataFrame(
            [
                {
                    "metric": k,
                    "value": v,
                    "low": ci[k].iloc[0],
                    "high": ci[k].iloc[1],
                    "run": r.info.run_id,
                }
                for k, v in vals.items()
            ]
        )
        df.to_csv(folder(2) / "baseline.csv", index=False)
        mlflow.log_metrics(vals)
        mlflow.log_artifact(str(folder(2) / "baseline.csv"))
    summary = pd.concat(
        [pd.read_csv(folder(n) / "stream_growth.csv") for n in [2, 3, 4]]
    )
    d = pd.read_csv(folder(3) / "dl_metrics.csv")
    v = d.query("metric=='AP'").set_index("mode").value
    text = f"""# Дополнительные проверки · вариант 03

[Воспроизведение](../labcore/supplement.py) · [Потоковый тест](../labcore/memory.py) · [Хеши](LAB1/hash_manifest.json)

## ЛР 2. Базовая модель

Постоянный прогноз доброкачественного класса, 95% процентильные интервалы на 400 бутстрэп-повторах. Если нет положительных ответов, precision принят равным нулю по соглашению. Из-за постоянного ранга ROC равна 0,5. AP определяется долей редкого класса.

{table(df)}

## ЛР 2–4. Рост потока

Измеряется один проход накопления статистик StandardScaler либо чтение DataLoader, чанк и порция по {c.chunk} строки. За прогревом идёт измерение tracemalloc. Объём увеличивается повторением содержимого train на диске. Память процесса и CUDA данным тестом не измеряются. Порог для размаха выделений — 2 МиБ.

{table(summary)}

На коротком файле парсер не заполняет внутренние буферы. При переходе от 3 410 к 17 050 строкам максимальная прибавка по трём загрузчикам составляет {(summary.query("factor==50").set_index("lab").peak_MiB - summary.query("factor==10").set_index("lab").peak_MiB).max():.3f} МиБ. Линейного роста в изученном диапазоне нет. Это эмпирическая проверка выбранных объёмов.

## ЛР 3. Контроль случайности

В [таблице прогонов](LAB3/dl_metrics.csv) AP с фиксацией равна {v["full"]:.6f}, повтор дал {v["repeat"]:.6f}, без фиксации получено {v["unseeded"]:.6f}. Отсутствие расхождения recall не означает совпадения предсказаний. Подробности сопоставления устройств в [отчёте](LAB3/lab3_report.md).

## ЛР 4. Проверка отказа

Статистики вычислены на train. Для отказа достаточно одного из двух условий. Расстояние — корень из среднего квадрата стандартизованных координат. Уверенность — максимум вероятностей классов. Выбросы в контроле образованы сдвигом всех признаков, а результат не оценивает нечувствительные к такому сдвигу варианты, например подмену метки при неизменном входе.
"""
    Path("reports/supplement.md").write_bytes(text.encode())


def audit():
    import re

    root = Path("reports")
    ids = set()
    for file in root.rglob("*"):
        if (
            file.name == "tracking.csv"
            or file.suffix not in [".csv", ".md", ".json"]
            or file.name in ["artifacts_manifest.json", "evidently.json"]
        ):
            continue
        ids.update(
            re.findall(
                r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])",
                file.read_text(encoding="utf-8-sig"),
            )
        )
    rows = []
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    for key in sorted(ids):
        if not list(Path("mlruns").glob("*/" + key + "/meta.yaml")):
            continue
        r = mlflow.get_run(key)
        assert r.info.status == "FINISHED"
        rows.append(
            {
                "run": key,
                "experiment": mlflow.get_experiment(r.info.experiment_id).name,
                "name": r.info.run_name,
                "status": r.info.status,
                "seed": r.data.params.get("seed"),
                "metrics": json.dumps(r.data.metrics, sort_keys=True),
            }
        )
    target = root / "tracking.csv"
    old = pd.read_csv(target, dtype=str) if target.exists() else pd.DataFrame()
    combined = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    combined = (
        combined[combined.run.isin(ids)]
        .drop_duplicates("run", keep="last")
        .sort_values("run")
    )
    combined.to_csv(target, index=False)
    print("MLflow", len(combined), "finished runs")


if __name__ == "__main__":
    import sys

    if "--audit" in sys.argv:
        audit()
    else:
        main()
