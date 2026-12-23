import os
import time

import httpx
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .base import config, folder, mlflow, report, run, table
from .generator import generate, psi
from .monitor import url


def predict(h, x, k):
    obj = {"rows": [{"x": z} for z in x.values.tolist()], "workers": k}
    t = time.perf_counter()
    res = h.post("/predict/batch", json=obj, timeout=30)
    res.raise_for_status()
    return np.array([z["probability"] for z in res.json()]), time.perf_counter() - t


def main(c):
    p = folder(7)
    with run(7, "windows", c) as r, httpx.Client(base_url=url, trust_env=False) as h:
        ref = generate(c).iloc[:, :-1]
        bench = []
        for k in (1, min(os.cpu_count() or 1, c.workers)):
            for i in range(6):
                y, sec = predict(h, ref, k)
                if i:
                    bench.append(
                        {
                            "workers": k,
                            "repeat": i,
                            "ms": sec * 1000,
                            "rps": len(y) / sec,
                        }
                    )
        df = pd.DataFrame(bench)
        df.to_csv(p / "parallel_benchmark.csv", index=False)
        avg = df.groupby("workers", as_index=False).mean().drop(columns="repeat")
        windows = []
        results = []
        for scenario, change in [
            ("clean", {}),
            ("shift", {"shift": 2}),
            ("prior", {"prior": 0.93}),
        ]:
            half = c.window * 2
            left = generate(
                c.model_copy(update={"seed": c.seed + 2, "size": half})
            ).iloc[:, :-1]
            right = generate(
                c.model_copy(update={"seed": c.seed + 3, "size": half} | change)
            ).iloc[:, :-1]
            stream = pd.concat([left, right], ignore_index=True)
            preds, _ = predict(h, stream, 1)
            alerts = []
            for end in range(c.window, len(stream) + 1, c.step):
                start = end - c.window
                window = stream.iloc[start:end]
                psis = [psi(ref[k], window[k]) for k in ref]
                ks = [ks_2samp(ref[k], window[k]).statistic for k in ref]
                csi = psi(y >= 0.5, preds[start:end] >= 0.5, True)
                alert = np.mean(psis) > c.psi or csi > c.csi
                if alert:
                    alerts.append(end)
                windows.append(
                    {
                        "scenario": scenario,
                        "end": end,
                        "mean_psi": np.mean(psis),
                        "mean_ks": np.mean(ks),
                        "csi": csi,
                        "alert": alert,
                        "run": r.info.run_id,
                    }
                )
            results.append(
                {
                    "scenario": scenario,
                    "first": alerts[0] if alerts else None,
                    "delay": alerts[0] - half if alerts else None,
                    "alarms": len(alerts),
                }
            )
            if scenario == "shift":
                from evidently import Report
                from evidently.presets import DataDriftPreset

                snapshot = Report([DataDriftPreset()]).run(
                    reference_data=ref.assign(prediction=y),
                    current_data=right.assign(prediction=preds[half:]),
                )
                snapshot.save_json(str(p / "evidently.json"))
        pd.DataFrame(windows).to_csv(p / "drift_metrics.csv", index=False)
        speed = avg.rps.iloc[-1] / avg.rps.iloc[0]
        mlflow.log_metrics({"speedup": speed, "false_alerts": results[0]["alarms"]})
        mlflow.log_artifact(str(p / "evidently.json"))
        report(
            7,
            "Параллельная обработка и дрейф",
            f"""[Программа](../../labcore/drift.py) · MLflow `{r.info.run_id}` · [Evidently](evidently.json)

POST /predict/batch. После одного прогрева выполнено пять повторов на {len(ref)} строках. Задержка включает передачу JSON и разбор ответа. RPS измерен в строках в секунду.

{table(avg)}

Отношение пропускных способностей {speed:.3f}. Разбор JSON и валидация остаются последовательными, а на небольших матрицах накладные расходы joblib могут превышать выигрыш. [Повторы](parallel_benchmark.csv).

Окно {c.window}, шаг {c.step}, изменение после строки {half}. Сигнал при среднем PSI выше {c.psi} или CSI предсказанного класса выше {c.csi}. KS приведён для диагностики. Срок обнаружения — одно полное окно после изменения. [Все измерения](drift_metrics.csv). Evidently отдельно сравнивает опорный набор и участок сдвига с непрерывным прогнозом.

{table(results)}

Чистый поток дал {results[0]["alarms"]} сигналов. Задержка указана в строках от границы, каждое превышение подсчитано до подавления повторов. Проверка отказа исполнителя — C2 ЛР 8.
""",
        )


if __name__ == "__main__":
    main(config())
