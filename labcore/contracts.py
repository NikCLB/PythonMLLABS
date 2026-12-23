import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from .base import config, folder, mlflow, report, run, save, table
from .generator import generate
from .monitor import url


def main(c):
    p = folder(6)
    sample = generate(c).values[0, :-1].tolist()
    payload = {"x": sample}
    with (
        run(6, "contracts", c) as r,
        httpx.Client(base_url=url, timeout=15, trust_env=False) as h,
    ):
        cases = []
        for title, obj, status in [
            ("норма", payload, 200),
            ("нет поля", {}, 422),
            ("тип", {"x": ["abc", *sample[1:]]}, 422),
            ("диапазон", {"x": [-1, *sample[1:]]}, 422),
        ]:
            resp = h.post("/predict", json=obj)
            assert resp.status_code == status
            cases.append(
                {
                    "case": title,
                    "status": status,
                    "explanation": resp.json()["detail"][0]["msg"]
                    if status == 422
                    else "ok",
                }
            )

        def call(path, body):
            t = time.perf_counter()
            res = h.get(path) if body is None else h.post(path, json=body)
            return (
                res.status_code,
                (time.perf_counter() - t) * 1000,
                res.json().get("version") if path == "/predict" else None,
            )

        bench = []
        cores = os.cpu_count() or 1
        with ThreadPoolExecutor(cores) as pool:
            for path, body in [
                ("/health", None),
                ("/predict", payload),
                ("/metrics", None),
                ("/models", None),
                ("/promote", {"version": "dl", "reason": "contract"}),
                ("/rollback", {"version": "ml", "reason": "contract"}),
                ("/predict/batch", {"rows": [payload] * 2, "workers": 2}),
            ]:
                obs = list(
                    pool.map(
                        lambda _, path=path, body=body: call(path, body), range(100)
                    )
                )
                assert all(x[0] == 200 for x in obs)
                bench.append(
                    {
                        "path": path,
                        "method": "GET" if body is None else "POST",
                        "success": len(obs),
                        "p95_ms": np.percentile([x[1] for x in obs], 95),
                    }
                )
            obs = []
            for path, v in [("/promote", "dl"), ("/rollback", "ml")]:
                pending = [pool.submit(call, "/predict", payload) for _ in range(120)]
                assert call(path, {"version": v, "reason": "drill"})[0] == 200
                obs.extend(f.result() for f in pending)
                assert call("/predict", payload)[2] == v
        assert all(z[0] == 200 for z in obs)
        registry = h.get("/models").json()
        save(p / "registry.json", registry)
        drill = {v: sum(z[2] == v for z in obs) for v in ["ml", "dl"]}
        save(
            p / "service_tests.log",
            {"cases": cases, "benchmark": bench, "switch": drill, "requests": obs},
        )
        mlflow.log_metrics(
            {"p95": bench[1]["p95_ms"], "success": 1.0, "count": len(obs)}
        )
        report(
            6,
            "Смена моделей под нагрузкой",
            f"""[Контракты](../../labcore/contracts.py) · [Сервис](../../labcore/service.py) · MLflow `{r.info.run_id}`

Input.x содержит 30 чисел от 0 до 100000. Output возвращает version, probability и rejected. Batch задаёт rows и workers. Для переключения нужны version и reason. GET возвращает состояние, счётчики или реестр.

{table(cases)}

{table(bench)}

Прямые HTTP-запросы через loopback, {cores} клиентских потоков. Для ЛР 8 база p95 — {bench[1]["p95_ms"]:.3f} мс, предел {1.5 * bench[1]["p95_ms"]:.3f} мс. Продвижение DL и откат к ML выполнены при обработке {len(obs)} запросов. Ответы по версиям {drill}. Все получили HTTP 200, потерь нет. Атомарная замена ссылки сохраняет уже начатые запросы. [Журнал](service_tests.log) · [Реестр](registry.json)

Отдельный [монитор](../../labcore/monitor.py) опрашивает сервис раз в секунду. На порту 8134 доступны /status и /graph. Контроль подмены файла включён в C3 ЛР 8.
""",
        )


if __name__ == "__main__":
    main(config())
