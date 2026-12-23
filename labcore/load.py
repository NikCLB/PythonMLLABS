import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import psutil

from .base import config, folder, mlflow, run, save
from .generator import generate, psi
from .monitor import url


def load(c):
    p = folder(8)
    ref = generate(c)
    x = ref.iloc[:, :-1].values
    altered = generate(c.model_copy(update={"shift": 7})).iloc[:, :-1].values
    workers = os.cpu_count() or 1
    stages = [
        ("warmup", 300, "ml", 1, 40),
        ("ml", 600, "ml", 1, 22),
        ("dl", 600, "dl", workers, 24),
        ("variable", 600, "dl", workers, 24),
        ("drift", 600, "dl", 1, 24),
        ("rollback", 600, "ml", 1, 22),
    ]
    if os.getenv("LAB_DL_ONLY") == "1":
        stages = [stage for stage in stages if stage[0] == "dl"]
    endpoint = url.replace(":8133", f":{int(os.getenv('LAB_PORT', '8133'))}")
    with (
        httpx.Client(base_url=endpoint, timeout=5, trust_env=False) as h,
        ThreadPoolExecutor(workers) as pool,
        run(8, "load", c) as r,
        (p / "telemetry.csv").open("w", buffering=1) as stream,
    ):

        def query(row):
            start = time.perf_counter()
            try:
                res = h.post("/predict", json={"x": row.tolist()})
                data = res.json()
                return [
                    res.status_code,
                    (time.perf_counter() - start) * 1000,
                    data["version"],
                    int(data["rejected"]),
                    data["probability"],
                ]
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                print(time.strftime("%H:%M:%S"), "request failed", type(exc).__name__, flush=True)
                return [0, (time.perf_counter() - start) * 1000, "lost", 0, 0]

        results = []

        print(
            "stage,elapsed,requests,ok,cpu,ram,p50,p95,p99,rps,reject,psi,timestamp",
            file=stream,
        )
        for label, duration, version, k, rate in stages:
            source = altered if label == "drift" else x
            t0 = time.perf_counter()
            rows = []
            count = 0
            next_sample = 1
            switched = False
            shift = 0
            first = None
            window = c.window
            previous = 0
            while True:
                elapsed = time.perf_counter() - t0
                if elapsed >= duration and count >= 10000:
                    break
                rpm = rate if label != "variable" else 20 + 4 * (int(elapsed // 60) % 5)
                n = max(1, k)
                jobs = [
                    pool.submit(query, source[i % len(source)])
                    for i in range(count, count + n)
                ]
                if not switched:
                    resp = h.post(
                        "/rollback" if label == "rollback" else "/promote",
                        json={"version": version, "workers": k, "reason": label},
                    )
                    resp.raise_for_status()
                    switched = True
                    switch_sec = time.perf_counter() - t0
                rows.extend(j.result() for j in jobs)
                count += n
                if count >= window:
                    idx = np.arange(window - c.window, window) % len(x)
                    shift = psi(x[:, 0], source[idx, 0])
                    if shift > c.psi and first is None:
                        first = time.perf_counter() - t0
                    window += c.step
                if elapsed >= next_sample:
                    lat = [q[1] for q in rows[previous:]]
                    a, b, d = np.percentile(lat, [50, 95, 99])
                    rec = [
                        label,
                        round(elapsed, 3),
                        count,
                        sum(z[0] == 200 for z in rows),
                        psutil.cpu_percent(),
                        psutil.virtual_memory().percent,
                        a,
                        b,
                        d,
                        count - previous,
                        sum(z[3] for z in rows) / count,
                        shift,
                        time.time(),
                    ]
                    print(*rec, sep=",", file=stream)
                    print(
                        time.strftime("%H:%M:%S"),
                        label,
                        "sec",
                        round(elapsed),
                        "requests",
                        count,
                        "p95 ms",
                        round(b, 2),
                        "PSI",
                        round(shift, 2),
                        flush=True,
                    )
                    previous = count
                    next_sample += 1
                time.sleep(max(0, n / rpm - (time.perf_counter() - t0 - elapsed)))
            sec = time.perf_counter() - t0
            a, b, d = np.percentile([z[1] for z in rows], [50, 95, 99])
            record = {
                "stage": label,
                "seconds": sec,
                "count": count,
                "ok": sum(z[0] == 200 for z in rows),
                "lost": sum(z[0] == 0 for z in rows),
                "p50": a,
                "p95": b,
                "p99": d,
                "rps": count / sec,
                "rejected": sum(z[3] for z in rows) / count,
                "first_alert_s": first,
                "switch_s": switch_sec,
                "run": r.info.run_id,
            }
            results.append(record)
            mlflow.log_metrics(
                {
                    label + "_" + key: float(val)
                    for key, val in record.items()
                    if isinstance(val, (float, int))
                }
            )
            save(p / "load.json", results)
            with (p / (label + ".csv")).open("w") as f:
                print("code,ms,version,rejected,probability", file=f)
                for row in rows:
                    print(*row, sep=",", file=f)
        stream.close()
        mlflow.log_artifact(str(p / "load.json"))


if __name__ == "__main__":
    load(config())
