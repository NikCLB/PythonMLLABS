import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt

from .alerts import Alerts


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    health_seconds: PositiveInt
    recovery_seconds: PositiveInt
    max_unavailable_requests: PositiveInt
    clean_windows: PositiveInt
    recall_min: PositiveFloat
    steps_per_second: PositiveInt
    port: PositiveInt
    minimum_stage_seconds: PositiveInt
    warmup_seconds: PositiveInt
    min_requests: PositiveInt
    p95_multiplier: PositiveFloat


root = Path("runtime/drill")
events = root / "events.txt"
p = Path("reports/LAB8")
limits = Limits.model_validate_json(Path("configs/drills.json").read_text())


def event(msg):
    with events.open("a", encoding="utf8") as f:
        print(time.strftime("%H:%M:%S"), msg, file=f)
    print(msg, flush=True)


def server():
    import uvicorn

    from .base import config
    from .service import build

    uvicorn.run(
        build(config(), root, drill=True),
        host="127.0.0.1",
        port=limits.port,
        access_log=False,
    )


def launch(h):
    proc = get_context("spawn").Process(target=server)
    proc.start()
    deadline = time.monotonic() + limits.recovery_seconds
    while time.monotonic() < deadline and proc.is_alive():
        try:
            if h.get("/health").status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    proc.terminate()
    proc.join()
    raise TimeoutError("test service did not start")


def capture(done):
    import html

    from playwright.sync_api import sync_playwright

    from .capture import browser, encoder, style

    with sync_playwright() as pw:
        b = browser(pw)
        page = b.new_page(viewport={"width": 1280, "height": 720})
        video = encoder("videos/incidents_x10.mp4", 10)
        start = time.monotonic()
        count = 0
        while not done.is_set():
            lines = events.read_text(encoding="utf8").splitlines()[-10:]
            page.set_content(
                style
                + f"""<header>03 / ЛР 8 &nbsp; • &nbsp; ОТКАЗОУСТОЙЧИВОСТЬ &nbsp; ×10</header>
            <h1>Журнал испытаний &nbsp; / &nbsp; {count} с</h1>
            <pre style="font:23px/1.65 Consolas;white-space:pre-wrap;height:400px">{html.escape(chr(10).join(lines))}</pre>
            <footer>python -m labcore.incidents &nbsp; → &nbsp; incidents_log.json</footer>
            <small>Изолированный экземпляр FastAPI &nbsp; • &nbsp; 127.0.0.1:{limits.port}</small>"""
            )
            video.stdin.write(page.screenshot(type="jpeg", quality=94))
            count += 1
            time.sleep(max(0, start + count - time.monotonic()))
        video.stdin.close()
        assert video.wait() == 0
        b.close()


def main():
    import numpy as np

    from .base import config, mlflow, run, save, sha
    from .generator import generate, psi

    root.mkdir(exist_ok=True, parents=True)
    Path("videos").mkdir(exist_ok=True)
    events.write_text("", encoding="utf8")
    for name in (
        "LAB2/ml_model.joblib",
        "LAB3/dl_model.pt",
        "LAB4/validator_params.npz",
    ):
        shutil.copyfile(Path("reports") / name, root / Path(name).name)
    c = config()
    ref = generate(c)
    x = {"x": ref.values[0, :-1].tolist()}
    batch = {"rows": [x] * 32, "workers": 2}
    history = []
    log = root / "alerts.jsonl"
    log.write_text("")
    alarms = Alerts(log)

    def store(case, result, **kw):
        history.append(dict(case=case, result=result, **kw))
        save(p / "incidents_log.json", history)
        event(case + "  " + result)

    event("Запуск тестового сервиса из копий моделей")
    done = threading.Event()
    recorder = threading.Thread(target=capture, args=(done,))
    recorder.start()
    service = None
    try:
        with (
            run(8, "incidents", c) as r,
            httpx.Client(
                base_url=f"http://127.0.0.1:{limits.port}", trust_env=False, timeout=30
            ) as h,
        ):
            save(p / "incident_run.json", {"run": r.info.run_id})
            service = launch(h)
            assert h.post("/predict", json=x).status_code == 200
            event("C1  /predict HTTP 200. Аварийная остановка сервиса")
            start = time.monotonic()
            service.kill()
            service.join()
            try:
                h.get("/health")
                raise AssertionError("expected outage")
            except httpx.HTTPError:
                alarms.check("down", 1, 0, "Перезапустить сервис из конфигурации")
            detected = time.monotonic() - start
            lost = 0
            try:
                h.post("/predict", json=x)
            except httpx.HTTPError:
                lost += 1
            event(f"C1  Алерт через {detected:.3f} с. Повторный запуск")
            service = launch(h)
            recovery = time.monotonic() - start
            smoke = {
                k: h.get("/" + k).status_code for k in ["health", "models", "metrics"]
            }
            for k, body in [
                ("predict", x),
                ("predict/batch", batch),
                ("promote", {"version": "dl", "reason": "smoke"}),
                ("rollback", {"version": "ml", "reason": "smoke"}),
            ]:
                smoke[k] = h.post("/" + k, json=body).status_code
            assert (
                set(smoke.values()) == {200}
                and detected <= limits.health_seconds
                and recovery <= limits.recovery_seconds
                and lost <= limits.max_unavailable_requests
            )
            store(
                "C1",
                f"Восстановление {recovery:.2f} с, потери {lost}, smoke 7/7",
                smoke=smoke,
                lost=lost,
                alert_s=detected,
                recovery_s=recovery,
            )
            event("C2  Остановка одного процесса joblib в пакетной обработке")
            (root / "stop_worker").touch()
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(h.post, "/predict/batch", json=batch)
                checks = []
                while not future.done():
                    checks.append(h.get("/health").status_code)
                    time.sleep(0.1)
                response = future.result()
            failures = h.get("/metrics").json()["worker_failures"]
            assert (
                failures == 1
                and set(checks) == {200}
                and response.status_code == 200
                and len(response.json()) == 32
            )
            alarms.check(
                "worker_failures", failures, 0, "Повторить пакет последовательно"
            )
            store(
                "C2",
                "Повтор 32/32, сервис доступен",
                health_checks=len(checks),
                worker_failures=failures,
                status=response.status_code,
            )
            event("C3  Меняем один байт резервного чекпоинта")
            path = root / "dl_model.pt"
            raw = path.read_bytes()
            good = sha(path)
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            bad = sha(path)
            try:
                with ThreadPoolExecutor(4) as pool:
                    jobs = [pool.submit(h.post, "/predict", json=x) for _ in range(100)]
                    denied = h.post(
                        "/promote", json={"version": "dl", "reason": "corrupt"}
                    )
                    ok = sum(j.result().status_code == 200 for j in jobs)
                assert denied.status_code == 409 and ok == 100 and good != bad
                alarms.check("hash_mismatch", 1, 0, "Отклонить файл до десериализации")
                store(
                    "C3",
                    f"HTTP 409, рабочая версия {ok}/100",
                    expected=good,
                    actual=bad,
                    detail=denied.json(),
                )
            finally:
                path.write_bytes(raw)
            event("C4  Сохраняем позицию и прерываем вход на одно окно")

            def feed(offset):
                frame = ref.iloc[offset : offset + c.window, :-1]
                payload = {
                    "rows": [{"x": row} for row in frame.values.tolist()],
                    "workers": 2,
                }
                response = h.post("/predict/batch", json=payload)
                response.raise_for_status()
                return len(response.json()), psi(ref.iloc[:, 0], frame.iloc[:, 0])

            before, _ = feed(0)
            save(root / "cursor.json", {"processed": before, "mode": "degraded"})
            start = time.monotonic()
            for _ in range(int(np.ceil(c.window / limits.steps_per_second))):
                assert h.get("/health").status_code == 200
                time.sleep(1)
            gap = time.monotonic() - start
            checkpoint = json.loads((root / "cursor.json").read_text())
            count, dist = feed(checkpoint["processed"])
            total = before + count
            assert total == 2 * c.window and dist < c.psi
            save(root / "cursor.json", {"processed": total, "mode": "normal"})
            store(
                "C4",
                f"Пауза {gap:.1f} с, принято {total}, PSI {dist:.3f}",
                gap_s=gap,
                mode="degraded -> normal",
                before=before,
                after=total,
                psi=dist,
                recovery_windows=1,
            )
            event("C5  Проверка отрицательного размера чанка на старте")
            save(root / "bad.json", c.model_dump(mode="json") | {"chunk": -1})

            def validate(file):
                return subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from labcore.cli import generate;generate()",
                        "--config",
                        file,
                        "--source",
                        "synthetic",
                    ],
                    capture_output=True,
                    check=False,
                    text=True,
                    encoding="utf8",
                )

            bad = validate(str(root / "bad.json"))
            assert bad.returncode and "chunk" in bad.stderr
            good = validate("configs/base.json")
            assert good.returncode == 0
            store(
                "C5",
                "Неверный chunk отклонён, повтор успешен",
                bad_exit=bad.returncode,
                good_exit=good.returncode,
                detail=bad.stderr.splitlines()[-3:],
            )
            events_count = []
            for miss in [0, 0.35, 0.35, 0]:
                events_count.append(
                    alarms.check(
                        "validator_miss", miss, 0.10, "Остановить продвижение модели"
                    )
                )
            assert events_count == [False, True, False, False]
            save(
                p / "suppression.json",
                {"miss": [0, 0.35, 0.35, 0], "emitted": events_count},
            )
            event("Алерты  Чистый поток 0, деградация 1, повтор подавлен")
            (p / "incident_alerts.jsonl").write_bytes(log.read_bytes())
            mlflow.log_metrics(
                {"incidents": len(history), "recovery_s": recovery, "alert_s": detected}
            )
            mlflow.log_artifact(str(p / "incidents_log.json"))
            time.sleep(6)
    finally:
        if service and service.is_alive():
            service.terminate()
            service.join()
        done.set()
        recorder.join()


if __name__ == "__main__":
    main()
