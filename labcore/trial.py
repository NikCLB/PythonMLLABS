import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from .monitor import runtime, url


def start(name):
    with (runtime / (name + ".log")).open("w") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "labcore." + name],
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def wait_api():
    for _ in range(180):
        try:
            if (
                httpx.get(url + "/health", trust_env=False, timeout=2).status_code
                == 200
            ):
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError("service unavailable")


def main():
    procs = []
    try:
        for name in ["service", "monitor"]:
            procs.append(start(name))
        wait_api()
        print("HTTP OK", flush=True)
        subprocess.run([sys.executable, "-m", "labcore.contracts"], check=True)
        print("CONTRACTS OK", flush=True)
        # A previous completed trial must not be consumed by the live readers.
        p = Path("reports/LAB8")
        p.mkdir(parents=True, exist_ok=True)
        for name in ["telemetry.csv", "load.json", "stream_alerts.jsonl"]:
            file = p / name
            if file.exists():
                file.replace(runtime / ("previous_" + name))
        procs.append(start("capture"))
        procs.append(start("load"))
        Path("runtime/trial.txt").write_text(str([p.pid for p in procs]))
        while (
            not (p / "telemetry.csv").exists()
            or not (p / "telemetry.csv").stat().st_size
        ):
            if procs[-1].poll() is not None:
                raise RuntimeError("load failed")
            time.sleep(0.25)
        watcher = start("alerts")
        procs.append(watcher)
        if procs[3].wait() != 0:
            raise RuntimeError("load failed")
        for proc in (procs[2], watcher):
            if proc.wait(timeout=60) != 0:
                raise RuntimeError("capture or watcher failed")
    finally:
        for p in procs:
            if p.poll() is None:
                for child in psutil.Process(p.pid).children(recursive=True):
                    if child.is_running():
                        child.terminate()
                p.terminate()
                p.wait()


if __name__ == "__main__":
    main()
