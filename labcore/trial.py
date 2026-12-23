import subprocess
import sys
import time
from pathlib import Path

import httpx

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
        procs.append(start("capture"))
        procs.append(start("load"))
        Path("runtime/trial.txt").write_text(str([p.pid for p in procs]))
        assert procs[-1].wait() == 0
        procs[-2].wait(timeout=60)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()


if __name__ == "__main__":
    main()
