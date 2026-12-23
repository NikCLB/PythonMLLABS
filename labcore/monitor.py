import time
from pathlib import Path
from threading import Thread

import httpx
import matplotlib.pyplot as plt
import pandas as pd
import psutil
from fastapi import FastAPI
from fastapi.responses import FileResponse

from .base import save

url = "http://127.0.0.1:8133"
runtime = Path("runtime")
runtime.mkdir(exist_ok=True)
app = FastAPI()
profile = {}


def watch():
    with httpx.Client(base_url=url, timeout=1, trust_env=False) as client:
        while True:
            start = time.monotonic()
            try:
                health = client.get("/health").json()
                metrics = client.get("/metrics").json()
                rec = dict(
                    time=time.time(),
                    version=health["active"][0],
                    cpu=psutil.cpu_percent(),
                    ram=psutil.virtual_memory().percent,
                    **metrics,
                )
            except (httpx.HTTPError, ValueError, KeyError):
                rec = {
                    "time": time.time(),
                    "version": "DOWN",
                    "cpu": psutil.cpu_percent(),
                    "ram": psutil.virtual_memory().percent,
                }
            with (runtime / "monitor.jsonl").open("a") as f:
                import json

                print(json.dumps(rec), file=f)
            save(runtime / "health.json", rec)
            time.sleep(max(0, 1 - (time.monotonic() - start)))


@app.get("/status")
def status():
    return {"profile": profile, "latest": (runtime / "health.json").read_text()}


@app.get("/graph")
def graph():
    d = pd.read_json(runtime / "monitor.jsonl", lines=True)
    d[["cpu", "ram"]].plot(ylim=(0, 100), xlabel="Секунды", ylabel="%")
    plt.savefig(runtime / "graph.png")
    plt.close()
    return FileResponse(runtime / "graph.png")


def serve():
    import uvicorn

    Thread(target=watch, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8134, access_log=False)


if __name__ == "__main__":
    serve()
