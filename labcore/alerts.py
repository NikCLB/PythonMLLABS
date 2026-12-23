import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path


class Alerts:
    def __init__(self, path):
        self.path = Path(path)
        self.active = set()

    def check(self, metric, value, threshold, action, ts=None):
        if value <= threshold:
            self.active.discard(metric)
            return False
        if metric in self.active:
            return False
        self.active.add(metric)
        obj = {
            "time": datetime.fromtimestamp(ts or time.time(), UTC).isoformat(),
            "metric": metric,
            "value": float(value),
            "threshold": threshold,
            "level": "critical" if metric == "down" else "warning",
            "action": action,
        }
        with self.path.open("a", encoding="utf8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        return True


def watch():
    p = Path("reports/LAB8")
    c = json.loads(Path("configs/base.json").read_text())
    alarms = Alerts(p / "stream_alerts.jsonl")
    with (p / "telemetry.csv").open() as f:
        header = f.readline().strip().split(",")
        while True:
            pos = f.tell()
            line = f.readline()
            if not line.endswith("\n"):
                f.seek(pos)
                if (p / "load.json").exists() and len(
                    json.loads((p / "load.json").read_text())
                ) == 6:
                    break
                time.sleep(0.3)
                continue
            rec = next(csv.DictReader([line], fieldnames=header))
            ts = float(rec["timestamp"])
            alarms.check(
                "psi",
                float(rec["psi"]),
                c["psi"],
                "Проверить распределение и откатить версию",
                ts,
            )
            alarms.check(
                "error_rate",
                1 - int(rec["ok"]) / int(rec["requests"]),
                0.001,
                "Проверить состояние сервиса",
                ts,
            )
            if rec["stage"] == "drift" and int(rec["requests"]) >= c["window"]:
                alarms.check(
                    "miss_rate",
                    1 - float(rec["reject"]),
                    0.10,
                    "Проверить правило отказа",
                    ts,
                )


if __name__ == "__main__":
    watch()
