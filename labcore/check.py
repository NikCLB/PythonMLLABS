"""Lightweight acceptance checks against measured evidence."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(n, action):
    p = Path(f"reports/LAB{n}")

    def read(name):
        return (p / name).read_text(encoding="utf-8-sig")

    def rows(name):
        return list(csv.DictReader(read(name).splitlines()))

    def obj(name):
        return json.loads(read(name))

    report = read(f"lab{n}_report.md")
    if action == "verify":
        v = obj("verification.json")
        print("MLflow", v["run"])
        for k, val in v["metrics"].items():
            print(f"{k:25} {val:.7g}")
        assert v["run"] in Path("reports/tracking.csv").read_text()
    elif action == "baseline":
        for z in rows("baseline.csv"):
            print(
                f"{z['metric']:14} {float(z['value']):.5f}   [{float(z['low']):.4f}, {float(z['high']):.4f}]"
            )
        assert float(rows("baseline.csv")[1]["value"]) == 0
    elif action == "growth":
        data = rows("stream_growth.csv")
        for z in data:
            print(f"{z['count']:>6} строк     {float(z['peak_MiB']):.3f} МиБ")
        assert max(float(z["peak_MiB"]) for z in data) < 2
    elif action == "scan":
        for z in rows("shift_scan.csv"):
            print(
                f"Сдвиг {z['shift']:4}   отказ {z['rejected']:>3} / {z['total']}   {float(z['rate']):6.2%}"
            )
    elif action == "windows":
        d = rows("evidently_windows.csv")
        assert len(d) == 21
        for scenario in ["clean", "shift", "prior"]:
            group = [z for z in d if z["scenario"] == scenario]
            print(scenario, len(group), "окон")
            print("Последнее окно", group[-1]["evidently"][:65])
    elif action == "incident":
        z = json.loads(Path("reports/LAB8/incidents_log.json").read_text())[
            2 if n == 6 else 1
        ]
        print(z["case"], z["result"])
        if n == 6:
            assert z["actual"] != z["expected"]
            print("SHA-256 оригинала", z["expected"], sep="\n")
            print("SHA-256 подмены", z["actual"], sep="\n")
        else:
            assert z["worker_failures"] == 1 and z["status"] == 200
            print("HTTP", z["status"], "  Проверки /health", z["health_checks"])
    elif action == "setup":
        for z in read("install.log").splitlines():
            if z.startswith(("Installed", "Checked", "All installed", "Using Python")):
                print(z)
        assert "All installed packages are compatible" in read("install.log")
    elif action == "monitor":
        d = [json.loads(s) for s in read("monitor.jsonl").splitlines()]
        print("Отсчётов", len(d))
        for k in ["ml", "dl"]:
            sub = [z for z in d if z["version"] == k]
            print(
                k, len(sub), "отсчётов, максимум CPU", max(z["cpu"] for z in sub), "%"
            )
        print("Всего обработанных строк", d[-1]["requests"])
    elif action == "files":
        for file in sorted(p.iterdir()):
            assert file.stat().st_size > 0
            print(f"{file.name:32} {file.stat().st_size:>9} B")
    elif action == "report":
        print(report.splitlines()[0])
        ids = list(
            dict.fromkeys(re.findall(r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])", report))
        )
        assert ids
        for i in ids[:5]:
            print("MLflow", i)
        print("SHA-256 отчёта", digest(p / f"lab{n}_report.md"))
    elif action == "hash":
        for entry in json.loads(Path("reports/LAB1/hash_manifest.json").read_text()):
            assert digest(entry["path"]) == entry["sha256"]
            print(entry["path"], entry["bytes"], "B  OK")
        print("Сверка исходного файла и всех трёх частей пройдена")
    elif n == 1:
        a = rows("eda_stats.csv")
        if action == "balance":
            line = a[0]
            print("Строк", line["count"], "  Признаков", len(a))
            print("Доброкачественные", line["benign"])
            print("Злокачественные  ", line["malignant"])
            print("Доля редкого класса", format(float(line["share"]), ".2%"))
            assert int(line["malignant"]) + int(line["benign"]) == 569
        elif action == "quality":
            for key in ("missing", "negative", "high"):
                print(key, sum(int(z[key]) for z in a))
            assert not any(int(z["missing"]) for z in a)
        elif action == "features":
            for z in sorted(a, key=lambda t: -abs(float(t["corr_y"])))[:6]:
                print(f"{z['']:26} r = {float(z['corr_y']):.4f}")
        elif action == "hooks":
            s = read("precommit_block.log")
            for token in [
                "F401",
                "Обнаружен возможный секрет",
                "Превышен размер файла",
            ]:
                assert token in s
                print("BLOCK", token)
        elif action == "tamper":
            path = Path("data/raw.csv")
            print("До изменения    ", digest(path))
            h = hashlib.sha256(path.read_bytes() + b"!").hexdigest()
            print("После изменения ", h)
            assert h != digest(path)
            print("Подмена обнаружена, исходный файл сохранён")
        else:
            raise ValueError(action)
    elif n in (2, 3, 4):
        key = ["ml", "dl", "validator"][n - 2]
        data = rows(key + "_metrics.csv")
        if action in ("full", "chunk", "repeat", "unseeded"):
            subset = [z for z in data if z["mode"] == action]
            assert subset
            if n < 4:
                print("метрика        значение       95% bootstrap")
                for z in subset:
                    print(
                        f"{z['metric']:12}  {float(z['value']):.5f}      [{float(z['low']):.5f}, {float(z['high']):.5f}]"
                    )
            else:
                for k in ["precision", "recall", "false_reject", "ROC"]:
                    print(k, format(float(subset[0][k]), ".5f"))
                assert (
                    float(subset[0]["recall"]) >= 0.9
                    and float(subset[0]["false_reject"]) <= 0.1
                )
            print("MLflow", subset[0]["run"])
        elif action == "cost":
            for z in rows("memory_compare.csv"):
                print(
                    f"{z['mode']:12}  {float(z['seconds']):.3f} s    {float(z['peak_MiB']):.3f} MiB"
                )
        elif action == "compare":
            for k in (
                ["value"] if n < 4 else ["precision", "recall", "false_reject", "ROC"]
            ):
                ref = [float(z[k]) for z in data if z["mode"] == "full"]
                for mode in ["chunk", "repeat"]:
                    other = [float(z[k]) for z in data if z["mode"] == mode]
                    delta = max(abs(x - y) for x, y in zip(ref, other, strict=True))
                    print(k, mode, "max delta", delta)
                    assert delta <= 1e-9
        elif action == "model":
            file = ["ml_model.joblib", "dl_model.pt", "validator_params.npz"][n - 2]
            h = digest(p / file)
            assert h in report
            print(file, "\nSHA-256", h, "\nХеш совпадает с отчётом")
        elif action == "negative":
            if n == 4:
                log = rows("validator_negative.log")
                print("Чужеродные входы", len(log))
                print("Принято", sum(z["actual"] == "accept" for z in log))
                assert all(z["expected"] == z["actual"] for z in log)
            else:
                s = read("config_negative_test.log")
                for field in ["epochs", "lr", "chunk"]:
                    assert field in s
                    print("REJECT", field)
                if n == 2:
                    print(s.splitlines()[-1])
        elif action == "curves":
            hist = rows("curves.csv")
            best = min(hist, key=lambda z: float(z["val_loss"]))
            print("Всего эпох", len(hist), "  Лучшая эпоха", best["epoch"])
            print("Validation loss", best["val_loss"])
            print(next(l for l in report.splitlines() if "CPU / CUDA" in l))
        else:
            raise ValueError(action)
    elif n == 5:
        if action in ("similar", "random"):
            group = [
                z
                for z in rows("synthetic_metrics.csv")
                if z["mode"] == action and z["feature"] != "y"
            ]
            good = sum(
                min(float(z["PSI"]), float(z["KS"])) <= 0.1
                if action == "similar"
                else float(z["PSI"]) >= 0.2
                for z in group
            )
            for z in group[:4]:
                print(
                    f"{z['feature']:22} PSI {float(z['PSI']):.4f}   KS {float(z['KS']):.4f}"
                )
            print("Пройдено", good, "из", len(group))
            assert good / len(group) >= (0.8 if action == "similar" else 0.5)
        elif action == "seed":
            for mode in ["similar", "random"]:
                h = digest("data/" + mode + ".csv")
                assert report.count(h) >= 2
                print(mode, "\n", h, "\nСовпало с обоими прогонами")
        elif action == "tests":
            print("\n".join(read("generator_tests.log").splitlines()[-5:]))
            assert "100%" in read("generator_tests.log")
        elif action == "config":
            for k in ["mode", "seed", "size", "prior", "shift", "flip"]:
                print(k, obj("generator_config.json")[k])
        else:
            raise ValueError(action)
    elif n == 6:
        test = obj("service_tests.log")
        reg = obj("registry.json")
        if action == "contracts":
            for case in test["cases"]:
                print(case["case"], case["status"], case["explanation"])
            assert [z["status"] for z in test["cases"]] == [200, 422, 422, 422]
        elif action == "load":
            for z in test["benchmark"]:
                print(f"{z['path']:20}  {z['success']}/100   p95 {z['p95_ms']:.2f} ms")
                assert z["success"] == 100
        elif action == "switch":
            print("По версиям", test["switch"])
            print("Всего ответов", len(test["requests"]))
            assert all(z[0] == 200 for z in test["requests"])
            print("Все ответы HTTP 200")
        elif action == "registry":
            for k, z in reg["versions"].items():
                print(k, z["status"], "\n", z["sha256"])
                assert digest(z["path"]) == z["sha256"]
        elif action == "history":
            for z in reg["history"][-4:]:
                print(z["previous"], "->", z["version"], z["reason"])
        else:
            raise ValueError(action)
    elif n == 7:
        if action == "bench":
            data = rows("parallel_benchmark.csv")
            for k in sorted({z["workers"] for z in data}):
                g = [z for z in data if z["workers"] == k]
                print(
                    k,
                    "исп.  ",
                    len(g),
                    "повторов  ",
                    round(sum(float(z["rps"]) for z in g) / len(g)),
                    "строк/с",
                )
        elif action == "evidently":
            metrics = obj("evidently.json")["metrics"]
            print("Evidently, метрик", len(metrics))
            for z in metrics[:5]:
                print(z["metric_name"][:78])
        elif action in ("clean", "shift", "prior"):
            group = [z for z in rows("drift_metrics.csv") if z["scenario"] == action]
            for z in group:
                print(
                    f"end {z['end']:5} PSI {float(z['mean_psi']):.4f} CSI {float(z['csi']):.4f}  {z['alert']}"
                )
            alarms = [int(z["end"]) for z in group if z["alert"] == "True"]
            assert not alarms if action == "clean" else 1024 < alarms[0] <= 1536
        else:
            raise ValueError(action)
    elif n == 8:
        if action == "load":
            for z in obj("load.json"):
                print(
                    f"{z['stage']:12} {z['seconds']:.0f} s  {z['ok']}/{z['count']} p95 {z['p95']:.2f} ms"
                )
                assert z["count"] >= 10000 and z["lost"] == 0
        elif action == "alerts":
            for line in read("alerts_sample.jsonl").splitlines()[:8]:
                z = json.loads(line)
                print(z["metric"], z["value"], z["level"])
        elif action == "incidents":
            for z in obj("incidents_log.json"):
                print(z["case"], z["result"])
        elif action == "compare":
            d = rows("comparison.csv")
            for source in ("real", "synthetic"):
                for model in ("ML", "DL", "validator"):
                    a, b = [
                        z for z in d if z["source"] == source and z["model"] == model
                    ]
                    assert all(a[k] == b[k] for k in a if k not in ("seconds", "run"))
                    print(
                        f"{source:10} {model:10} recall {float(a['recall']):.4f}  повтор OK"
                    )
        elif action == "manifest":
            items = obj("artifacts_manifest.json")
            assert all(digest(z["path"]) == z["sha256"] for z in items)
            print("Совпало файлов", len(items))
        else:
            raise ValueError(action)
    else:
        raise ValueError(n)


if __name__ == "__main__":
    check(int(sys.argv[1]), sys.argv[2])
