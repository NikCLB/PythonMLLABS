"""Re-evaluate preserved results without replacing the course measurements."""

import hashlib
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .base import array, config, folder, mlflow, run, save, sha
from .generator import generate, psi
from .models import fit_dl, fit_ml, fit_validator, predict_dl, reject
from .train import metrics


def verify():
    import torch
    from evidently import Report
    from evidently.presets import DataDriftPreset
    from fastapi.testclient import TestClient

    from .service import build

    torch.set_num_threads(1)
    c = config()
    train = array(c, "train")
    test = array(c, "test")
    x, y = test[:, :-1], test[:, -1]
    for row in json.loads((folder(1) / "hash_manifest.json").read_text()):
        assert sha(row["path"]) == row["sha256"]
    registry = json.loads((folder(6) / "registry.json").read_text())
    for z in registry["versions"].values():
        assert sha(z["path"]) == z["sha256"]
    ml = joblib.load(folder(2) / "ml_model.joblib")
    dl = torch.load(folder(3) / "dl_model.pt", weights_only=True)
    params = dict(np.load(folder(4) / "validator_params.npz"))
    for n in range(1, 9):
        p = folder(n)
        with run(n, "independent-check", c) as r:
            result = {}
            if n == 1:
                raw = pd.read_csv("data/raw.csv", header=None, skiprows=1)
                stats = pd.read_csv(p / "eda_stats.csv")
                np.testing.assert_allclose(
                    raw.iloc[:, :-1].mean().values, stats["mean"]
                )
                assert (raw.iloc[:, -1] == 0).sum() == stats.malignant.iloc[0]
                result = {
                    "rows": len(raw),
                    "malignant": int(stats.malignant.iloc[0]),
                    "missing": int(raw.isna().sum().sum()),
                }
            if n in (2, 3):
                name = "ml" if n == 2 else "dl"
                proba = ml.predict_proba(x)[:, 1] if n == 2 else predict_dl(c, dl, x)
                values = metrics(y, proba)
                data = pd.read_csv(p / f"{name}_metrics.csv")
                for mode in ["full", "chunk", "repeat"]:
                    ref = data[data["mode"] == mode].set_index("metric").value
                    for k, v in values.items():
                        assert abs(v - ref[k]) < 1e-12
                z = proba >= 0.5
                for k, b in [
                    ("true_positive", z & (y == 1)),
                    ("true_negative", ~z & (y == 0)),
                    ("false_positive", z & (y == 0)),
                    ("false_negative", ~z & (y == 1)),
                ]:
                    result[k] = int(b.sum())
                if n == 2:
                    assert np.allclose(ml[0].mean_, train[:, :-1].mean(0))
                    new = fit_ml(c, "chunk").predict_proba(x)[:, 1]
                else:
                    if torch.cuda.is_available():
                        torch.backends.cuda.matmul.allow_tf32 = False
                        result["cuda_delta"] = float(
                            abs(predict_dl(c, dl, x, "cuda") - proba).max()
                        )
                        assert result["cuda_delta"] <= 1e-5
                    model = fit_dl(c, "chunk")
                    new = predict_dl(c, model, x)
                    pd.DataFrame(
                        model["history"],
                        columns=["epoch", "train_loss", "val_loss", "val_accuracy"],
                    ).to_csv(p / "chunk_curves.csv", index=False)
                    np.testing.assert_allclose(
                        np.array(model["history"]),
                        pd.read_csv(p / "curves.csv").values,
                        atol=1e-6,
                    )
                result["max_prediction_delta"] = float(abs(proba - new).max())
                assert result["max_prediction_delta"] < 1e-7
                result.update({k: float(v) for k, v in values.items()})
            if n == 4:
                for mode in ["full", "chunk"]:
                    expected = fit_validator(c, mode)
                    for k, v in expected.items():
                        np.testing.assert_allclose(params[k], v, atol=1e-9)
                rows = []
                for shift in (0, 0.5, 1, 2, 3, 4, 5, 7):
                    a = x + shift * params["scale"]
                    mask, _ = reject(params, a, ml.predict_proba(a)[:, 1])
                    rows.append(
                        {
                            "shift": shift,
                            "rejected": int(mask.sum()),
                            "total": len(x),
                            "rate": mask.mean(),
                            "run": r.info.run_id,
                        }
                    )
                assert rows[-1]["rejected"] == len(x) and rows[0]["rate"] <= 0.1
                pd.DataFrame(rows).to_csv(p / "shift_scan.csv", index=False)
                result = {
                    "own_rejected": rows[0]["rejected"],
                    "foreign_rejected": rows[-1]["rejected"],
                    "total": len(x),
                }
            if n == 5:
                for mode in ("similar", "random"):
                    for _ in range(2):
                        frame = generate(c.model_copy(update={"mode": mode}))
                        digest = hashlib.sha256(
                            frame.to_csv(index=False, lineterminator="\n").encode()
                        ).hexdigest()
                        assert digest == sha("data/" + mode + ".csv")
                    result[mode] = len(frame)
            if n == 6:
                with TestClient(build(c)) as h:
                    good = {"x": x[0].tolist()}
                    for key, obj in [
                        ("valid", good),
                        ("missing", {}),
                        ("wrong_type", {"x": ["text"] * 30}),
                        ("outside", {"x": [-1] * 30}),
                    ]:
                        response = h.post("/predict", json=obj)
                        result[key] = response.status_code
                        assert result[key] == (200 if key == "valid" else 422)
                    for op, v in [("promote", "dl"), ("rollback", "ml")]:
                        assert (
                            h.post(
                                "/" + op, json={"version": v, "reason": "recheck"}
                            ).status_code
                            == 200
                        )
                        assert h.post("/predict", json=good).json()["version"] == v
                    result["swaps"] = 2
                d = pd.read_json(p / "monitor.jsonl", lines=True)
                fig, axes = plt.subplots(
                    2, 1, figsize=(12, 5), sharex=True, layout="constrained"
                )
                axes[0].plot(d.time - d.time.min(), d.requests, color="#006b70")
                axes[0].set_ylabel("Запросы, накопительно")
                axes[1].plot(d.time - d.time.min(), d.cpu, label="CPU")
                axes[1].plot(d.time - d.time.min(), d.ram, label="RAM")
                axes[1].legend()
                axes[1].set_xlabel("Время от запуска наблюдения, с")
                axes[1].set_ylabel("Загрузка, %")
                fig.savefig(p / "monitor.png", dpi=120)
                plt.close(fig)
            if n == 7:
                ref = generate(c).iloc[:, :-1]

                def predict(frame):
                    return ml.predict_proba(frame.values)[:, 1]

                ref_y = predict(ref)
                rows = []
                for name, change in [
                    ("clean", {}),
                    ("shift", {"shift": 2}),
                    ("prior", {"prior": 0.93}),
                ]:
                    half = c.window * 2
                    stream = pd.concat(
                        [
                            generate(
                                c.model_copy(
                                    update={"seed": c.seed + 2 + i, "size": half}
                                    | delta
                                )
                            ).iloc[:, :-1]
                            for i, delta in enumerate([{}, change])
                        ],
                        ignore_index=True,
                    )
                    preds = predict(stream)
                    for end in range(c.window, len(stream) + 1, c.step):
                        window = stream.iloc[end - c.window : end]
                        ynew = preds[end - c.window : end]
                        snapshot = Report([DataDriftPreset()]).run(
                            reference_data=ref.assign(prediction=ref_y),
                            current_data=window.assign(prediction=ynew),
                        )
                        raw = json.loads(snapshot.json())
                        m = raw["metrics"][0]["value"]
                        rows.append(
                            {
                                "scenario": name,
                                "end": end,
                                "mean_psi": np.mean([psi(ref[k], window[k]) for k in ref]),
                                "csi": psi(
                                    (ref_y >= 0.5).astype(int),
                                    (ynew >= 0.5).astype(int),
                                    True,
                                ),
                                "evidently": json.dumps(m),
                                "run": r.info.run_id,
                            }
                        )
                d = pd.DataFrame(rows)
                original = pd.read_csv(p / "drift_metrics.csv")
                for key in ["mean_psi", "csi", "end"]:
                    np.testing.assert_allclose(d[key], original[key], atol=1e-10)
                d.to_csv(p / "evidently_windows.csv", index=False)
                result = {
                    "windows": len(d),
                    "alerts": int(original.alert.sum()),
                    "clean_alerts": int(original.query("scenario=='clean'").alert.sum()),
                }
            if n == 8:
                total = 0
                for stage in json.loads((p / "load.json").read_text()):
                    events = pd.read_csv(p / (stage["stage"] + ".csv"))
                    assert len(events) == stage["count"] and events.code.eq(200).all()
                    np.testing.assert_allclose(events.ms.quantile(0.95), stage["p95"])
                    total += len(events)
                data = pd.read_csv(p / "comparison.csv")
                for _, df in data.groupby(["source", "model"]):
                    assert (
                        len(df) == 2
                        and df.drop(columns=["seconds", "run"]).nunique().max() == 1
                    )
                result = {
                    "total": total,
                    "successful": total,
                    "incidents": len(json.loads((p / "incidents_log.json").read_text())),
                }
            save(p / "verification.json", {"run": r.info.run_id, "metrics": result})
            mlflow.log_metrics(result)
            mlflow.log_artifact(str(p / "verification.json"))
            print(n, result, flush=True)


if __name__ == "__main__":
    verify()
