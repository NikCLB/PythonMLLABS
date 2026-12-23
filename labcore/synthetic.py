from scipy.stats import ks_2samp

from .base import config, folder, mlflow, pd, report, run, save, sha, table
from .generator import generate, psi


def main(c):
    p = folder(5)
    save(p / "generator_config.json", c.model_dump(mode="json"))
    real = pd.read_csv(c.path / "train.csv")
    rows = []
    summary = []
    for mode in ["similar", "random"]:
        cfg = c.model_copy(update={"mode": mode})
        hashes = []
        for i in range(2):
            with run(5, mode + str(i), cfg) as r:
                x = generate(cfg)
                path = c.path / f"{mode}.csv"
                x.to_csv(path, index=False, lineterminator="\n")
                hashes.append(sha(path))
                metrics = [
                    {
                        "mode": mode,
                        "feature": k,
                        "real": real[k].mean(),
                        "generated": x[k].mean(),
                        "PSI": psi(real[k], x[k], k == "y"),
                        "KS": ks_2samp(real[k], x[k]).statistic,
                    }
                    for k in real
                ]
                frac = (
                    sum(
                        min(a["PSI"], a["KS"]) <= 0.1
                        if mode == "similar"
                        else a["PSI"] >= 0.2
                        for a in metrics[:-1]
                    )
                    / 30
                )
                mlflow.log_metric("pass_share", frac)
                mlflow.set_tag("sha256", hashes[-1])
                summary.append(
                    {
                        "mode": mode,
                        "share": frac,
                        "positive": x.y.mean(),
                        "run": r.info.run_id,
                        "sha": hashes[-1],
                    }
                )
                if not i:
                    rows.extend(metrics)
        assert len(set(hashes)) == 1
    pd.DataFrame(rows).to_csv(p / "synthetic_metrics.csv", index=False)
    log = (p / "generator_tests.log").read_text(encoding="utf8")
    report(
        5,
        "Синтетические данные",
        f"""[Код](../../labcore/generator.py) · [Расчёт](../../labcore/synthetic.py) · [Схема](../../labcore/base.py)

Из train берём строки с возвращением внутри класса либо независимый равномерный шум между минимумом и максимумом столбца. В конфигурации size задаёт объём, prior — долю положительных, shift — сдвиг в стандартных отклонениях, flip — вероятность инверсии метки. Выход повторяет схему train.

{table(summary)}

Для similar доля признаков с PSI или KS ≤ 0.1 равна {summary[0]["share"]:.1%} при цели ≥ 80%. Для random доля PSI ≥ 0.2 равна {summary[-1]["share"]:.1%} при цели ≥ 50%. Повторы совпали побайтово. Бутстрэп сохраняет зависимости, но не добавляет независимых наблюдений. PSI использует децили train и сглаживание 0.5.

{table(rows)}

## Покрытие и проверки
```
{log}
```
""",
    )


if __name__ == "__main__":
    main(config())
