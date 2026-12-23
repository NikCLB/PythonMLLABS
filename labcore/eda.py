import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from .base import config, folder, mlflow, report, run, save, sha, table


def split(df, c):
    a, b = train_test_split(df, test_size=0.2, stratify=df.y, random_state=c.seed)
    a, v = train_test_split(a, test_size=0.25, stratify=a.y, random_state=c.seed)
    c.path.mkdir(exist_ok=True, parents=True)
    for k, d in zip(("train", "val", "test"), (a, v, b)):
        d.to_csv(c.path / (k + ".csv"), index=False, lineterminator="\n")
    return [len(a), len(v), len(b)]


def main(c):
    p = folder(1)
    c.path.mkdir(exist_ok=True)
    raw = c.path / "raw.csv"
    shutil.copyfile(
        Path(sklearn.__file__).parent / "datasets/data/breast_cancer.csv", raw
    )
    expected = "ff5fc1f247213db5fd49539610bcd5a98033bbd0307524fde3127251752aa073"
    assert sha(raw) == expected
    tmp = c.path / "altered.csv"
    tmp.write_bytes(raw.read_bytes() + b"!")
    assert sha(tmp) != expected
    d = load_breast_cancer(as_frame=True)
    x = d.data
    y = 1 - d.target
    with run(1, "eda", c) as r:
        sizes = split(x.assign(y=y), c)
        save(
            p / "hash_manifest.json",
            [
                {"path": str(f.as_posix()), "sha256": sha(f), "bytes": f.stat().st_size}
                for f in (
                    raw,
                    *[c.path / (s + ".csv") for s in ["train", "val", "test"]],
                )
            ],
        )
        q = x.quantile(0.75)
        stats = x.describe().T.assign(
            dtype=x.dtypes.astype(str),
            missing=x.isna().sum(),
            negative=(x < 0).sum(),
            high=(x > q + 1.5 * (q - x.quantile(0.25))).sum(),
            corr_y=x.corrwith(y),
            malignant=y.sum(),
            benign=(1 - y).sum(),
            share=y.mean(),
        )
        stats.to_csv(p / "eda_stats.csv", lineterminator="\n")
        sns.set_theme()
        fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        sns.countplot(x=y, ax=ax[0], color="#148078")
        ax[0].bar_label(ax[0].containers[0])
        ax[0].set(
            xticks=[0, 1],
            xticklabels=["Доброкачественные", "Злокачественные"],
            xlabel="",
            ylabel="Образцы",
            title=f"Редкий класс • {y.mean():.1%}",
        )
        sns.heatmap(
            x.iloc[:, :6].corr(),
            annot=True,
            fmt=".2f",
            ax=ax[1],
            cmap="vlag",
            center=0,
            cbar=False,
        )
        fig.savefig(p / "balance.png", dpi=120)
        mlflow.log_metrics({"rows": len(y), "positive": float(y.mean())})
        mlflow.log_artifacts(str(p))
        report(
            1,
            "Дисбаланс классов",
            f"""Источник чисел — [eda.py](../../labcore/eda.py), MLflow `{r.info.run_id}`.

[Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), Wolberg, Street, Mangasarian и соавторы, CC BY 4.0. Копия scikit-learn, удалены идентификаторы. Файл сверяется с закреплённым хешем до чтения. Добавление байта обнаружено.

{len(y)} строк, {x.shape[1]} вещественных признаков. Для десяти характеристик ядер вычислены среднее, стандартная ошибка и худшее значение. Положительная метка соответствует злокачественному образцу. Стратификация train/validation/test даёт {sizes}. Выбор параметров только по validation.

![Баланс и корреляции](balance.png)

Распределение по классам — {sum(1 - y)} и {sum(y)}. [Все поля и квартили](eda_stats.csv). High учитывает значения выше верхнего квартиля на полтора межквартильных размаха. Эти наблюдения сохранены.

{table(stats[["mean", "std", "missing", "high", "corr_y"]].reset_index())}

## Выводы
1. Доля злокачественных образцов {y.mean():.2%} обосновывает контроль полноты.
2. У константного ответа «доброкачественный» accuracy {1 - y.mean():.2%}.
3. Число пропусков равно {x.isna().sum().sum()}, импутация не нужна.
4. Корреляция среднего радиуса и периметра {x.iloc[:, 0].corr(x.iloc[:, 2]):.4f} поддерживает выбор регуляризации.

[Блокировки коммитов](precommit_block.log) · [Настройки](precommit_config.yaml)
""",
        )


if __name__ == "__main__":
    main(config())
