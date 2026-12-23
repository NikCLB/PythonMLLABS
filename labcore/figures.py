"""Plots for the supplementary controls, using the archived CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def charts():
    root = Path("reports")
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )
    d = pd.read_csv(root / "LAB4/shift_scan.csv")
    f, a = plt.subplots(figsize=(11, 5), layout="constrained")
    a.plot(d["shift"], 100 * d.rate, "o-", lw=3, color="#006b70")
    a.axhline(90, color="#c4531c", ls="--", label="Цель 90% для сильного сдвига")
    a.set(
        xlabel="Сдвиг в стандартных отклонениях",
        ylabel="Доля отказов, %",
        ylim=(-4, 108),
    )
    a.legend(loc="center right")
    f.savefig(root / "LAB4/shift_scan.png", dpi=120)
    d = pd.read_csv(root / "LAB5/synthetic_metrics.csv").query("feature!='y'")
    f, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for a, m, t, label in zip(
        axes,
        ["similar", "random"],
        [0.1, 0.2],
        ["Бутстрэп по классам", "Равномерный шум"],
    ):
        z = d[d["mode"] == m]
        values = z[["PSI", "KS"]].min(axis=1) if m == "similar" else z.PSI
        a.bar(range(1, 31), values, color="#006b70")
        a.axhline(t, ls="--", color="#c4531c")
        a.set(
            xlabel="Номер признака",
            title=label,
            ylabel="min(PSI, KS)" if m == "similar" else "PSI",
            ylim=(0, 1.12 * max(t, values.max())),
        )
    f.savefig(root / "LAB5/separation.png", dpi=120)
    d = pd.read_csv(root / "LAB7/drift_metrics.csv")
    f, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for a, key, t in zip(axes, ["mean_psi", "csi"], [0.23, 0.12]):
        for m, title, color in zip(
            ["clean", "shift", "prior"],
            ["Без сдвига", "Сдвиг средних", "Доля класса"],
            ["#163759", "#007b76", "#b44a16"],
        ):
            z = d[d.scenario == m]
            a.plot(z.end, z[key], "o-", color=color, label=title, lw=2.2)
        a.axhline(t, color="#727272", ls=":")
        a.axvline(1024, color="#727272", ls="--")
        a.set(
            xlabel="Конец окна",
            title="Средний PSI" if key == "mean_psi" else "CSI прогноза",
        )
    axes[0].legend()
    f.savefig(root / "LAB7/windows.png", dpi=120)
    plt.close("all")


if __name__ == "__main__":
    charts()
