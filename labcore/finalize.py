import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .base import folder, report, save, table
from .incidents import limits


def main():
    p = folder(8)

    def obj(name):
        return json.loads((p / name).read_text())

    def csv(name):
        return pd.read_csv(p / name)

    rows = obj("load.json")
    t = csv("telemetry.csv")
    base = json.loads((folder(6) / "service_tests.log").read_text())["benchmark"][1][
        "p95_ms"
    ]
    compare = csv("comparison.csv")
    incident = obj("incidents_log.json")
    runid = obj("incident_run.json")["run"]
    charts = []
    timing = []
    switches = []
    summary = []
    for z in rows:
        key = z["stage"]
        samples = t.loc[t.stage == key]
        details = csv(key + ".csv")
        assert len(details) == z["count"] and (details.code == 200).sum() == z["ok"]
        assert abs(np.percentile(details.ms, 95) - z["p95"]) < 1.0e-6
        assert z["count"] >= limits.min_requests and z["seconds"] >= (
            limits.warmup_seconds if key == "warmup" else limits.minimum_stage_seconds
        )
        summary.append(
            {
                "stage": key,
                "seconds": z["seconds"],
                "N": z["count"],
                "ok": z["ok"],
                "lost": z["lost"],
                "p50": z["p50"],
                "p95": z["p95"],
                "p99": z["p99"],
                "rps": z["rps"],
                "reject": z["rejected"],
            }
        )
        timing.append(
            {
                "stage": key,
                "max_gap_s": samples.timestamp.diff().max(),
                "observations": len(samples),
                "max_cpu": samples.cpu.max(),
                "max_ram": samples.ram.max(),
                "max_psi": samples.psi.max(),
            }
        )
        near = details.iloc[:50]
        switches.append(
            {
                "stage": key,
                "switch_s": z["switch_s"],
                "success": int((near.code == 200).sum()),
                "lost": int((near.code == 0).sum()),
                "version": details.version.iloc[-1],
            }
        )
        fig, axes = plt.subplots(
            4, 1, figsize=(12, 9), sharex=True, layout="constrained"
        )
        fig.suptitle(f"WDBC  /  {key}   •   {len(details)} запросов", fontsize=16)
        for ax, fields, ylabel in zip(
            axes,
            [["cpu", "ram"], ["p50", "p95", "p99"], ["rps"], ["psi", "reject"]],
            ["Система, %", "Время, мс", "Запросы / интервал", "PSI и доля отказов"],
        ):
            for field, color in zip(fields, ["#005f73", "#db721a", "#5777b4"]):
                ax.plot(
                    samples.elapsed, samples[field], label=field, color=color, lw=1.3
                )
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.16)
            ax.set_ylim(bottom=0)
            ax.legend(loc="upper right", ncols=len(fields))
        axes[0].set_ylim(0, 105)
        axes[-1].set_xlabel("Время с начала этапа, с")
        fig.savefig(p / (key + ".png"), dpi=115)
        plt.close(fig)
        charts.append(f"![{key}]({key}.png)")
    save(p / "switches.json", switches)
    (p / "alerts_sample.jsonl").write_bytes(
        (p / "stream_alerts.jsonl").read_bytes()
        + (p / "incident_alerts.jsonl").read_bytes()
    )
    alerts = [
        json.loads(line)
        for line in (p / "alerts_sample.jsonl").read_text(encoding="utf8").splitlines()
    ]
    drift = next(z for z in rows if z["stage"] == "drift")
    rollback = t.loc[(t.stage == "rollback") & (t.requests >= 512)].iloc[0]
    active = compare.drop_duplicates(["source", "model"])

    def value(src, model, col):
        return active.loc[(active.source == src) & (active.model == model), col].iloc[0]

    diffs = [
        value("synthetic", m, "recall") - value("real", m, "recall")
        for m in ["ML", "DL", "validator"]
    ]
    vals = active[
        [
            "source",
            "model",
            "accuracy",
            "recall",
            "precision",
            "AP",
            "ROC",
            "false_reject",
        ]
    ].fillna("—")
    body = f"""## Воспроизведение

[Установка в чистом окружении](install.log) · [Зависимости](../../requirements.lock) · [CLI](../../labcore/cli.py) · [Настройки](../../configs/drills.json)

Команды выполняются из корня после подготовки данных. Флаг --source принимает real или synthetic. Перед serve нужны обученные параметры выбранного источника. Мониторинг работает в отдельном терминале.

{table([{"задача": label, "пример": f"{key} --config configs/base.json --source " + ("synthetic" if key == "generate" else "real")} for key, label in zip(["train_ml", "train_dl", "train_validator", "generate", "evaluate", "serve", "monitor"], ["Регрессия", "Нейросеть", "Валидатор", "Данные", "Сквозная оценка", "API", "Мониторинг"])])}

## Одинаковый контрольный набор

[Сквозные прогоны](comparison.csv). Сравниваются реальные train и validation с их синтетической заменой из независимого бутстрэпа соответствующих частей. [Проверка пересечений](synthetic_split.json) сопоставляет все признаки до обучения. В count указано число исходных контрольных строк. Оригинальный test из 114 строк одинаков для классификаторов. Валидатор дополнительно получает 114 сдвинутых строк. Для него recall означает полноту отказов, positive — число отказов. Для классификаторов positive — число прогнозов редкого класса.

{table(vals)}

{table(compare[["source", "model", "seconds", "count", "positive", "run"]])}

На синтетике изменение recall составило для ML {diffs[0]:+.4f}, DL {diffs[1]:+.4f}, валидатора {diffs[2]:+.4f}. Повторные выборки меняют веса исходных наблюдений, поэтому меняются границы решений. Для каждого разбиения бутстрэп использовал только его собственные записи. На новых пациентах такой эксперимент ничего не гарантирует. При повторе программно сверены все метрики и счётчики, время исключено.

## 6. Эксплуатация под нагрузкой с дрейфом

[Измеритель](../../labcore/load.py) · [Сырые секунды](telemetry.csv) · [Сводка](load.json) · [Запись ×20](../../videos/load_x20.mp4) · MLflow `{rows[0]["run"]}`

Время измерено perf_counter от вызова HTTP до разбора JSON. Квантили вычислены по всем ответам этапа, RPS — отношение числа запросов к длительности. Потеря означает отсутствие ответа. Отказ валидатора возвращается внутри корректного HTTP 200. Для каждого этапа есть одноимённый CSV, где одна строка соответствует запросу.

{table(summary)}

База [ЛР 6](../LAB6/service_tests.log) {base:.3f} мс, предел p95 {limits.p95_multiplier * base:.3f} мс. Максимум на трёх чистых участках {max(z["p95"] for z in rows[1:4]):.3f} мс. Общая длительность {sum(z["seconds"] for z in rows) / 60:.2f} мин, всего {sum(z["count"] for z in rows)} запросов, потерь {sum(z["lost"] for z in rows)}.

ML и дрейф обрабатываются последовательно. На чистых DL-участках клиент выпускает конкурентные серии по числу логических процессоров, FastAPI распределяет вызовы через пул потоков. Для variable плановая частота меняется каждую минуту от 20 до 36 запросов/с с шагом 4, затем цикл повторяется. Телеметрия CPU и RAM относится ко всей машине. Интервал выборки измеряется по timestamp. В секундных графиках RPS показан как число ответов между отсчётами.

{table(timing)}

### Переключения

[Время переключения](switches.json) включает первый запуск запросов и подтверждение /promote либо /rollback. Для сравнимости взяты первые 50 запросов каждого этапа с момента отправки первой серии. Отдельная проверка переключений под нагрузкой приведена в ЛР 6.

{table(switches)}

Дрейф вводится с первой записи участка drift. Сдвиг каждого признака равен семи стандартным отклонениям. Контроль PSI среднего радиуса начинается после 512 строк, шаг 256. Первое срабатывание через {drift["first_alert_s"]:.3f} с. Доля отказов {drift["rejected"]:.3%}, принято чужеродных строк {int((csv("drift.csv").rejected == 0).sum())}. После возврата к исходной подаче и ML в первом полном окне PSI {rollback.psi:.4f}, порог 0,23. Возврат данных выполнен одновременно с откатом, поэтому нельзя приписать эффект одной замене модели.

{chr(10).join(charts)}

## 7. Отказоустойчивость

[Сценарии](../../labcore/incidents.py) · [Журнал испытаний](incidents_log.json) · [Запись ×10](../../videos/incidents_x10.mp4) · MLflow `{runid}`

В отдельном экземпляре на loopback измерялось время от остановки до первого неуспешного /health и до первого успешного после старта с теми же настройками. Допуск — один потерянный запрос из одной контрольной отправки в период недоступности. Пределы детекции и восстановления — 30 и 120 с. В C2 останавливается один процесс joblib на подготовке пакета, после чего сервис повторяет вычисление последовательно. C3 изменяет только копию чекпоинта. В C4 одно окно при 20 строках/с занимает 25,6 с. C5 проверяет ненулевой выход CLI до начала генерации.

{table([{"case": z["case"], "результат": z["result"]} for z in incident])}

### Оповещения

[Все поля журнала](alerts_sample.jsonl) · [Подавление](suppression.json) · [Логика](../../labcore/alerts.py). При возврате ниже порога эпизод закрывается. После остановки процесса joblib выдал предупреждение при очистке двух временных каталогов, уже отсутствовавших на диске. Доля промахов валидатора проверяется отдельным вводом контрольных значений. Это проверка маршрута сигнала, реальная полнота измерена на участке drift.

{table(alerts)}

## Выводы и ограничения

1. Ложные отрицательные ответы особенно важны для редкого класса. Перед переносом на новый источник нужна внешняя проверка полноты и калибровки.
2. Дрейф признаков выявлен по сильному сдвигу. Для слабых изменений нужно отдельно оценивать чувствительность нескольких окон.
3. Повреждённый кандидат отклонён до переключения. Проверка хеша защищает от случайной порчи, происхождение версии следует проверять отдельно.
4. Повтор пакета сохранил ответы после отказа исполнителя. При полном перезапуске единственного экземпляра зафиксирован разрыв, для устранения окна простоя потребуется резервный экземпляр.

[Чек-лист](defense_checklist.md) · [Манифест](artifacts_manifest.json)
"""
    report(8, "Сборка, нагрузка и восстановление", body)


if __name__ == "__main__":
    main()
