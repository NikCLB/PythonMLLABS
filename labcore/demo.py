"""Record live CLI acceptance checks in a dedicated browser panel."""

import os
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from .capture import browser, encoder

topics = [
    "",
    "Качество данных и баланс классов",
    "Логистическая регрессия",
    "Нейронная сеть и паритет устройств",
    "Валидатор входных данных",
    "Генерация синтетических данных",
    "Переключение моделей в FastAPI",
    "Параллельный инференс и дрейф",
    "Сквозное испытание системы",
]
actions = [
    "",
    "files hash balance quality features hooks tamper report",
    "hash full chunk compare cost negative model report",
    "full chunk curves unseeded compare cost model report",
    "hash full chunk compare cost negative model report",
    "files config similar random seed tests hash report",
    "files contracts registry load switch history hash report",
    "files bench clean shift prior evidently hash report",
    "hash compare load alerts incidents manifest files report",
]
notes = {
    "files": (
        "Проверяем комплект",
        "Список читается с диска. Для каждого файла проверяем, что его размер больше нуля.",
    ),
    "hash": (
        "Сверяем входные данные",
        "Повторно вычисляем SHA-256. Проверяем исходный файл и разбиение train, validation и test по манифесту ЛР 1.",
    ),
    "balance": (
        "Выбираем целевой класс",
        "Положительная метка означает злокачественный образец. При таком соотношении классов важно измерять полноту.",
    ),
    "quality": (
        "Ищем аномальные значения",
        "High — суммарное число ячеек за верхней границей по межквартильному размаху. Эти наблюдения оставлены в выборке.",
    ),
    "features": (
        "Измеряем связь с меткой",
        "Сортируем признаки по модулю корреляции. Несколько близких характеристик размера дают сходный сигнал.",
    ),
    "hooks": (
        "Проверяем журнал pre-commit",
        "Находим три независимых отказа. В проверке секрета использована искусственная строка.",
    ),
    "tamper": (
        "Проверяем реакцию на подмену",
        "Добавляем один байт в копию данных в памяти. Даже такое изменение должно нарушить совпадение хешей.",
    ),
    "full": (
        "Измеряем качество на test",
        "Прочитаем метрики полного режима. Recall показывает, какая доля положительных примеров обнаружена.",
    ),
    "chunk": (
        "Проверяем чтение с диска",
        "Читаем результат потоковой обработки. При одинаковом порядке порций ожидаем совпадение с полным режимом.",
    ),
    "compare": (
        "Сопоставляем результаты",
        "Сравнение выполняется программно по таблице метрик. Отдельно проверяем повтор с фиксированным зерном.",
    ),
    "cost": (
        "Сравниваем затраты",
        "Время указано в секундах. Пик tracemalloc отражает выделения Python. На малом наборе заметны расходы самого загрузчика.",
    ),
    "negative": (
        "Проверяем отказы",
        "Открываем журнал намеренно внесённых ошибок. Если ожидаемого отказа нет, проверка завершится ошибкой.",
    ),
    "model": (
        "Сверяем сохранённые параметры",
        "Вычисляем SHA-256 файла модели и находим его в отчёте. Так связываем конкретную версию с измерениями.",
    ),
    "curves": (
        "Проверяем остановку и CUDA",
        "Ищем минимум потерь на validation. Для паритета устройств сравниваем максимальную разницу вероятностей с допуском 0,00001.",
    ),
    "unseeded": (
        "Снимаем фиксацию зерна",
        "Оцениваем контрольный прогон с новой инициализацией. Даже близкие итоговые метрики допускают разные вероятности.",
    ),
    "config": (
        "Читаем настройки генератора",
        "Проверяем размер и зерно. Prior меняет долю класса, shift сдвигает признаки, flip инвертирует метки.",
    ),
    "similar": (
        "Проверяем бутстрэп по классам",
        "Сравниваем с train. Хотя бы одна из мер PSI и KS должна быть не выше 0,1 для 80% признаков или более.",
    ),
    "random": (
        "Проверяем независимый шум",
        "В режиме случайных данных ожидается заметное отличие. Минимум половина признаков должна иметь PSI от 0,2.",
    ),
    "seed": (
        "Сверяем повторы генерации",
        "Хеш реально записанного CSV должен совпасть с хешами обоих прогонов для соответствующего режима.",
    ),
    "tests": (
        "Читаем результат pytest-cov",
        "Сверяем долю выполненных строк кода генератора с порогом 80%. Проверки затрагивают каждую настройку дрейфа.",
    ),
    "contracts": (
        "Сверяем коды HTTP",
        "Сопоставляем правильный запрос и три нарушения схемы. Для отказов проверяем объяснения Pydantic.",
    ),
    "registry": (
        "Проверяем реестр версий",
        "Сопоставляем хеши двух файлов с реестром. Повреждённая версия не должна попасть в обслуживание.",
    ),
    "load": (
        "Проверяем нагрузочный журнал",
        "Сопоставляем число успешных ответов и отправленных запросов. p95 показывает задержку, в которую укладывается 95% запросов.",
    ),
    "switch": (
        "Проверяем смену версии",
        "Подсчитываем ответы обеих версий во время продвижения и отката. Проверяем код каждого ответа.",
    ),
    "history": (
        "Восстанавливаем порядок событий",
        "В конце журнала должны быть переход к нейросети и возврат к исходной модели. Причина drill обозначает испытание под нагрузкой.",
    ),
    "bench": (
        "Сравниваем число исполнителей",
        "Исключаем прогрев. Для этого небольшого набора подготовка JSON и запуск потоков могут занять больше времени, чем само предсказание.",
    ),
    "clean": (
        "Измеряем ложные срабатывания",
        "Проверяем каждое окно без вмешательства. В последнем столбце показано, превысил ли PSI или CSI установленный порог.",
    ),
    "shift": (
        "Сдвигаем средние признаков",
        "После строки 1024 меняем распределение входов. Первый сигнал должен появиться не позднее конца следующего полного окна.",
    ),
    "prior": (
        "Меняем долю класса",
        "Сравниваем распределение предсказаний по CSI. Превышение в соседних окнах относится к одному эпизоду дрейфа.",
    ),
    "evidently": (
        "Открываем отчёт Evidently",
        "Читаем машиночитаемый отчёт. Помимо оконных показателей отдельно проверены распределения признаков и прогноза.",
    ),
    "alerts": (
        "Проверяем сигналы мониторинга",
        "Для каждого события журнал сохраняет значение, порог, уровень и действие. Повторы одного активного события подавляются.",
    ),
    "incidents": (
        "Проверяем восстановление",
        "Сводим результаты пяти сценариев. Подробные времена восстановления и счётчики находятся в журнале инцидентов.",
    ),
    "manifest": (
        "Сверяем комплект по SHA-256",
        "Пересчитываем хеши всех перечисленных файлов. Изменение любого из них прервёт проверку.",
    ),
    "report": (
        "Связываем проверку с отчётом",
        "Открываем итоговый Markdown и извлекаем ссылки на эксперименты MLflow. Хеш ниже идентифицирует прочитанную версию отчёта.",
    ),
}
goals = [
    "",
    "Проверить дисбаланс и защиту репозитория",
    "Сравнить обучение в памяти и чанками",
    "Проверить обучение MLP и повторяемость",
    "Измерить полноту и ложные отказы",
    "Проверить два режима генератора",
    "Проверить HTTP-контракты и откат",
    "Измерить скорость и задержку детекции",
    "Проверить надёжность и восстановление",
]


def output(n, act):
    return subprocess.check_output(
        [sys.executable, "-m", "labcore.check", str(n), act],
        encoding="utf8",
        env=os.environ | {"PYTHONUTF8": "1"},
    )


def record(n, b):
    path = Path("videos")
    path.mkdir(exist_ok=True)
    page = b.new_page(viewport={"width": 1440, "height": 810})
    page.set_content("""<meta charset=utf-8><style>
body{background:#f2f4ef;color:#102c33;font:23px 'Segoe UI';margin:42px 58px}
header,footer{display:flex;justify-content:space-between;align-items:center;font-weight:600;font-size:20px;letter-spacing:1px;color:#14685e}
h1{font-size:42px;margin:18px 0 4px}h2{font-size:30px;margin:15px 0 8px}
#goal{color:#53666b}main{display:grid;grid-template-columns:940px auto;gap:36px;margin-top:26px;height:486px}
section{background:#102a34;border-radius:14px;padding:28px;color:#f0f8fc}code,pre{font:19px/1.47 Consolas;white-space:pre-wrap;overflow-wrap:anywhere}
code{color:#72e9c2}pre{margin:20px 0}article{border-top:3px solid #1e7666;padding-top:18px;line-height:1.38}
small{color:#147563;font-weight:700}#status{font-weight:650;color:#186758;margin-top:24px}footer{margin-top:26px;font-size:18px}progress{width:100%;accent-color:#12836b;height:10px}
</style><header><span>WDBC &nbsp; / &nbsp; ВАРИАНТ 03</span><span id="lab"></span></header><h1></h1><div id="goal"></div><main><section><code></code><pre></pre></section><article><small></small><h2></h2><div id="note"></div><div id="status"></div></article></main><footer><span id="src"></span><span id="time"></span></footer><progress max="192"></progress>""")

    def put(key, s):
        page.locator(key).evaluate("(el, text)=>el.textContent=text", s)

    put("#lab", f"ЛАБОРАТОРНАЯ {n:02}  /  08")
    put("h1", topics[n])
    put("#goal", goals[n])
    put("#src", f"reports/LAB{n}/lab{n}_report.md")
    video = encoder(path / f"lab{n}.mp4", 2)
    t = time.monotonic()
    for i, act in enumerate(actions[n].split()):
        title, note = notes[act]
        if n == 8 and act == "compare":
            note = "Проверяем повторы ML на реальных и синтетических данных. Для обоих источников использован один контрольный набор."
        if n == 4 and act == "full":
            note = "Положительным исходом считается отказ чужеродному входу. Цель — полнота от 90% при ложных отказах до 10%."
        put("small", f"ПРОВЕРКА   {i + 1} / 8")
        put("h2", title)
        put("#note", note)
        put("#status", "")
        put("pre", "")
        command = f"python -m labcore.check {n} {act}"
        for j in range(48):
            frame = i * 48 + j
            if j <= 5:
                put("code", "› " + command[: (j + 1) * 6] + (" ▏" if j < 5 else ""))
            if j == 6:
                result = output(n, act).splitlines()
                if len(result) > 12:
                    result = result[:11] + [f"… Всего строк {len(result)}"]
            if 6 <= j <= 19:
                put("pre", "\n".join(result[: j - 5]))
            if j == 21:
                put("#status", "✓  Проверка пройдена")
            put("#time", f"{frame // 120:02}:{frame // 2 % 60:02}   /   03:12")
            page.locator("progress").evaluate("(el,t)=>el.value=t", frame / 2)
            video.stdin.write(page.screenshot(type="jpeg", quality=94))
            time.sleep(max(0, t + (frame + 1) / 2 - time.monotonic()))
    video.stdin.close()
    assert video.wait() == 0
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        b = browser(pw)
        for num in sys.argv[1:]:
            record(int(num), b)
        b.close()
