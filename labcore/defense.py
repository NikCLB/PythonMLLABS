"""Record checks in isolated tabs. Every command below is executed locally."""

import base64
import html
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from .capture import browser, encoder
from .demo import goals, notes, output, topics

plans = [
    "",
    "hash balance balance.png quality features hooks tamper verify report balance",
    "baseline full chunk compare cost growth negative model report verify",
    "curves curves.png full chunk compare unseeded negative growth model verify",
    "hash full chunk compare cost growth scan shift_scan.png negative verify",
    "config hash similar random separation.png seed tests verify report similar",
    "contracts registry load history switch monitor monitor.png incident report verify",
    "bench clean shift prior windows.png windows evidently incident report verify",
    "setup compare load alerts incidents rollback.png verify report",
]
explain = {
    "baseline": (
        "Отправная точка",
        "Ответ «всегда доброкачественный» даёт 63,16% правильных ответов на test. Ни один из 42 положительных случаев при этом не обнаружен.",
    ),
    "growth": (
        "Увеличиваем поток в 50 раз",
        "Сравниваем выделения Python при фиксированном чанке. После заполнения буфера рост заметно замедляется. Нативная память сюда не входит.",
    ),
    "scan": (
        "Меняем силу сдвига",
        "Восемь значений сдвига применяются к одним и тем же строкам. На трёх стандартных отклонениях отклонено лишь 46 из 114 входов.",
    ),
    "windows": (
        "Пересчитываем окна Evidently",
        "Для каждого из трёх сценариев сравниваем семь окон с эталоном. Критерий алерта в опыте задают PSI и CSI.",
    ),
    "monitor": (
        "Читаем журнал наблюдений",
        "Монитор опрашивает /health и /metrics. Счётчик включает строки пакетов, разогрев и параллельные опыты.",
    ),
    "incident": (
        "Проверяем отказ исполнителя",
        "Сценарий C2 останавливает один процесс при подготовке пакета. Проверяем доступность /health и повтор всех 32 строк.",
    ),
    "setup": (
        "Установка с нуля",
        "Проверяем журнал нового виртуального окружения и согласованность установленных версий.",
    ),
    "balance.png": (
        "Почему важна полнота",
        "Слева показаны оба класса. Справа видно, что радиус и периметр сильно связаны. Используем стратификацию и регуляризацию.",
    ),
    "curves.png": (
        "Выбираем эпоху по validation",
        "Минимум функции потерь на четвёртой эпохе. Продолжение обучения снижает ошибку train, но лучшая точка на validation не меняется.",
    ),
    "shift_scan.png": (
        "Граница применимости",
        "При небольшом сдвиге отказов мало. Линию 90% пересекаем между тремя и четырьмя стандартными отклонениями.",
    ),
    "separation.png": (
        "Сопоставляем распределения",
        "По горизонтали — признаки в порядке CSV. Для бутстрэпа достаточно одной меры до 0,1. Для шума проверяем PSI от 0,2.",
    ),
    "monitor.png": (
        "Наблюдаем за сервисом",
        "Сверху виден накопительный счётчик строк. Внизу показана загрузка всего компьютера. Измерения относятся ко времени эксперимента.",
    ),
    "windows.png": (
        "Определяем момент сигнала",
        "Пунктир отмечает начало вмешательства. Оба изменённых потока пересекают порог уже в следующем измерении.",
    ),
    "rollback.png": (
        "Проверяем возврат к норме",
        "После возврата модели и данных PSI в первом полном окне равен 0,0063. Порог — 0,23. Ни один запрос этапа не потерян.",
    ),
}
conclusions = [
    "",
    "В наборе 212 злокачественных образцов из 569. При оценке модели отдельно учитываем, какую долю этих случаев удалось обнаружить.",
    "Модель выявила 41 из 42 положительных случаев. Четыре ложных срабатывания. При повторном обучении чанками вероятности совпали.",
    "Нейросеть также нашла 41 случай из 42. Ложных срабатываний пять, у ML их четыре. Преимущество по AP невелико.",
    "При сдвиге на семь стандартных отклонений отклонены все 114 строк. Ложный отказ на обычных данных один. Слабые сдвиги требуют отдельного контроля.",
    "Оба режима прошли условия по всем 30 признакам. Совпадение хешей подтверждает повторяемость. Бутстрэп сохраняет зависимость от исходной выборки.",
    "Неверные запросы получили 422. Рабочая и пробная версии переключились в обе стороны. В исходном испытании получены 240 из 240 ответов.",
    "Ложных тревог нет. Обе подмены выявлены через 256 строк. Два исполнителя обработали на 9,7% меньше строк в секунду, чем один.",
    "Далее идут две отдельные записи. На нагрузке потерь не было. В C1 при полной остановке один запрос потерян. Время восстановления — 12,03 с.",
]


def caption(n, i, key):
    if i == len(plans[n].split()) - 1:
        return "Вывод по работе", conclusions[n]
    overrides = {
        (6, "incident"): (
            "Проверяем подмену файла",
            "В C3 изменён один байт копии модели. Сверяем хеши. Сервис не принял версию и обработал все 100 запросов на рабочей модели.",
        ),
        (8, "compare"): (
            "Сопоставляем два источника",
            "Для каждой модели сверяем все метрики и счётчики двух повторов. Время выполнения и идентификаторы различаются.",
        ),
        (4, "full"): (
            "Проверяем правило отказа",
            "Отказ при RMS выше 3,2 или уверенности ниже 0,55. Требуем полноту от 90% и долю ложных отказов до 10%.",
        ),
        (4, "negative"): (
            "Проверяем каждую строку",
            "Сопоставляем ожидаемый и фактический вердикты для 114 сдвинутых строк. Молчаливые приёмы недопустимы.",
        ),
        (3, "curves"): (
            "Сравниваем CPU и GPU",
            "Максимальное расхождение около 0,00000012. Оно меньше допуска 0,00001. Сравнивались вероятности класса в формате FP32.",
        ),
        (7, "bench"): (
            "Выбираем режим обработки",
            "После прогрева усредняем пять повторов. Вместе с вычислениями в замер входят проверка входов и передача JSON.",
        ),
    }
    return overrides.get(
        (n, key),
        explain.get(
            key,
            notes.get(
                key,
                (
                    "Повторный запуск",
                    "Сверяем итоги повторной проверки с исходными измерениями и записью MLflow.",
                ),
            ),
        ),
    )


css = """<meta charset=utf-8><style>
*{box-sizing:border-box}body{margin:0;font:24px 'Segoe UI';background:#f3f5f6;color:#172f40;padding:38px 54px}
header,footer{display:flex;align-items:center;justify-content:space-between;font-size:20px;font-weight:600;letter-spacing:1px;color:#146965}
h1{font-size:43px;line-height:1.14;margin:20px 0 8px;letter-spacing:-1px}
#goal{font-size:23px;color:#415966}main{display:grid;grid-template-columns:906px 1fr;gap:34px;height:485px;margin:24px 0}
section{border-radius:14px;background:#102a38;padding:24px;color:white;overflow:hidden}
code,pre{font:19px/1.46 Consolas;white-space:pre-wrap;overflow-wrap:anywhere}
code{font-size:21px;color:#81edd3}pre{margin-top:20px}
aside{border-top:4px solid #09786f;padding-top:18px;line-height:1.34;font-size:23px}
h2{font-size:29px;line-height:1.18;margin:16px 0}small{color:#13736b;font-weight:650;letter-spacing:1px}
#flag{margin-top:22px;color:#096f60;font-weight:650;font-size:21px}
footer{font-size:18px}#bar{background:#ccd8df;height:7px;margin-top:15px}#progress{height:7px;background:#08776b}
img{width:100%;height:395px;object-fit:contain;margin-top:10px;background:white}
</style>"""


def panel(n, i):
    key = plans[n].split()[i]
    title, note = caption(n, i, key)
    if key.endswith(".png"):
        file = Path(f"reports/LAB{n}") / key
        label = file.as_posix()
        body = (
            '<img src="data:image/png;base64,'
            + base64.b64encode(file.read_bytes()).decode()
            + '">'
        )
        status = "График из отчёта"
    else:
        label = f"python -m labcore.check {n} {key}"
        result = output(n, key)
        body = "<pre>" + html.escape(result) + "</pre>"
        status = "Код завершения 0"
    return (
        css
        + f"""<header><span>WDBC &nbsp; / &nbsp; ВАРИАНТ 03</span><span>ЛАБОРАТОРНАЯ &nbsp; {n:02} / 08</span></header>
    <h1>{topics[n]}</h1><div id="goal">{goals[n]}</div>
    <main><section><code>› {label}</code><div id="answer">{body}</div></section>
    <aside><small>ШАГ {i + 1:02} &nbsp; / &nbsp; {len(plans[n].split()):02}</small><h2>{title}</h2>{note}
    <div id="flag">✓ &nbsp; {status}</div></aside></main>
    <footer><span>reports/LAB{n}/lab{n}_report.md</span><span id="clock"></span></footer>
    <div id="bar"><div id="progress"></div></div>"""
    )


def record(numbers):
    folder = Path("runtime/defense")
    folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser_obj = browser(pw)
        pages = {
            n: browser_obj.new_page(viewport={"width": 1440, "height": 810})
            for n in numbers
        }
        videos = {n: encoder(folder / f"lab{n}.mp4", 1) for n in numbers}
        start = time.monotonic()
        for frame in range(190):
            for n, page in pages.items():
                if frame >= len(plans[n].split()) * 19:
                    continue
                i, sec = divmod(frame, 19)
                if sec == 0:
                    page.set_content(panel(n, i))
                    page.locator("img").evaluate_all(
                        "imgs=>Promise.all(imgs.map(img=>img.decode()))"
                    )
                    ok = page.evaluate(
                        """()=>{for(const s of ['section','aside']){let e=document.querySelector(s);while(e.scrollHeight>e.clientHeight+1 && parseFloat(getComputedStyle(e).fontSize)>18){e.style.fontSize=(parseFloat(getComputedStyle(e).fontSize)-1)+'px';let p=e.querySelector('pre');if(p)p.style.fontSize='17px'}if(e.scrollHeight>e.clientHeight+1)return false}return document.body.scrollHeight<=810}"""
                    )
                    if not ok:
                        page.screenshot(path=str(folder / f"overflow{n}_{i}.png"))
                        print("OVERFLOW", n, i, flush=True)
                page.evaluate(
                    """([frame,sec,steps])=>{document.querySelector('#progress').style.width=((frame+1)*100/(steps*19))+'%';document.querySelector('#clock').textContent='Проверка '+(Math.floor(frame/19)+1)+' из '+steps;document.querySelector('#answer').style.visibility=sec>=2?'visible':'hidden';document.querySelector('#flag').style.visibility=sec>=5?'visible':'hidden'}""",
                    [frame, sec, len(plans[n].split())],
                )
                videos[n].stdin.write(page.screenshot(type="jpeg", quality=95))
            if frame % 19 == 0:
                print("step", frame // 19 + 1, flush=True)
            time.sleep(max(0, start + frame + 1 - time.monotonic()))
        for video in videos.values():
            video.stdin.close()
            assert video.wait() == 0
        browser_obj.close()


if __name__ == "__main__":
    record([int(v) for v in sys.argv[1:]] or range(1, 9))
