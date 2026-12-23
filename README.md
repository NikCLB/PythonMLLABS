# Вариант 03 · Дисбаланс классов в WDBC

[![CI](https://github.com/NikCLB/PythonMLLABS/actions/workflows/check.yml/badge.svg)](https://github.com/NikCLB/PythonMLLABS/actions/workflows/check.yml) · [Карточка варианта, данные и лицензия](variant.md) · [Настройки](configs/base.json)

В [данных UCI](https://doi.org/10.24432/C5DW2B) 212 из 569 наблюдений относятся к редкому классу. При постоянном выборе частого класса accuracy равна 62,74%, а полнота редкого класса нулевая. Поэтому в отчётах отдельно показаны recall, precision и AP. [Расчёт долей](reports/LAB1/eda_stats.csv).

| ЛР | Отчёт | Артефакты | Видео |
|---:|---|---|---|
| 1 | [EDA и контроль коммитов](reports/LAB1/lab1_report.md) | [Комплект](reports/LAB1/) | [Скринкаст](videos/lab1.mp4) |
| 2 | [Логистическая регрессия](reports/LAB2/lab2_report.md) | [Комплект](reports/LAB2/) | [Скринкаст](videos/lab2.mp4) |
| 3 | [Нейронная сеть](reports/LAB3/lab3_report.md) | [Комплект](reports/LAB3/) | [Скринкаст](videos/lab3.mp4) |
| 4 | [Валидатор](reports/LAB4/lab4_report.md) | [Комплект](reports/LAB4/) | [Скринкаст](videos/lab4.mp4) |
| 5 | [Синтетические данные](reports/LAB5/lab5_report.md) | [Комплект](reports/LAB5/) | [Скринкаст](videos/lab5.mp4) |
| 6 | [FastAPI и переключение](reports/LAB6/lab6_report.md) | [Комплект](reports/LAB6/) | [Скринкаст](videos/lab6.mp4) |
| 7 | [Параллелизм и дрейф](reports/LAB7/lab7_report.md) | [Комплект](reports/LAB7/) | [Скринкаст](videos/lab7.mp4) |
| 8 | [Сборка, нагрузка и отказы](reports/LAB8/lab8_report.md) | [Комплект](reports/LAB8/) | [Скринкаст](videos/lab8.mp4) |

**ЛР 8.** В итоговую запись вошли проверки и три записи повторных испытаний. Отдельные файлы — [нагрузка ×20](videos/load_x20.mp4), [отказы ×10](videos/incidents_x10.mp4) и [контроль DL ×30](videos/retest_x30.mp4). Все одиннадцать видео сняты с окон Windows Console Host через FFmpeg gdigrab. Команды запускаются автоматически из CMD. Пояснения даны на экране без озвучки. [Сводка повторного испытания и исходные журналы](reports/LAB8/direct/README.md).

[Общие измерения и базовая модель](reports/supplement.md) · [Выгрузка MLflow](reports/tracking.csv) · [Чек-лист и раскрытие ИИ](reports/LAB8/defense_checklist.md) · [Рецензия](review.md) · [Комментарий](critical_comment.md)

## Архивы для сдачи

[ЛР 1](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB1.zip) · [ЛР 2](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB2.zip) · [ЛР 3](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB3.zip) · [ЛР 4](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB4.zip) · [ЛР 5](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB5.zip) · [ЛР 6](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB6.zip) · [ЛР 7](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB7.zip) · [ЛР 8](https://github.com/NikCLB/PythonMLLABS/raw/refs/heads/packages/LAB8.zip)

Каждый ZIP содержит отчёт, обязательные артефакты своей работы, видео, рецензию и комментарий. Для ЛР 8 приложен полный проект, поскольку её манифест проверяет все восемь работ. [Сверка требований](audit.md).

## Быстрая проверка

Из корня репозитория с Python 3.12. Команды ниже читают артефакты без переобучения и без внешних библиотек.

```powershell
python -m labcore.check 1 hash
python -m labcore.check 2 compare
python -m labcore.check 3 curves
python -m labcore.check 4 negative
python -m labcore.check 5 seed
python -m labcore.check 6 switch
python -m labcore.check 7 shift
python -m labcore.check 8 incidents
python -m labcore.manifest
```

## Окружение

На Windows использованы Python 3.12, PyTorch 2.8.0 с CUDA 12.6 и локальный файловый трекинг MLflow. Точные версии приведены в [requirements.lock](requirements.lock), установка проверена в [чистом окружении](reports/LAB8/install.log). Команды для PowerShell при установленном uv и Python 3.12 приведены ниже.

```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.8.0+cu126 --index https://download.pytorch.org/whl/cu126
Get-Content requirements.lock | Where-Object { $_ -notmatch '^torch==' } | uv pip install -r -
uv pip install --no-deps .
$env:MPLBACKEND = "Agg"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
pre-commit install
python -m pytest -q
```

Без CUDA можно установить обычный пакет через `uv pip install ".[dev]"`. Проверка паритета потребует доступного ускорителя. Все команды выполняются из корня. Для повторных запусков используйте отдельный клон, поскольку программы обновляют отчёты и модели, а время и идентификаторы экспериментов меняются.

## Повтор экспериментов

```powershell
python -m labcore.eda
python -m labcore.train 2 3 4
python -m labcore.memory
python -m pytest -q tests/test_generator.py --cov=labcore.generator --cov-report=term-missing --cov-fail-under=80 | Set-Content reports/LAB5/generator_tests.log -Encoding utf8
python -m labcore.synthetic
python -m labcore.cli
```

Для проверки сервиса запустите `python -m labcore.service`, в другом терминале — `python -m labcore.monitor`. Затем выполните `python -m labcore.contracts` и `python -m labcore.drift`. API слушает только 127.0.0.1 на порту 8133, монитор использует 8134. Удалённое развёртывание без авторизации для этих демонстрационных сервисов не предусмотрено.

MLflow хранит эксперименты в локальном каталоге `mlruns/`, исключённом из Git по условиям курса. Идентификаторы в отчётах соответствуют исходным прогонам. Детерминизм проверяется по предсказаниям и метрикам. Время, аппаратная нагрузка и идентификаторы повторных запусков зависят от окружения.

## Нагрузка и аварийные проверки

Остановите экземпляры 8133 и 8134 от короткого теста перед полным прогоном. В отдельном клоне с установленными зависимостями и Chrome запустите следующие команды. Для другого расположения Chrome задайте переменную CHROME с путём к исполняемому файлу. Каталог runtime хранит временные копии и журналы.

```powershell
python -m labcore.supplement
python -m labcore.trial
python -m labcore.incidents
python -m labcore.finalize
python -m labcore.supplement --audit
```

Первый нагрузочный сценарий занимает около 55 минут. Он создаёт сервисы на loopback, опрашивает их, пишет CSV и снимает панель. В инцидентах используется отдельный дочерний процесс на порту 8145. Аварийная остановка применяется исключительно к тестовому экземпляру и процессу локального пула. Изменяются только копии контрольных точек. Пороговые значения указаны в [drills.json](configs/drills.json).

## Повторная проверка и запись демонстраций

В отдельном клоне выполните команды из корня проекта. Повторная проверка использует сохранённые исходные данные и модели. Выгрузка MLflow отражает доступные локальные прогоны. Исходные идентификаторы при новом обучении изменятся.

```powershell
python -m labcore.recheck
python -m labcore.figures
python -m labcore.supplement --audit
```

[Команды проверок](reports/LAB8/direct/commands.txt) можно повторить из корня проекта. В ЛР 8 сначала сверяются результаты исходного отчёта, затем показаны отдельные повторные испытания под нагрузкой и при отказах. Браузерный режим модулей trial, defense и assemble для опубликованных видео не использовался. После добавления итоговых файлов в индекс Git манифест обновляется командой `python -m labcore.manifest --create`. Собственный файл манифеста исключён из хеширования.

## Изменения

Ветки experiments и verification содержат историю экспериментов и повторной проверки. Для main требуется успешный статус tests. [Шаблон описания](.github/pull_request_template.md) и [настройки pre-commit](.pre-commit-config.yaml) включены в репозиторий. Участие OpenAI Codex и способы проверки результатов раскрыты в [чек-листе защиты](reports/LAB8/defense_checklist.md).
