# Машинное обучение на данных WDBC · Вариант 03

[![CI](https://github.com/NikCLB/PythonMLLABS/actions/workflows/check.yml/badge.svg)](https://github.com/NikCLB/PythonMLLABS/actions/workflows/check.yml) · [Карточка варианта, данные и лицензия](variant.md) · [Настройки](configs/base.json)

Восемь лабораторных работ охватывают анализ данных, обучение и сравнение моделей, проверку входных данных, развёртывание сервиса и оценку его надёжности.

В [наборе WDBC](https://doi.org/10.24432/C5DW2B) 212 из 569 образцов относятся к злокачественным. Если все образцы отнести к доброкачественным, доля верных ответов составит 62,74 %, но модель пропустит все злокачественные образцы. Поэтому для положительного класса отдельно рассчитаны полнота, точность и средняя точность (AP). [Распределение классов](reports/LAB1/eda_stats.csv).

## Отчёты и результаты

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

**Испытания ЛР 8** · [Нагрузка ×20](videos/load_x20.mp4) · [Аварийные сценарии ×10](videos/incidents_x10.mp4) · [Контрольный запуск DL ×30](videos/retest_x30.mp4) · [Результаты повторных испытаний](reports/LAB8/direct/README.md)

[Общие измерения и базовая модель](reports/supplement.md) · [Выгрузка MLflow](reports/tracking.csv) · [Чек-лист и раскрытие ИИ](reports/LAB8/defense_checklist.md) · [Рецензия](review.md) · [Комментарий](critical_comment.md)

## Архивы лабораторных работ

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

Без CUDA можно установить обычный пакет через `uv pip install ".[dev]"`. Проверка паритета потребует доступного ускорителя. Все команды выполняются из корня. Повторные запуски выполняются в отдельной копии проекта, поскольку программы обновляют отчёты и модели.

## Повтор экспериментов

```powershell
python -m labcore.eda
python -m labcore.train 2 3 4
python -m labcore.memory
python -m pytest -q tests/test_generator.py --cov=labcore.generator --cov-report=term-missing --cov-fail-under=80 | Set-Content reports/LAB5/generator_tests.log -Encoding utf8
python -m labcore.synthetic
python -m labcore.cli
```

Сервис и монитор запускаются в отдельных терминалах командами `python -m labcore.service` и `python -m labcore.monitor`. Сервис доступен на 127.0.0.1:8133, монитор на 127.0.0.1:8134. После запуска обоих процессов проверки выполняются последовательно.

```powershell
python -m labcore.contracts
python -m labcore.drift
```

MLflow хранит эксперименты в локальном каталоге `mlruns/`, исключённом из Git по условиям курса. Идентификаторы в отчётах соответствуют исходным прогонам. Детерминизм проверяется по предсказаниям и метрикам. Время, аппаратная нагрузка и идентификаторы повторных запусков зависят от окружения.

## Нагрузка и аварийные проверки

Для полного прогона требуются свободные порты 8133 и 8134, отдельная копия проекта с установленными зависимостями и Chrome. Переменная окружения `CHROME` задаёт нестандартный путь к браузеру. Временные копии и журналы сохраняются в `runtime/`.

```powershell
python -m labcore.supplement
python -m labcore.trial
python -m labcore.incidents
python -m labcore.finalize
python -m labcore.supplement --audit
```

Первый нагрузочный сценарий занимает около 55 минут. Он создаёт сервисы на loopback, опрашивает их, пишет CSV и снимает панель. В инцидентах используется отдельный дочерний процесс на порту 8145. Аварийная остановка применяется исключительно к тестовому экземпляру и процессу локального пула. Изменяются только копии контрольных точек. Пороговые значения указаны в [drills.json](configs/drills.json).

## Воспроизводимость результатов

Повторная проверка использует сохранённые данные и модели. Команды выполняются из корня отдельной копии проекта.

```powershell
python -m labcore.recheck
python -m labcore.figures
python -m labcore.supplement --audit
```

[Команды из скринкастов](reports/LAB8/direct/commands.txt) сверяют результаты без повторного обучения. После изменения состава проекта манифест обновляется командой `python -m labcore.manifest --create` по списку файлов в индексе Git.

## Контроль версий и проверка кода

Ветки experiments и verification содержат историю экспериментов и повторной проверки. Для main требуется успешный статус tests. [Шаблон описания](.github/pull_request_template.md) и [настройки pre-commit](.pre-commit-config.yaml) включены в репозиторий. Участие OpenAI Codex и способы проверки результатов раскрыты в [чек-листе защиты](reports/LAB8/defense_checklist.md).
