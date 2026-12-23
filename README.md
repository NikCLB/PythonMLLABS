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

## Изменения

Рабочая ветка — experiments. Перед переносом изменений в main требуется успешный статус tests. [Шаблон описания](.github/pull_request_template.md) и [настройки pre-commit](.pre-commit-config.yaml) включены в репозиторий. Для подготовки кода, отчётов и автоматической записи проверок использован OpenAI Codex.

