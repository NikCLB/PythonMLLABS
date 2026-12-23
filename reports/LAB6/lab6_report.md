# ЛР 6. Смена моделей под нагрузкой

Вариант 03 · 2026-12-23 · Автор скрыт по запросу

Код `d447419d186ecd092ac0572c739837ee77a50285` · SHA-256 исходных данных `ff5fc1f247213db5fd49539610bcd5a98033bbd0307524fde3127251752aa073`

[Конфигурация](../../configs/base.json) · [Манифест данных](../LAB1/hash_manifest.json)

[Контракты](../../labcore/contracts.py) · [Сервис](../../labcore/service.py) · MLflow `37c073c9411745f38aeee2a85a8d3903`

Input.x содержит 30 чисел от 0 до 100000. Output возвращает version, probability и rejected. Batch задаёт rows и workers. Для переключения нужны version и reason. GET возвращает состояние, счётчики или реестр.

| case     |   status | explanation                                |
|:---------|---------:|:-------------------------------------------|
| норма    |      200 | ok                                         |
| нет поля |      422 | Field required                             |
| тип      |      422 | Input should be a valid number             |
| диапазон |      422 | Input should be greater than or equal to 0 |

| path           | method   |   success |   p95_ms |
|:---------------|:---------|----------:|---------:|
| /health        | GET      |       100 |   16.065 |
| /predict       | POST     |       100 |   21.309 |
| /metrics       | GET      |       100 |   19.303 |
| /models        | GET      |       100 |   19.697 |
| /promote       | POST     |       100 |   20.354 |
| /rollback      | POST     |       100 |   17.803 |
| /predict/batch | POST     |       100 |   74.506 |

Прямые HTTP-запросы через loopback, 12 клиентских потоков. Для ЛР 8 база p95 — 21.309 мс, предел 31.964 мс. Продвижение DL и откат к ML выполнены при обработке 240 запросов. Ответы по версиям {'ml': 120, 'dl': 120}. Все получили HTTP 200, потерь нет. Атомарная замена ссылки сохраняет уже начатые запросы. [Журнал](service_tests.log) · [Реестр](registry.json)

Отдельный [монитор](../../labcore/monitor.py) опрашивает сервис раз в секунду. На порту 8134 доступны /status и /graph. Контроль подмены файла включён в C3 ЛР 8.
