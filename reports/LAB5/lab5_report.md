# ЛР 5. Синтетические данные

Вариант 03 · 2026-12-23 · Автор — [владелец учебного репозитория](https://github.com/NikCLB/PythonMLLABS)

Код `4af7cbe47cb00fc5264641858ddb70cd19e0a2d8` · SHA-256 исходных данных `ff5fc1f247213db5fd49539610bcd5a98033bbd0307524fde3127251752aa073`

**Цель.** Проверить два режима генератора. [Скринкаст итоговой проверки](../../videos/lab5.mp4)

[Конфигурация](../../configs/base.json) · [Манифест данных](../LAB1/hash_manifest.json)

[Код](../../labcore/generator.py) · [Расчёт](../../labcore/synthetic.py) · [Схема](../../labcore/base.py)

Из train берём строки с возвращением внутри класса либо независимый равномерный шум между минимумом и максимумом столбца. В конфигурации size задаёт объём, prior — долю положительных, shift — сдвиг в стандартных отклонениях, flip — вероятность инверсии метки. Выход повторяет схему train.

| mode    |   share |   positive | run                              | sha                                                              |
|:--------|--------:|-----------:|:---------------------------------|:-----------------------------------------------------------------|
| similar |       1 |    0.37378 | c41d98c39ea74ffda590d05b7a7f082a | b77cc5c40c748a98d069ed4db3d0c86a0bafbee838b843a188dfcd32a36aeb31 |
| similar |       1 |    0.37378 | 1adf76019b484353a46ad6832a824a70 | b77cc5c40c748a98d069ed4db3d0c86a0bafbee838b843a188dfcd32a36aeb31 |
| random  |       1 |    0.37378 | 037699b55d2343dea77f912886778aab | 3dc5050c4c1cd58a01e65f3d7de7a5a5cc3f2174e15d7cab3211f1a6ca4514e8 |
| random  |       1 |    0.37378 | e147e86785c5471eb707af409a181a23 | 3dc5050c4c1cd58a01e65f3d7de7a5a5cc3f2174e15d7cab3211f1a6ca4514e8 |

Для similar доля признаков с PSI или KS ≤ 0.1 равна 100.0% при цели ≥ 80%. Для random доля PSI ≥ 0.2 равна 100.0% при цели ≥ 50%. Повторы совпали побайтово. Бутстрэп сохраняет зависимости, но не добавляет независимых наблюдений. PSI использует децили train и сглаживание 0.5.

| mode    | feature                 |        real |    generated |        PSI |        KS |
|:--------|:------------------------|------------:|-------------:|-----------:|----------:|
| similar | mean radius             |  14.023     |   14.085     | 0.0022902  | 0.010636  |
| similar | mean texture            |  19.689     |   19.656     | 0.0021888  | 0.0087361 |
| similar | mean perimeter          |  91.2       |   91.624     | 0.0025333  | 0.011363  |
| similar | mean area               | 646.28      |  654.25      | 0.0022016  | 0.010395  |
| similar | mean smoothness         |   0.095537  |    0.095372  | 0.0017401  | 0.011775  |
| similar | mean compactness        |   0.10125   |    0.10159   | 0.0020034  | 0.0084261 |
| similar | mean concavity          |   0.085937  |    0.087744  | 0.0032052  | 0.014537  |
| similar | mean concave points     |   0.047288  |    0.047851  | 0.00215    | 0.010398  |
| similar | mean symmetry           |   0.18016   |    0.18012   | 0.0039036  | 0.012915  |
| similar | mean fractal dimension  |   0.062561  |    0.062593  | 0.0018547  | 0.009732  |
| similar | radius error            |   0.40115   |    0.40722   | 0.0048932  | 0.014595  |
| similar | texture error           |   1.252     |    1.2485    | 0.0020147  | 0.010701  |
| similar | perimeter error         |   2.8654    |    2.9162    | 0.0027483  | 0.012605  |
| similar | area error              |  39.934     |   41.209     | 0.0017551  | 0.012813  |
| similar | smoothness error        |   0.0070189 |    0.0070084 | 0.0025733  | 0.007118  |
| similar | compactness error       |   0.02533   |    0.025701  | 0.0034182  | 0.019136  |
| similar | concavity error         |   0.031256  |    0.032162  | 0.0017678  | 0.015414  |
| similar | concave points error    |   0.011648  |    0.011813  | 0.0020511  | 0.015185  |
| similar | symmetry error          |   0.020271  |    0.020343  | 0.0029779  | 0.012203  |
| similar | fractal dimension error |   0.0037964 |    0.003848  | 0.0034207  | 0.019191  |
| similar | worst radius            |  16.096     |   16.175     | 0.0035501  | 0.010102  |
| similar | worst texture           |  26.253     |   26.148     | 0.0011401  | 0.011924  |
| similar | worst perimeter         | 106.06      |  106.62      | 0.0023268  | 0.013696  |
| similar | worst area              | 861.81      |  873.96      | 0.0026271  | 0.010593  |
| similar | worst smoothness        |   0.13129   |    0.13081   | 0.0011991  | 0.018148  |
| similar | worst compactness       |   0.25015   |    0.25081   | 0.00052908 | 0.0080702 |
| similar | worst concavity         |   0.26577   |    0.26817   | 0.00097648 | 0.0092995 |
| similar | worst concave points    |   0.11148   |    0.11227   | 0.0019148  | 0.010799  |
| similar | worst symmetry          |   0.28665   |    0.28578   | 0.0022704  | 0.012237  |
| similar | worst fractal dimension |   0.08377   |    0.083749  | 0.00064978 | 0.007098  |
| similar | y                       |   0.37243   |    0.37378   | 4.3009e-06 | 0.0013453 |
| random  | mean radius             |  14.023     |   17.647     | 0.89356    | 0.36549   |
| random  | mean texture            |  19.689     |   25.17      | 1.0205     | 0.402     |
| random  | mean perimeter          |  91.2       |  117.25      | 0.91764    | 0.37307   |
| random  | mean area               | 646.28      | 1318.3       | 1.4414     | 0.50244   |
| random  | mean smoothness         |   0.095537  |    0.096011  | 0.76573    | 0.2211    |
| random  | mean compactness        |   0.10125   |    0.14483   | 0.71569    | 0.34234   |
| random  | mean concavity          |   0.085937  |    0.21363   | 1.2776     | 0.47302   |
| random  | mean concave points     |   0.047288  |    0.094638  | 1.0051     | 0.39539   |
| random  | mean symmetry           |   0.18016   |    0.18831   | 0.64862    | 0.24234   |
| random  | mean fractal dimension  |   0.062561  |    0.072925  | 1.2076     | 0.45691   |
| random  | radius error            |   0.40115   |    1.4838    | 2.6212     | 0.68739   |
| random  | texture error           |   1.252     |    2.6727    | 1.7247     | 0.58122   |
| random  | perimeter error         |   2.8654    |   11.289     | 2.6813     | 0.70206   |
| random  | area error              |  39.934     |  271.78      | 3.4069     | 0.75721   |
| random  | smoothness error        |   0.0070189 |    0.011569  | 1.3222     | 0.45402   |
| random  | compactness error       |   0.02533   |    0.067858  | 1.7068     | 0.56751   |
| random  | concavity error         |   0.031256  |    0.19711   | 2.9983     | 0.76995   |
| random  | concave points error    |   0.011648  |    0.026471  | 1.7283     | 0.55827   |
| random  | symmetry error          |   0.020271  |    0.034604  | 1.4509     | 0.49915   |
| random  | fractal dimension error |   0.0037964 |    0.015392  | 2.7633     | 0.73527   |
| random  | worst radius            |  16.096     |   22.076     | 0.99234    | 0.4016    |
| random  | worst texture           |  26.253     |   30.987     | 0.70208    | 0.30776   |
| random  | worst perimeter         | 106.06      |  151.48      | 1.0853     | 0.41265   |
| random  | worst area              | 861.81      | 2200.5       | 1.7089     | 0.54696   |
| random  | worst smoothness        |   0.13129   |    0.14495   | 0.81364    | 0.30531   |
| random  | worst compactness       |   0.25015   |    0.546     | 1.4592     | 0.5253    |
| random  | worst concavity         |   0.26577   |    0.587     | 1.1501     | 0.46469   |
| random  | worst concave points    |   0.11148   |    0.14504   | 0.3454     | 0.20249   |
| random  | worst symmetry          |   0.28665   |    0.33776   | 0.96428    | 0.37097   |
| random  | worst fractal dimension |   0.08377   |    0.13111   | 1.7781     | 0.57169   |
| random  | y                       |   0.37243   |    0.37378   | 4.3009e-06 | 0.0013453 |

## Покрытие и проверки
```
..                                                                       [100%]
=============================== tests coverage ================================
______________ coverage: platform win32, python 3.12.16-final-0 _______________

Name                   Stmts   Miss  Cover   Missing
----------------------------------------------------
labcore\generator.py      22      0   100%
----------------------------------------------------
TOTAL                     22      0   100%
Required test coverage of 80% reached. Total coverage: 100.00%
2 passed in 7.97s

```

## Повторная проверка

[Результат](verification.json) · [Код](../../labcore/recheck.py) · версия 5349507 · MLflow `a5769f1a4bbd4cb49d1ecd5daa811abc`

Две дополнительные генерации в каждом режиме совпали с сохранёнными CSV по SHA-256. [Повторный прогон тестов](regression.log) подтвердил 100% покрытия генератора. На графике над каждым набором указан режим, по оси X использован порядок столбцов [таблицы](synthetic_metrics.csv) без целевой переменной.

![Сравнение с порогами по 30 признакам](separation.png)
