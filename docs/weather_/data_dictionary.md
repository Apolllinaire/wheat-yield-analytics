# Словарь данных

## `data/interim/daily_weather.csv`

Очищенные суточные ряды, ключ `(region_id, date, source_id)`.

| Колонка | Тип | Единица | Описание |
|---|---|---|---|
| `region_id` | int | — | ID региона из `regions` |
| `region` | str | — | Название региона |
| `source_id` | int | — | 1 — NASA POWER, 2 — ERA5 (Open-Meteo) |
| `date` | date | ГГГГ-ММ-ДД | Календарная дата |
| `tmean` | float | °C | Среднесуточная температура |
| `tmin` | float | °C | Минимальная температура |
| `tmax` | float | °C | Максимальная температура |
| `precip` | float | мм/сут | Суточные осадки |

Пропуски оставлены как пустые значения; в текущей выгрузке их нет.

## `data/processed/season_features.csv`

Сезонные признаки, ключ `(region_id, year, source_id)`, 300 строк.

| Колонка | Тип | Единица | Описание |
|---|---|---|---|
| `region_id` | int | — | ID региона |
| `region` | str | — | Название региона |
| `district` | str | — | ЮФО / ЦФО |
| `year` | int | год | Год урожая (календарный год мая–июня) |
| `source_id` | int | — | Источник погоды |
| `source` | str | — | Название источника |
| `precip_may_jun` | float | мм | Сумма осадков за май–июнь |
| `precip_apr_jul` | float | мм | Сумма осадков за апрель–июль |
| `tmean_veg_apr_jul` | float | °C | Средняя температура за апрель–июль |
| `days_tmax_gt30` | int | дней | Дни с Tmax > 30 °C за май–июль |
| `frost_days_aprmay` | int | дней | Дни с Tmin < 0 °C за апрель–май |
| `frost_days_intense_aprmay` | int | дней | Дни с Tmin ≤ −2 °C за апрель–май |
| `tmin_min_aprmay` | float | °C | Минимум Tmin за апрель–май |
| `gtk_may_jun` | float | — | ГТК Селянинова за май–июнь (основной) |
| `gtk_apr_jul` | float | — | ГТК Селянинова за апрель–июль |
| `gtk_class` | str | — | Класс увлажнения по `gtk_may_jun` |
| `coverage_may_jun` | float | доля | Фактические дни / календарные дни окна |
| `coverage_apr_jul` | float | доля | То же для апреля–июля |
| `quality_flag` | str | — | `ok`, `low_coverage`, `no_data` |

### Классы увлажнения по ГТК

| ГТК | Класс |
|---|---|
| < 0,5 | сильная засуха |
| 0,5–0,7 | засуха |
| 0,7–1,0 | недостаточное увлажнение |
| 1,0–1,5 | оптимальное увлажнение |
| > 1,5 | переувлажнение |

Пороги — учебная агрометеорологическая традиция; на защите нужно указать источник
(статьи раздела 3) и оговорить, что это не измеренная граница ущерба.

## Ожидаемый `data/processed/clean_yield.csv` (от участницы №1)

| Колонка | Тип | Единица | Описание |
|---|---|---|---|
| `region` | str | — | Название региона, совпадает с `regions.name` |
| `year` | int | год | Год урожая |
| `yield_c_ha` | float | ц/га | Урожайность озимой пшеницы |

Допускаются также колонки `region_name`, `год`, `урожайность`, `value` — загрузчик
`src/analysis/correlations.py` распознаёт их автоматически. Альтернатива — заполненная
таблица `clean_yield` в SQLite с полями `region_id`, `year`, `yield_c_ha`.

## SQLite `db/winter_wheat.db`

| Таблица | Ключ | Кто заполняет |
|---|---|---|
| `regions` | `id` | задание №2 |
| `sources` | `id` | задание №2 |
| `raw_yield` | `id` | задание №1 |
| `raw_weather_daily` | `(region_id, date, source_id)` | задание №2 |
| `clean_yield` | `(region_id, year)` | задание №1 |
| `season_features` | `(region_id, year, source_id)` | задание №2 |
| `forecasts` | `id` | этап моделей |
| `risk_flags` | `id` | этап рисков |

Схема создаётся идемпотентно (`CREATE TABLE IF NOT EXISTS`), поэтому скрипты задания №2
можно запускать поверх базы, созданной участницей №1.
