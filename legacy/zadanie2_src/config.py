"""Единая конфигурация проекта: пути, регионы, источники, периоды, пороги."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_INTERIM = REPO_ROOT / "data" / "interim"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
DOCS_DIR = REPO_ROOT / "docs"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
DB_DIR = REPO_ROOT / "db"
DB_PATH = DB_DIR / "winter_wheat.db"
MANIFEST_PATH = DATA_RAW / "manifest.json"

START_YEAR = 2000
END_YEAR = 2024
YEARS = list(range(START_YEAR, END_YEAR + 1))

# Пилотные регионы (п. 2.3 рабочего документа). Одна точка на регион —
# центр областного города; ограничение описано в docs/dataset_passport_weather.md.
REGIONS = [
    {
        "id": 1,
        "slug": "krasnodar",
        "name": "Краснодарский край",
        "okato": "03400000000",
        "district": "ЮФО",
        "lat": 45.04,
        "lon": 38.98,
        "station": {"id": "34927", "name": "Краснодар"},
    },
    {
        "id": 2,
        "slug": "rostov",
        "name": "Ростовская область",
        "okato": "60400000000",
        "district": "ЮФО",
        "lat": 47.23,
        "lon": 39.72,
        "station": {"id": "34730", "name": "Ростов-на-Дону"},
    },
    {
        "id": 3,
        "slug": "volgograd",
        "name": "Волгоградская область",
        "okato": "18400000000",
        "district": "ЮФО",
        "lat": 48.71,
        "lon": 44.51,
        "station": {"id": "34560", "name": "Волгоград"},
    },
    {
        "id": 4,
        "slug": "voronezh",
        "name": "Воронежская область",
        "okato": "20400000000",
        "district": "ЦФО",
        "lat": 51.67,
        "lon": 39.18,
        "station": {"id": "34123", "name": "Воронеж"},
    },
    {
        "id": 5,
        "slug": "belgorod",
        "name": "Белгородская область",
        "okato": "14400000000",
        "district": "ЦФО",
        "lat": 50.60,
        "lon": 36.59,
        "station": {"id": "34214", "name": "Белгород"},
    },
    {
        "id": 6,
        "slug": "kursk",
        "name": "Курская область",
        "okato": "38400000000",
        "district": "ЦФО",
        "lat": 51.73,
        "lon": 36.19,
        "station": {"id": "34009", "name": "Курск"},
    },
]
REGIONS_BY_SLUG = {r["slug"]: r for r in REGIONS}
REGION_NAMES = [r["name"] for r in REGIONS]

SOURCES = {
    1: {
        "name": "NASA POWER (MERRA-2, community=ag)",
        "url": "https://power.larc.nasa.gov/",
        "units": "T2M/T2M_MIN/T2M_MAX: °C; PRECTOTCORR: мм/сут",
        "license": "NASA Open Data (public domain)",
    },
    2: {
        "name": "ERA5 через Open-Meteo Historical Weather API",
        "url": "https://open-meteo.com/en/docs/historical-weather-api",
        "units": "temperature_2m_*: °C; precipitation_sum: мм/сут",
        "license": "ERA5 © Copernicus (CC BY 4.0), API — Open-Meteo",
    },
    3: {
        "name": "Росгидромет / ВНИИГМИ-МЦД (станции)",
        "url": "https://meteo.ru/data",
        "units": "°C; мм",
        "license": "требуется регистрация/запрос",
    },
}
NASA_SOURCE_ID = 1
ERA5_SOURCE_ID = 2

# Окна расчёта признаков (месяцы календарного года урожая)
GTK_MAIN_MONTHS = (5, 6)          # основной период ГТК: май–июнь
GTK_EXTRA_MONTHS = (4, 5, 6, 7)   # дополнительный период: апрель–июль
VEG_MONTHS = (4, 5, 6, 7)         # период вегетации для температурных агрегатов
HEAT_MONTHS = (5, 6, 7)           # окно подсчёта дней с Tmax > 30 °C
FROST_MONTHS = (4, 5)             # окно подсчёта заморозков
WARM_THRESHOLD = 10.0             # °C, порог «активной» температуры для ГТК
HEAT_TMAX = 30.0                  # °C
FROST_TMIN = 0.0                  # °C, заморозок
INTENSE_FROST_TMIN = -2.0         # °C, интенсивный заморозок

# Классы увлажнения по ГТК Селянинова (учебная агрометеорология;
# пороги уточняются по статьям раздела 3 рабочего документа).
GTK_BANDS = [
    (0.0, 0.5, "сильная засуха"),
    (0.5, 0.7, "засуха"),
    (0.7, 1.0, "недостаточное увлажнение"),
    (1.0, 1.5, "оптимальное увлажнение"),
    (1.5, float("inf"), "переувлажнение"),
]
GTK_DROUGHT_THRESHOLD = 0.7
GTK_WATERLOG_THRESHOLD = 1.5

MIN_COVERAGE_OK = 0.95  # доля фактических дней окна, ниже — флаг low_coverage


def gtk_class(value: float) -> str:
    """Словесный класс увлажнения по значению ГТК."""
    if value is None or value != value:  # NaN
        return "нет данных"
    for low, high, label in GTK_BANDS:
        if low <= value < high:
            return label
    return "нет данных"
