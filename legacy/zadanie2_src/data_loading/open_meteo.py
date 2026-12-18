"""Загрузка суточной погоды ERA5 через Open-Meteo Historical Weather API.

Документация: https://open-meteo.com/en/docs/historical-weather-api
Одна точка на регион, 2000–2024, модели era5, часовой пояс Europe/Moscow.
"""
from __future__ import annotations

import argparse
import sys
import time

import requests

from src.config import (
    DATA_RAW,
    END_YEAR,
    ERA5_SOURCE_ID,
    REGIONS,
    START_YEAR,
)
from src.data_loading.manifest import upsert_download

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
]
OUT_DIR = DATA_RAW / "open_meteo"
UNITS = {
    "temperature_2m_max": "°C",
    "temperature_2m_min": "°C",
    "temperature_2m_mean": "°C",
    "precipitation_sum": "мм/сут",
}


def request_params(region: dict) -> dict:
    return {
        "latitude": region["lat"],
        "longitude": region["lon"],
        "start_date": f"{START_YEAR}-01-01",
        "end_date": f"{END_YEAR}-12-31",
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Europe/Moscow",
        "models": "era5",
    }


def fetch_region(region: dict, timeout: int = 120, retries: int = 3) -> tuple[str, str]:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                BASE_URL, params=request_params(region), timeout=timeout
            )
            response.raise_for_status()
            payload = response.json()
            daily = payload.get("daily", {})
            missing = [name for name in ["time", *DAILY_VARIABLES] if name not in daily]
            if missing:
                raise ValueError(f"в ответе нет полей: {missing}")
            if len(daily["time"]) != 9132:  # 2000-01-01..2024-12-31, 8 високосных лет
                raise ValueError(f"неожиданная длина ряда: {len(daily['time'])}")
            return response.text, response.url
        except Exception as error:  # noqa: BLE001
            last_error = error
            status = getattr(getattr(error, "response", None), "status_code", None)
            print(f"  попытка {attempt}/{retries}: {type(error).__name__}: {error}")
            # У бесплатного API лимит запросов в минуту: ждём, а не долбим повторно.
            time.sleep(65 if status == 429 else 2 * attempt)
    raise RuntimeError(f"Open-Meteo: не удалось скачать {region['name']}") from last_error


def download_all(force: bool = False) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for region in REGIONS:
        path = OUT_DIR / f"{region['slug']}_{START_YEAR}_{END_YEAR}.json"
        if path.exists() and not force:
            print(f"Open-Meteo: {region['name']} — уже есть, пропуск")
            continue
        print(f"Open-Meteo: {region['name']} ({region['lat']}, {region['lon']})")
        text, url = fetch_region(region)
        path.write_text(text, encoding="utf-8")
        upsert_download(
            {
                "source_id": ERA5_SOURCE_ID,
                "source_name": "ERA5 (Open-Meteo)",
                "region_slug": region["slug"],
                "region": region["name"],
                "file": str(path.relative_to(DATA_RAW.parent.parent)),
                "request_url": url,
                "units": UNITS,
                "parameters": DAILY_VARIABLES,
                "timezone": "Europe/Moscow",
                "model": "era5",
                "period": f"{START_YEAR}-01-01..{END_YEAR}-12-31",
            }
        )
        saved.append(str(path))
        time.sleep(20)  # лимит Open-Meteo: несколько запросов в минуту
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать погоду ERA5 через Open-Meteo")
    parser.add_argument("--force", action="store_true", help="перекачать существующие файлы")
    args = parser.parse_args()
    paths = download_all(force=args.force)
    print(f"Готово: {len(paths)} файлов в {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
