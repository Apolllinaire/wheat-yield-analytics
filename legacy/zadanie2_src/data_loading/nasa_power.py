"""Загрузка суточной погоды из NASA POWER (Point API, community=ag).

Документация: https://power.larc.nasa.gov/docs/services/api/
Одна точка на регион, 2000–2024, параметры T2M, T2M_MIN, T2M_MAX, PRECTOTCORR.
"""
from __future__ import annotations

import argparse
import sys
import time

import requests

from src.config import (
    DATA_RAW,
    END_YEAR,
    NASA_SOURCE_ID,
    REGIONS,
    START_YEAR,
)
from src.data_loading.manifest import upsert_download

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR"]
OUT_DIR = DATA_RAW / "nasa_power"
UNITS = {
    "T2M": "°C",
    "T2M_MAX": "°C",
    "T2M_MIN": "°C",
    "PRECTOTCORR": "мм/сут",
}
FILL_VALUE = -999.0


def request_params(region: dict) -> dict:
    return {
        "start": f"{START_YEAR}0101",
        "end": f"{END_YEAR}1231",
        "latitude": region["lat"],
        "longitude": region["lon"],
        "community": "ag",
        "parameters": ",".join(PARAMETERS),
        "format": "json",
    }


def fetch_region(region: dict, timeout: int = 120, retries: int = 3) -> tuple[str, str]:
    """Возвращает (сырой текст ответа, URL запроса)."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                BASE_URL, params=request_params(region), timeout=timeout
            )
            response.raise_for_status()
            payload = response.json()
            parameters = payload.get("properties", {}).get("parameter", {})
            missing = [name for name in PARAMETERS if name not in parameters]
            if missing:
                raise ValueError(f"в ответе нет параметров: {missing}")
            return response.text, response.url
        except Exception as error:  # noqa: BLE001 - нужен повтор при любой сетевой ошибке
            last_error = error
            print(f"  попытка {attempt}/{retries}: {type(error).__name__}: {error}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"NASA POWER: не удалось скачать {region['name']}") from last_error


def download_all(force: bool = False) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for region in REGIONS:
        path = OUT_DIR / f"{region['slug']}_{START_YEAR}_{END_YEAR}.json"
        if path.exists() and not force:
            print(f"NASA POWER: {region['name']} — уже есть, пропуск")
            continue
        print(f"NASA POWER: {region['name']} ({region['lat']}, {region['lon']})")
        text, url = fetch_region(region)
        path.write_text(text, encoding="utf-8")
        upsert_download(
            {
                "source_id": NASA_SOURCE_ID,
                "source_name": "NASA POWER",
                "region_slug": region["slug"],
                "region": region["name"],
                "file": str(path.relative_to(DATA_RAW.parent.parent)),
                "request_url": url,
                "units": UNITS,
                "fill_value": FILL_VALUE,
                "parameters": PARAMETERS,
                "period": f"{START_YEAR}-01-01..{END_YEAR}-12-31",
            }
        )
        saved.append(str(path))
        time.sleep(1)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать погоду NASA POWER")
    parser.add_argument("--force", action="store_true", help="перекачать существующие файлы")
    args = parser.parse_args()
    paths = download_all(force=args.force)
    print(f"Готово: {len(paths)} файлов в {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
