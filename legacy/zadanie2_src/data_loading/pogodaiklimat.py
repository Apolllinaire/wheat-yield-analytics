"""Контрольная выгрузка станционных данных с pogodaiklimat.ru.

Полноценный доступ к TTTR Росгидромета не получен (см. docs/meteo_ru_attempt.md),
поэтому для проверки порядка величин берём две станции и один месяц (май).
Страница содержит 3-часовые наблюдения; суточные значения собираются по
местному времени (UTC+3).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from src.config import DATA_RAW, REGIONS_BY_SLUG

OUT_DIR = DATA_RAW / "pogodaiklimat"
MANIFEST = OUT_DIR / "manifest.json"
BASE_URL = "http://www.pogodaiklimat.ru/weather.php"
STATION_SLUGS = ["rostov", "voronezh"]
CHECK_YEARS = [2015, 2020]
CHECK_MONTH = 5
LOCAL_UTC_OFFSET_HOURS = 3


def _cells(row_html: str) -> list[str]:
    values = re.findall(r"<td[^>]*>(.*?)</td>", row_html, re.S)
    return [re.sub(r"<[^>]+>", "", value).strip() for value in values]


def _to_float(value: str) -> float | None:
    value = value.replace("+", "").replace(",", ".").strip()
    try:
        return float(value)
    except ValueError:
        return None


def parse_station_page(html: str, year: int, month: int) -> pd.DataFrame:
    parts = html.split("archive-table-wrap")
    if len(parts) < 2:
        raise ValueError("не найдены таблицы архива")
    left_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", parts[0], re.S)
    right_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", parts[1], re.S)

    daily: dict = {}
    for left, right in zip(left_rows, right_rows):
        left_cells, right_cells = _cells(left), _cells(right)
        if len(left_cells) < 2 or len(right_cells) < 17:
            continue
        if not re.fullmatch(r"\d{1,2}", left_cells[0]):
            continue
        if not re.fullmatch(r"\d{1,2}\.\d{2}", left_cells[1]):
            continue
        day, mon = (int(part) for part in left_cells[1].split("."))
        if mon != month:
            continue
        stamp = datetime(year, mon, day, int(left_cells[0])) - timedelta(
            hours=LOCAL_UTC_OFFSET_HOURS
        )
        if stamp.year != year or stamp.month != month:
            continue  # крайние 3-часовые сроки переходят в соседний месяц
        temperature = _to_float(right_cells[5])
        if temperature is None:
            continue
        bucket = daily.setdefault(
            stamp.date(), {"t": [], "tmin": [], "tmax": [], "precip": []}
        )
        bucket["t"].append(temperature)
        tmin = _to_float(right_cells[13])
        tmax = _to_float(right_cells[14])
        precip = _to_float(right_cells[15])
        if tmin is not None:
            bucket["tmin"].append(tmin)
        if tmax is not None:
            bucket["tmax"].append(tmax)
        if precip is not None:
            bucket["precip"].append(precip)

    records = []
    for date, bucket in sorted(daily.items()):
        records.append(
            {
                "date": pd.Timestamp(date),
                "tmean": round(sum(bucket["t"]) / len(bucket["t"]), 2),
                "tmin": min(bucket["tmin"]) if bucket["tmin"] else min(bucket["t"]),
                "tmax": max(bucket["tmax"]) if bucket["tmax"] else max(bucket["t"]),
                "precip": round(sum(bucket["precip"]), 1),
                "n_obs": len(bucket["t"]),
            }
        )
    return pd.DataFrame.from_records(records)


def parse_station_coords(html: str) -> tuple[float | None, float | None]:
    match = re.search(
        r"широта\s*<span>([\d.]+)</span>\s*долгота\s*<span>([\d.]+)</span>", html
    )
    if not match:
        return None, None
    return float(match.group(1)), float(match.group(2))


def fetch_month(station_id: str, year: int, month: int, timeout: int = 30) -> tuple[str, str]:
    response = requests.get(
        BASE_URL,
        params={
            "id": station_id,
            "bday": 1,
            "fday": 31,
            "amonth": month,
            "ayear": year,
            "bot": 2,
        },
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    return response.text, response.url


def _update_manifest(entry: dict) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"downloads": []}
    manifest["downloads"] = [
        item
        for item in manifest["downloads"]
        if not (item["station_id"] == entry["station_id"] and item["year"] == entry["year"])
    ]
    manifest["downloads"].append(entry)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def download_checks(force: bool = False) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for slug in STATION_SLUGS:
        region = REGIONS_BY_SLUG[slug]
        station = region["station"]
        for year in CHECK_YEARS:
            path = OUT_DIR / f"{slug}_{station['id']}_{year}_{CHECK_MONTH:02d}.csv"
            if path.exists() and not force:
                print(f"pogodaiklimat: {station['name']} {year}-{CHECK_MONTH:02d} — уже есть")
                continue
            print(f"pogodaiklimat: {station['name']} {year}-{CHECK_MONTH:02d}")
            try:
                html, url = fetch_month(station["id"], year, CHECK_MONTH)
                frame = parse_station_page(html, year, CHECK_MONTH)
                if frame.empty:
                    raise ValueError("в таблице нет суточных значений")
                lat, lon = parse_station_coords(html)
                frame.insert(0, "region", region["name"])
                frame.insert(1, "station", station["name"])
                frame.insert(2, "station_id", station["id"])
                frame.to_csv(path, index=False, encoding="utf-8")
                _update_manifest(
                    {
                        "station_id": station["id"],
                        "station": station["name"],
                        "region": region["name"],
                        "year": year,
                        "month": CHECK_MONTH,
                        "file": str(path.relative_to(DATA_RAW.parent.parent)),
                        "request_url": url,
                        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "station_lat": lat,
                        "station_lon": lon,
                        "units": "°C; мм/сут",
                        "note": "3-часовые наблюдения, агрегированы по местному времени (UTC+3)",
                    }
                )
                saved.append(str(path))
            except Exception as error:  # noqa: BLE001 - контрольный источник не блокирует работу
                print(f"  не удалось: {type(error).__name__}: {error}")
            time.sleep(1)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Контрольные станционные данные pogodaiklimat.ru")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    paths = download_checks(force=args.force)
    print(f"Сохранено файлов: {len(paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
