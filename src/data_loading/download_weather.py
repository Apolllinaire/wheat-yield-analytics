"""Инкрементальная загрузка погоды для регионов проекта.

Основной многолетний источник: ERA5 через Open-Meteo Historical Weather API.
NASA POWER сохраняется как независимый источник сравнения.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import REGIONS, RAW, START_YEAR, END_YEAR

NASA = "https://power.larc.nasa.gov/api/temporal/daily/point"
ERA = "https://archive-api.open-meteo.com/v1/archive"
SESSION = requests.Session()


def get_json(url, params, attempts=4):
    last_error = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=(20, 240))
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Ответ API не является JSON-объектом")
            if payload.get("error"):
                raise ValueError(str(payload.get("reason", payload["error"])))
            return payload, response.url
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Не удалось получить {url}: {last_error}")


def valid_existing(path, source):
    if not path.exists():
        return False
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if source == "open_meteo":
            return bool(obj.get("daily", {}).get("time"))
        pars = obj.get("properties", {}).get("parameter", {}) or obj.get("parameters", {})
        return bool(pars.get("T2M"))
    except Exception:
        return False


def download(source="both", force=False, region_ids=None):
    sources = ["open_meteo", "nasa_power"] if source == "both" else [source]
    selected = [r for r in REGIONS if region_ids is None or r[0] in region_ids]
    failures = []
    for rid, name, district, slug, lat, lon in selected:
        for src in sources:
            folder = RAW / src
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{slug}_{START_YEAR}_{END_YEAR}.json"
            if not force and valid_existing(path, src):
                print(f"SKIP {src}: {name} — валидный файл уже есть")
                continue
            try:
                if src == "nasa_power":
                    params = {
                        "start": f"{START_YEAR-1}1001", "end": f"{END_YEAR}0630",
                        "latitude": lat, "longitude": lon, "community": "ag",
                        "parameters": "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR",
                        "format": "JSON"
                    }
                    payload, url = get_json(NASA, params)
                    pars = payload.get("properties", {}).get("parameter", {}) or payload.get("parameters", {})
                    if not pars.get("T2M"):
                        raise ValueError("В ответе NASA POWER отсутствует T2M")
                else:
                    params = {
                        "latitude": lat, "longitude": lon,
                        "start_date": f"{START_YEAR-1}-10-01",
                        "end_date": f"{END_YEAR}-06-30",
                        "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max,precipitation_sum",
                        "timezone": "Europe/Moscow", "models": "era5"
                    }
                    payload, url = get_json(ERA, params)
                    if not payload.get("daily", {}).get("time"):
                        raise ValueError("В ответе Open-Meteo отсутствуют daily.time")
                    time.sleep(2)
                payload["_project_meta"] = {
                    "region_id": rid, "region": name, "district": district,
                    "slug": slug, "source": src, "request_url": url,
                    "period": f"{START_YEAR-1}-10-01..{END_YEAR}-06-30",
                    "model": "ERA5" if src == "open_meteo" else "NASA POWER",
                    "downloaded_at": pd.Timestamp.utcnow().isoformat()
                }
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                tmp.replace(path)
                print(f"OK {src}: {name}")
            except Exception as exc:
                failures.append({"region": name, "source": src, "error": str(exc)})
                print(f"ERROR {src}: {name}: {exc}")
    write_manifest()
    if failures:
        fail_path = RAW / "weather_download_failures.csv"
        pd.DataFrame(failures).to_csv(fail_path, index=False, encoding="utf-8-sig")
        raise SystemExit(f"{len(failures)} загрузок не выполнено. Подробности: {fail_path}")


def write_manifest():
    rows = []
    for folder, source_name in [("open_meteo", "ERA5 (Open-Meteo)"), ("nasa_power", "NASA POWER")]:
        for path in sorted((RAW / folder).glob("*.json")):
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                meta = obj.get("_project_meta", {})
                if folder == "open_meteo":
                    n = len(obj.get("daily", {}).get("time", []))
                else:
                    pars = obj.get("properties", {}).get("parameter", {}) or obj.get("parameters", {})
                    n = len(pars.get("T2M", {}))
                rows.append({
                    "file": str(path.relative_to(RAW.parent)),
                    "source": meta.get("source", source_name),
                    "region": meta.get("region", path.stem.rsplit("_", 2)[0]),
                    "request_url": meta.get("request_url", ""),
                    "downloaded_at": meta.get("downloaded_at", ""),
                    "daily_records": n,
                    "period": meta.get("period", "")
                })
            except Exception as exc:
                rows.append({"file": str(path.relative_to(RAW.parent)), "source": source_name,
                             "region": path.stem, "daily_records": 0, "error": str(exc)})
    RAW.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW / "weather_download_manifest.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["both", "open_meteo", "nasa_power"], default="both")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--region-ids", nargs="*", type=int, help="Например: --region-ids 2 3 5")
    args = parser.parse_args()
    download(args.source, args.force, set(args.region_ids) if args.region_ids else None)


if __name__ == "__main__":
    main()
