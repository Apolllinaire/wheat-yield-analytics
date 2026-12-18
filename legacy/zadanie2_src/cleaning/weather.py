"""Очистка суточных погодных рядов и сборка единой таблицы."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_RAW,
    DOCS_DIR,
    ERA5_SOURCE_ID,
    NASA_SOURCE_ID,
    REGIONS_BY_SLUG,
    REPO_ROOT,
    SOURCES,
)
from src.data_loading.manifest import load_manifest

INTERIM_DAILY = DATA_INTERIM / "daily_weather.csv"
CLEANING_REPORT = DATA_INTERIM / "cleaning_report.csv"
CLEANING_REPORT_MD = DOCS_DIR / "cleaning_report.md"

NASA_FILL = -999.0
TEMP_MIN_PLAUSIBLE = -70.0
TEMP_MAX_PLAUSIBLE = 60.0
COLUMNS = ["region_id", "region", "source_id", "date", "tmean", "tmin", "tmax", "precip"]


def load_nasa_power(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    parameters = payload["properties"]["parameter"]
    frame = pd.DataFrame(
        {name: pd.Series(values, dtype="float64") for name, values in parameters.items()}
    )
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    frame = frame.rename(
        columns={
            "T2M": "tmean",
            "T2M_MIN": "tmin",
            "T2M_MAX": "tmax",
            "PRECTOTCORR": "precip",
        }
    )
    return frame.sort_index()


def load_open_meteo(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    daily = payload["daily"]
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "tmean": daily["temperature_2m_mean"],
            "tmin": daily["temperature_2m_min"],
            "tmax": daily["temperature_2m_max"],
            "precip": daily["precipitation_sum"],
        }
    )
    return frame.drop_duplicates("date").sort_values("date").set_index("date")


def clean_daily(
    frame: pd.DataFrame, region: dict, source_id: int
) -> tuple[pd.DataFrame, dict]:
    frame = frame.copy()
    stats = {
        "region": region["name"],
        "source_id": source_id,
        "source": SOURCES[source_id]["name"],
        "rows_raw": len(frame),
        "duplicate_dates": int(frame.index.duplicated().sum()),
        "fill_values_999": int((frame == NASA_FILL).sum().sum()),
        "tmin_gt_tmax": 0,
        "negative_precip": 0,
        "temp_out_of_range": 0,
        "tmean_filled_from_minmax": 0,
        "missing_days": 0,
        "rows_clean": 0,
    }
    frame = frame[~frame.index.duplicated(keep="last")]

    frame = frame.replace(NASA_FILL, np.nan)
    for column in ["tmean", "tmin", "tmax", "precip"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    impossible_high = frame[["tmean", "tmin", "tmax"]] > TEMP_MAX_PLAUSIBLE
    impossible_low = frame[["tmean", "tmin", "tmax"]] < TEMP_MIN_PLAUSIBLE
    stats["temp_out_of_range"] = int((impossible_high | impossible_low).sum().sum())
    frame[["tmean", "tmin", "tmax"]] = frame[["tmean", "tmin", "tmax"]].mask(
        impossible_high | impossible_low
    )

    broken_order = frame["tmin"] > frame["tmax"]
    stats["tmin_gt_tmax"] = int(broken_order.sum())
    frame.loc[broken_order, ["tmin", "tmax"]] = np.nan

    negative = frame["precip"] < 0
    stats["negative_precip"] = int(negative.sum())
    frame.loc[negative, "precip"] = np.nan

    need_mean = frame["tmean"].isna() & frame["tmin"].notna() & frame["tmax"].notna()
    stats["tmean_filled_from_minmax"] = int(need_mean.sum())
    frame.loc[need_mean, "tmean"] = (frame.loc[need_mean, "tmin"] + frame.loc[need_mean, "tmax"]) / 2

    expected = pd.date_range(frame.index.min(), frame.index.max(), freq="D")
    stats["missing_days"] = int(len(expected.difference(frame.index)))
    frame = frame.reindex(expected)
    frame.index.name = "date"

    cleaned = frame.reset_index()
    cleaned.insert(0, "source_id", source_id)
    cleaned.insert(0, "region", region["name"])
    cleaned.insert(0, "region_id", region["id"])
    stats["rows_clean"] = len(cleaned)
    return cleaned[COLUMNS], stats


def build_daily_dataset() -> pd.DataFrame:
    manifest = load_manifest()
    frames, stats = [], []
    for entry in manifest["downloads"]:
        source_id = entry["source_id"]
        if source_id not in (NASA_SOURCE_ID, ERA5_SOURCE_ID):
            continue
        region = REGIONS_BY_SLUG[entry["region_slug"]]
        path = REPO_ROOT / entry["file"]
        if source_id == NASA_SOURCE_ID:
            frame = load_nasa_power(path)
        else:
            frame = load_open_meteo(path)
        cleaned, report = clean_daily(frame, region, source_id)
        frames.append(cleaned)
        stats.append(report)

    if not frames:
        raise RuntimeError("Нет сырых файлов: сначала запустите src.data_loading.load_all")

    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["region_id", "source_id", "date"]).reset_index(drop=True)

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    daily.to_csv(INTERIM_DAILY, index=False, encoding="utf-8")
    report_frame = pd.DataFrame(stats)
    report_frame.to_csv(CLEANING_REPORT, index=False, encoding="utf-8")
    write_cleaning_markdown(report_frame, daily)
    return daily


def write_cleaning_markdown(report: pd.DataFrame, daily: pd.DataFrame) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    total_missing = int(daily["tmean"].isna().sum())
    lines = [
        "# Отчёт об очистке погодных данных",
        "",
        "Источники: NASA POWER и ERA5 (Open-Meteo). Период 2000-01-01–2024-12-31, "
        "6 регионов, одна точка на регион.",
        "",
        "## Что сделано",
        "",
        "1. Служебные значения NASA POWER `-999` заменены на пропуски.",
        "2. Единицы приведены к °C и мм/сут (оба источника уже приходят в этих единицах).",
        "3. Удалены дубликаты дат; ряды выровнены по календарной оси 2000–2024.",
        "4. Записаны как пропуски: отрицательные осадки, `Tmin > Tmax`, "
        "температуры вне диапазона −70…+60 °C.",
        "5. Если `Tmean` отсутствовал, он восстановлен как `(Tmin + Tmax) / 2`.",
        "6. Пропущенные календарные дни сохранены как NaN (не заполнены интерполяцией): "
        "небольшой пропуск не должен превращаться в выдуманное измерение. "
        "Влияние пропусков контролируется флагом покрытия в `season_features`.",
        "",
        "## Итоги по региону и источнику",
        "",
        "| Регион | Источник | Строк | Дубликаты | -999 | Tmin>Tmax | Осадки<0 | T вне диапазона | Tmean восстановлен | Пропущено дней |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report.itertuples(index=False):
        lines.append(
            f"| {row.region} | {row.source} | {row.rows_clean} | {row.duplicate_dates} | "
            f"{row.fill_values_999} | {row.tmin_gt_tmax} | {row.negative_precip} | "
            f"{row.temp_out_of_range} | {row.tmean_filled_from_minmax} | {row.missing_days} |"
        )
    lines += [
        "",
        f"Всего строк в объединённой таблице: {len(daily)}. "
        f"Пропусков `Tmean` после очистки: {total_missing}.",
        "",
        "## Ограничения",
        "",
        "- Одна точка (центр областного города) не описывает весь регион: "
        "на следующем этапе нужно 2–3 точки и документированная агрегация.",
        "- Реанализ — модельный продукт, а не измерение на поле; "
        "расхождение со станцией ожидаемо и оценивается отдельно (docs/station_check.md).",
        "- Осадки в реанализе сглажены по сетке, поэтому ливни локального масштаба "
        "могут быть недооценены.",
        "",
    ]
    CLEANING_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    daily_frame = build_daily_dataset()
    print(f"Очищено строк: {len(daily_frame)}; файл: {INTERIM_DAILY}")

