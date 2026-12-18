"""Запись очищенной погоды и сезонных признаков в SQLite."""
from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pandas as pd

from src.config import DATA_INTERIM, DATA_PROCESSED, DB_PATH
from src.db.init_db import init_db

DAILY_PATH = DATA_INTERIM / "daily_weather.csv"
FEATURES_PATH = DATA_PROCESSED / "season_features.csv"


def _value(value):
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def write_raw_weather(connection: sqlite3.Connection, daily: pd.DataFrame) -> int:
    connection.execute("DELETE FROM raw_weather_daily WHERE source_id IN (1, 2)")
    rows = [
        (
            int(row.region_id),
            row.date.strftime("%Y-%m-%d"),
            _value(row.tmean),
            _value(row.tmin),
            _value(row.tmax),
            _value(row.precip),
            int(row.source_id),
        )
        for row in daily.itertuples(index=False)
    ]
    connection.executemany(
        """
        INSERT OR REPLACE INTO raw_weather_daily
            (region_id, date, tmean, tmin, tmax, precip, source_id)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def write_season_features(connection: sqlite3.Connection, features: pd.DataFrame) -> int:
    connection.execute("DELETE FROM season_features WHERE source_id IN (1, 2)")
    rows = [
        (
            int(row.region_id),
            int(row.year),
            int(row.source_id),
            _value(row.precip_may_jun),
            _value(row.precip_apr_jul),
            _value(row.tmean_veg_apr_jul),
            _value(row.days_tmax_gt30),
            _value(row.frost_days_aprmay),
            _value(row.frost_days_intense_aprmay),
            _value(row.tmin_min_aprmay),
            _value(row.gtk_may_jun),
            _value(row.gtk_apr_jul),
            row.gtk_class,
            _value(row.coverage_may_jun),
            _value(row.coverage_apr_jul),
            row.quality_flag,
        )
        for row in features.itertuples(index=False)
    ]
    connection.executemany(
        """
        INSERT OR REPLACE INTO season_features (
            region_id, year, source_id, precip_may_jun, precip_apr_jul,
            tmean_veg_apr_jul, days_tmax_gt30, frost_days_aprmay,
            frost_days_intense_aprmay, tmin_min_aprmay, gtk_may_jun,
            gtk_apr_jul, gtk_class, coverage_may_jun, coverage_apr_jul,
            quality_flag
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def main() -> int:
    if not DAILY_PATH.exists() or not FEATURES_PATH.exists():
        raise SystemExit(
            "Нет промежуточных файлов. Сначала выполните src.cleaning.weather "
            "и src.features.season_features."
        )
    daily = pd.read_csv(DAILY_PATH, parse_dates=["date"])
    features = pd.read_csv(FEATURES_PATH)
    connection = init_db(DB_PATH)
    try:
        daily_rows = write_raw_weather(connection, daily)
        feature_rows = write_season_features(connection, features)
        connection.commit()
    finally:
        connection.close()
    print(f"Записано: raw_weather_daily={daily_rows}, season_features={feature_rows}")
    print(f"База: {DB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
