"""Создание базы SQLite и заполнение справочников regions и sources."""
from __future__ import annotations

import sqlite3
import sys

from src.config import DB_DIR, DB_PATH, REGIONS, SOURCES
from src.data_loading.manifest import latest_download_by_source

SCHEMA_PATH = DB_DIR / "schema.sql"


def connect(db_path=DB_PATH) -> sqlite3.Connection:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(db_path=DB_PATH) -> sqlite3.Connection:
    connection = connect(db_path)
    connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    connection.executemany(
        """
        INSERT INTO regions (id, name, okato, district, latitude, longitude)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name=excluded.name, okato=excluded.okato, district=excluded.district,
            latitude=excluded.latitude, longitude=excluded.longitude
        """,
        [
            (r["id"], r["name"], r["okato"], r["district"], r["lat"], r["lon"])
            for r in REGIONS
        ],
    )
    downloads = latest_download_by_source()
    connection.executemany(
        """
        INSERT INTO sources (id, name, url, download_date, units, license)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name=excluded.name, url=excluded.url, download_date=excluded.download_date,
            units=excluded.units, license=excluded.license
        """,
        [
            (
                source_id,
                source["name"],
                source["url"],
                downloads.get(source_id),
                source["units"],
                source["license"],
            )
            for source_id, source in SOURCES.items()
        ],
    )
    connection.commit()
    return connection


def main() -> int:
    connection = init_db()
    counts = {
        table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("regions", "sources", "raw_weather_daily", "season_features")
    }
    connection.close()
    print(f"База: {DB_PATH}")
    print("Строк в таблицах:", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
