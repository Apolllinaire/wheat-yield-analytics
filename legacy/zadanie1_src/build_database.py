"""Создаёт data/project.sqlite из data/raw и data/processed.
Схема соответствует docs/er_diagram.md. Запуск: python src/build_database.py"""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "project.sqlite"
RAW = ROOT / "data" / "raw" / "winter_wheat_regional_2021_2025.csv"
RF = ROOT / "data" / "raw" / "rosstat_rf_winter_wheat_2021_2025.csv"
FAO = ROOT / "data" / "raw" / "faostat_russia_wheat_2000_2024.csv"
CLEAN = ROOT / "data" / "processed" / "clean_yield.csv"

REGIONS = [  # id, название, округ, широта, долгота (опорная точка для погоды на следующем этапе)
    ("BEL", "Белгородская область", "ЦФО", 50.60, 36.59),
    ("KRS", "Курская область", "ЦФО", 51.73, 36.19),
    ("VRN", "Воронежская область", "ЦФО", 51.67, 39.18),
    ("KRD", "Краснодарский край", "ЮФО", 45.04, 38.98),
    ("ROS", "Ростовская область", "ЮФО", 47.23, 39.72),
    ("VGG", "Волгоградская область", "ЮФО", 48.71, 44.51),
]
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE regions(
  region_id TEXT PRIMARY KEY, region_name TEXT NOT NULL UNIQUE,
  federal_district TEXT NOT NULL, lat REAL, lon REAL);
CREATE TABLE sources(
  source_id INTEGER PRIMARY KEY, source_name TEXT NOT NULL, source_url TEXT,
  retrieved_at TEXT, note TEXT);
CREATE TABLE raw_yield(
  raw_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  source_id INTEGER NOT NULL REFERENCES sources(source_id),
  year INTEGER NOT NULL, crop TEXT NOT NULL,
  yield_c_ha REAL CHECK (yield_c_ha > 0), unit TEXT NOT NULL, scope TEXT,
  source_url TEXT,
  UNIQUE(region_id, year, crop, scope));
CREATE TABLE clean_yield(
  clean_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  source_id INTEGER NOT NULL REFERENCES sources(source_id),
  year INTEGER NOT NULL, yield_c_ha REAL CHECK (yield_c_ha > 0),
  quality_flag TEXT NOT NULL, quality_note TEXT,
  UNIQUE(region_id, year));
CREATE TABLE reference_yield_national(
  ref_id INTEGER PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(source_id),
  year INTEGER NOT NULL, area TEXT NOT NULL, crop TEXT NOT NULL,
  yield_c_ha REAL CHECK (yield_c_ha > 0), is_estimated INTEGER DEFAULT 0,
  UNIQUE(source_id, year, area, crop));
-- таблицы следующих этапов (создаются пустыми, чтобы схема была единой)
CREATE TABLE raw_weather_daily(
  weather_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  source_id INTEGER NOT NULL REFERENCES sources(source_id),
  date TEXT NOT NULL, tmean REAL, tmin REAL, tmax REAL, precip_mm REAL,
  UNIQUE(region_id, source_id, date));
CREATE TABLE season_features(
  feature_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  source_id INTEGER NOT NULL REFERENCES sources(source_id),
  year INTEGER NOT NULL, precip_may_jun REAL, tmean_season REAL,
  hot_days INTEGER, frost_days INTEGER, gtk REAL,
  UNIQUE(region_id, source_id, year));
CREATE TABLE forecasts(
  forecast_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  year INTEGER NOT NULL, model_name TEXT NOT NULL,
  forecast_yield_c_ha REAL, calculated_at TEXT);
CREATE TABLE risk_flags(
  risk_id INTEGER PRIMARY KEY,
  region_id TEXT NOT NULL REFERENCES regions(region_id),
  year INTEGER NOT NULL, risk_type TEXT NOT NULL,
  indicator_value REAL, threshold REAL);
"""

def main():
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.executescript(SCHEMA)
    cur.executemany("INSERT INTO regions VALUES (?,?,?,?,?)", REGIONS)
    cur.executemany(
        "INSERT INTO sources(source_id,source_name,source_url,retrieved_at,note) VALUES (?,?,?,?,?)", [
        (1, "Росстат — урожайность озимой пшеницы по субъектам (через Roschart)",
         "https://roschart.ru/dataset/val1-2025-urozhaynost-pshenica-ozimaya", "2026-10-27",
         "Агрегатор Росстата; первичная выгрузка ЕМИСС (показатель 31533) не получена, 2000–2020 гг. отсутствуют."),
        (2, "FAOSTAT QCL — wheat yield, Russian Federation (копия на invokely.ai)",
         "https://invokely.ai/en/wheat-yield/russia", "2026-10-27",
         "Вся пшеница, национальный уровень. Значения скопированы с стороннего сайта; сверить с https://www.fao.org/faostat/en/data/QCL"),
    ])
    ids = {name: rid for rid, name, *_ in REGIONS}
    raw = pd.read_csv(RAW)
    for _, r in raw.iterrows():
        cur.execute("INSERT INTO raw_yield(region_id,source_id,year,crop,yield_c_ha,unit,scope,source_url) VALUES (?,?,?,?,?,?,?,?)",
                    (ids[r.region], 1, int(r.year), r.crop, float(r.yield_c_ha), r.unit, r.scope, r.source_url))
    clean = pd.read_csv(CLEAN)
    for _, r in clean.iterrows():
        cur.execute("INSERT INTO clean_yield(region_id,source_id,year,yield_c_ha,quality_flag,quality_note) VALUES (?,?,?,?,?,?)",
                    (ids[r.region], 1, int(r.year), float(r.yield_c_ha), r.quality_flag, r.quality_note))
    for _, r in pd.read_csv(RF).iterrows():
        cur.execute("INSERT INTO reference_yield_national(source_id,year,area,crop,yield_c_ha,is_estimated) VALUES (?,?,?,?,?,0)",
                    (1, int(r.year), r.area, r.crop, float(r.yield_c_ha)))
    for _, r in pd.read_csv(FAO).iterrows():
        cur.execute("INSERT INTO reference_yield_national(source_id,year,area,crop,yield_c_ha,is_estimated) VALUES (?,?,?,?,?,?)",
                    (2, int(r.year), r.country, r.crop, float(r.yield_c_ha), int(bool(r.estimated))))
    con.commit()
    for t in ("regions", "raw_yield", "clean_yield", "reference_yield_national"):
        print(t, cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    con.close()
    print("Database created:", DB)

if __name__ == "__main__":
    main()
