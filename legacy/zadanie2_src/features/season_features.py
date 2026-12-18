"""Сезонные признаки по (регион, год, источник)."""
from __future__ import annotations

import calendar
import sys

import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    FROST_MONTHS,
    FROST_TMIN,
    GTK_EXTRA_MONTHS,
    GTK_MAIN_MONTHS,
    HEAT_MONTHS,
    HEAT_TMAX,
    INTENSE_FROST_TMIN,
    MIN_COVERAGE_OK,
    REGIONS,
    SOURCES,
    VEG_MONTHS,
    WARM_THRESHOLD,
    YEARS,
    gtk_class,
)
from src.features.gtk import gtk_selianinov

FEATURES_PATH = DATA_PROCESSED / "season_features.csv"


def _expected_days(year: int, months: tuple[int, ...]) -> int:
    return sum(calendar.monthrange(year, month)[1] for month in months)


def _window(frame: pd.DataFrame, year: int, months: tuple[int, ...]) -> pd.DataFrame:
    mask = (frame.index.year == year) & (frame.index.month.isin(months))
    return frame[mask]


def _coverage(frame: pd.DataFrame, year: int, months: tuple[int, ...]) -> float:
    expected = _expected_days(year, months)
    return round(frame.index.nunique() / expected, 4) if expected else 0.0


def compute_for_group(group: pd.DataFrame, source_id: int) -> list[dict]:
    region_id = int(group["region_id"].iloc[0])
    region = REGIONS[region_id - 1]
    frame = group.set_index("date").sort_index()
    rows = []
    for year in YEARS:
        may_jun = _window(frame, year, GTK_MAIN_MONTHS)
        apr_jul = _window(frame, year, GTK_EXTRA_MONTHS)
        apr_may = _window(frame, year, FROST_MONTHS)
        may_jul = _window(frame, year, HEAT_MONTHS)

        gtk_main = gtk_selianinov(
            may_jun["tmean"], may_jun["precip"], WARM_THRESHOLD
        )
        gtk_extra = gtk_selianinov(
            apr_jul["tmean"], apr_jul["precip"], WARM_THRESHOLD
        )
        coverage_main = _coverage(may_jun, year, GTK_MAIN_MONTHS)
        coverage_april_july = _coverage(apr_jul, year, GTK_EXTRA_MONTHS)

        if pd.isna(gtk_main):
            quality = "no_data"
        elif min(coverage_main, coverage_april_july) < MIN_COVERAGE_OK:
            quality = "low_coverage"
        else:
            quality = "ok"

        rows.append(
            {
                "region_id": region_id,
                "region": region["name"],
                "district": region["district"],
                "year": year,
                "source_id": source_id,
                "source": SOURCES[source_id]["name"],
                "precip_may_jun": round(float(may_jun["precip"].sum()), 1),
                "precip_apr_jul": round(float(apr_jul["precip"].sum()), 1),
                "tmean_veg_apr_jul": round(float(apr_jul["tmean"].mean()), 2),
                "days_tmax_gt30": int((may_jul["tmax"] > HEAT_TMAX).sum()),
                "frost_days_aprmay": int((apr_may["tmin"] < FROST_TMIN).sum()),
                "frost_days_intense_aprmay": int(
                    (apr_may["tmin"] <= INTENSE_FROST_TMIN).sum()
                ),
                "tmin_min_aprmay": round(float(apr_may["tmin"].min()), 1),
                "gtk_may_jun": round(gtk_main, 3),
                "gtk_apr_jul": round(gtk_extra, 3),
                "gtk_class": gtk_class(gtk_main),
                "coverage_may_jun": coverage_main,
                "coverage_apr_jul": coverage_april_july,
                "quality_flag": quality,
            }
        )
    return rows


def build_season_features(daily: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for source_id in sorted(daily["source_id"].unique()):
        source_frame = daily[daily["source_id"] == source_id]
        for _, group in source_frame.groupby("region_id"):
            records.extend(compute_for_group(group, int(source_id)))
    features = pd.DataFrame.from_records(records)
    features = features.sort_values(["region_id", "source_id", "year"]).reset_index(drop=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_PATH, index=False, encoding="utf-8")
    return features


def main() -> int:
    daily = pd.read_csv(DATA_INTERIM / "daily_weather.csv", parse_dates=["date"])
    features = build_season_features(daily)
    print(f"Признаки: {len(features)} строк → {FEATURES_PATH}")
    print(features.groupby("source")["quality_flag"].value_counts())
    return 0


if __name__ == "__main__":
    sys.exit(main())
