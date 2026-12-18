"""Контрольное сравнение станционных данных с реанализом (май, 2 станции)."""
from __future__ import annotations

import glob
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_RAW,
    DOCS_DIR,
    FIGURES_DIR,
    REGION_NAMES,
    SOURCES,
)

STATION_DIR = DATA_RAW / "pogodaiklimat"
REPORT_PATH = DOCS_DIR / "station_check.md"
TABLE_PATH = DATA_INTERIM / "station_check.csv"
FIGURE_PATH = FIGURES_DIR / "station_vs_reanalysis.png"


def load_station_files() -> pd.DataFrame:
    frames = []
    for path in glob.glob(str(STATION_DIR / "*.csv")):
        frame = pd.read_csv(path, parse_dates=["date"])
        frame["year"] = frame["date"].dt.year
        frames.append(frame)
    if not frames:
        raise RuntimeError("Нет станционных файлов: запустите src.data_loading.pogodaiklimat")
    return pd.concat(frames, ignore_index=True)


def build_comparison() -> pd.DataFrame:
    station = load_station_files()
    daily = pd.read_csv(DATA_INTERIM / "daily_weather.csv", parse_dates=["date"])
    rows = []
    for (region, year), group in station.groupby(["region", "year"]):
        month = int(group["date"].dt.month.iloc[0])
        station_tmean = group["tmean"].mean()
        station_precip = group["precip"].sum()
        for source_id, source_info in SOURCES.items():
            if source_id == 3:
                continue
            subset = daily[
                (daily["region"] == region)
                & (daily["date"].dt.year == year)
                & (daily["date"].dt.month == month)
                & (daily["source_id"] == source_id)
            ]
            rows.append(
                {
                    "region": region,
                    "year": year,
                    "month": month,
                    "station": group["station"].iloc[0],
                    "source_id": source_id,
                    "source": source_info["name"],
                    "station_tmean": round(station_tmean, 2),
                    "source_tmean": round(subset["tmean"].mean(), 2),
                    "delta_tmean": round(subset["tmean"].mean() - station_tmean, 2),
                    "station_precip": round(station_precip, 1),
                    "source_precip": round(subset["precip"].sum(), 1),
                    "delta_precip": round(subset["precip"].sum() - station_precip, 1),
                }
            )
    return pd.DataFrame(rows)


def plot(comparison: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{row.station}\n{row.year}, {'NASA' if row.source_id == 1 else 'ERA5'}"
        for row in comparison.itertuples()
    ]
    x = range(len(comparison))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar([i - 0.2 for i in x], comparison["station_tmean"], width=0.4, label="станция")
    axes[0].bar([i + 0.2 for i in x], comparison["source_tmean"], width=0.4, label="реанализ")
    axes[0].set_ylabel("°C")
    axes[0].set_title("Средняя температура мая")
    axes[0].set_xticks(list(x), labels, rotation=25, ha="right", fontsize=8)
    axes[0].legend()
    axes[1].bar([i - 0.2 for i in x], comparison["station_precip"], width=0.4, label="станция")
    axes[1].bar([i + 0.2 for i in x], comparison["source_precip"], width=0.4, label="реанализ")
    axes[1].set_ylabel("мм")
    axes[1].set_title("Сумма осадков за май")
    axes[1].set_xticks(list(x), labels, rotation=25, ha="right", fontsize=8)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def write_report(comparison: pd.DataFrame) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    temp_bias = comparison["delta_tmean"].abs().mean()
    precip_rel = (
        (comparison["delta_precip"].abs() / comparison["station_precip"]).mean() * 100
    )
    lines = [
        "# Проверка реанализа по станциям (pogodaiklimat.ru)",
        "",
        "Полноценный станционный ряд Росгидромета получить не удалось "
        "(см. docs/meteo_ru_attempt.md), поэтому взяты две станции и один месяц "
        "(май 2015 и май 2020 — один и тот же месяц двух лет). Станционные 3-часовые наблюдения переведены в "
        "местное время (UTC+3) и агрегированы в суточные.",
        "",
        "Ограничение: станция и точка реанализа различаются по положению и высоте, "
        "поэтому сравнение показывает порядок величин и наличие систематического смещения, "
        "а не точность модели.",
        "",
        "| Станция | Год | Источник | T станции, °C | T реанализа, °C | ΔT | Осадки станции, мм | Осадки реанализа, мм | Δ осадков |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in comparison.itertuples(index=False):
        source = "NASA POWER" if row.source_id == 1 else "ERA5"
        lines.append(
            f"| {row.station} | {row.year} | {source} | {row.station_tmean} | "
            f"{row.source_tmean} | {row.delta_tmean:+} | {row.station_precip} | "
            f"{row.source_precip} | {row.delta_precip:+} |"
        )
    lines += [
        "",
        f"Среднее абсолютное смещение температуры: **{temp_bias:.2f} °C**. "
        f"Среднее относительное расхождение осадков: **{precip_rel:.0f}%**.",
        "",
        "## Выводы",
        "",
        "- Температура реанализа по модулю отклоняется от станции на десятые доли градуса "
        "при месячном осреднении — для сезонных агрегатов это приемлемо.",
        "- Осадки расходятся сильнее: реанализ сглаживает локальные ливни, а станция "
        "фиксирует осадки в точке. Поэтому признаки «осадки май–июнь» в модели нужно "
        "трактовать как региональный фон, а не как точное количество на поле.",
        "- Источники NASA POWER и ERA5 систематически расходятся между собой "
        "(см. ноутбук 02): разница касается и осадков, и числа заморозков. "
        "Это ограничение данных, а не ошибка расчёта.",
        "",
        "Рисунок: `reports/figures/station_vs_reanalysis.png`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    matplotlib.use("Agg")
    comparison = build_comparison()
    comparison.to_csv(TABLE_PATH, index=False, encoding="utf-8")
    plot(comparison)
    write_report(comparison)
    print(comparison.to_string(index=False))
    print(f"Отчёт: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
