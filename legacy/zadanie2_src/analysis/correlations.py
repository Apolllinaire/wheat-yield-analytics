"""Связь погодных признаков с урожайностью (после получения clean_yield)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    DB_PATH,
    FIGURES_DIR,
    NASA_SOURCE_ID,
    REGIONS,
)

FEATURE_LABELS = {
    "precip_may_jun": "Осадки май–июнь, мм",
    "precip_apr_jul": "Осадки апрель–июль, мм",
    "gtk_may_jun": "ГТК май–июнь",
    "gtk_apr_jul": "ГТК апрель–июль",
    "tmean_veg_apr_jul": "T вегетации, °C",
    "days_tmax_gt30": "Дней с Tmax > 30 °C",
    "frost_days_aprmay": "Дней заморозков",
}
REGION_ALIASES = {"region", "region_name", "субъект", "название", "регион"}
YEAR_ALIASES = {"year", "год"}
YIELD_ALIASES = {"yield_c_ha", "yield", "урожайность", "value", "значение", "yield_ц_га"}


def _find_columns(frame: pd.DataFrame) -> dict[str, str]:
    lowered = {column.lower(): column for column in frame.columns}
    mapping = {}
    for aliases, target in (
        (REGION_ALIASES, "region"),
        (YEAR_ALIASES, "year"),
        (YIELD_ALIASES, "yield_c_ha"),
    ):
        for alias in aliases:
            if alias in lowered:
                mapping[target] = lowered[alias]
                break
    missing = {"region", "year", "yield_c_ha"} - mapping.keys()
    if missing:
        raise ValueError(
            "В clean_yield нет колонок: " + ", ".join(sorted(missing))
            + f"; есть: {list(frame.columns)}"
        )
    return mapping


def load_clean_yield(path: Path | None = None) -> pd.DataFrame | None:
    """Читает урожайность из CSV участницы №1 или из таблицы clean_yield."""
    if path is not None:
        candidates = [Path(path)]
    else:
        candidates = [
            DATA_PROCESSED / "clean_yield.csv",
            DATA_INTERIM / "clean_yield.csv",
        ]
    for candidate in candidates:
        if candidate.exists():
            frame = pd.read_csv(candidate)
            mapping = _find_columns(frame)
            frame = frame.rename(columns={value: key for key, value in mapping.items()})
            frame = frame[["region", "year", "yield_c_ha"]].copy()
            frame["region"] = frame["region"].astype(str).str.strip()
            frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
            frame["yield_c_ha"] = pd.to_numeric(frame["yield_c_ha"], errors="coerce")
            return frame.dropna(subset=["year", "yield_c_ha"])

    if DB_PATH.exists():
        connection = sqlite3.connect(DB_PATH)
        try:
            frame = pd.read_sql_query(
                """
                SELECT r.name AS region, c.year, c.yield_c_ha
                FROM clean_yield c JOIN regions r ON r.id = c.region_id
                WHERE c.yield_c_ha IS NOT NULL
                """,
                connection,
            )
        finally:
            connection.close()
        if not frame.empty:
            return frame
    return None


def merge_with_features(
    yield_frame: pd.DataFrame, features: pd.DataFrame, source_id: int = NASA_SOURCE_ID
) -> pd.DataFrame:
    weather = features[features["source_id"] == source_id].copy()
    merged = yield_frame.merge(weather, on=["region", "year"], how="inner")
    known_regions = {region["name"] for region in REGIONS}
    merged = merged[merged["region"].isin(known_regions)].copy()
    if merged.empty:
        raise ValueError(
            "После объединения нет строк: проверьте названия регионов в clean_yield "
            f"(ожидаются: {sorted(known_regions)})"
        )
    return merged.sort_values(["region", "year"]).reset_index(drop=True)


def add_trend(merged: pd.DataFrame) -> pd.DataFrame:
    """Линейный тренд по годам внутри региона и отклонение от него."""
    frame = merged.copy()
    frame["yield_trend"] = np.nan
    frame["yield_resid"] = np.nan
    for _, indices in frame.groupby("region").groups.items():
        group = frame.loc[indices]
        if len(group) < 3:
            continue
        coefficients = np.polyfit(group["year"], group["yield_c_ha"], 1)
        trend = np.polyval(coefficients, group["year"])
        frame.loc[indices, "yield_trend"] = trend
        frame.loc[indices, "yield_resid"] = group["yield_c_ha"] - trend
    return frame


def _pearson(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return float("nan"), float("nan"), len(pair)
    r, p = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
    return float(r), float(p), len(pair)


def correlation_report(merged: pd.DataFrame) -> pd.DataFrame:
    """Пирсоновские корреляции для урожайности и её отклонения от тренда."""
    rows = []
    frames = [("Все регионы", merged)] + list(merged.groupby("region"))
    for region, group in frames:
        for target in ("yield_c_ha", "yield_resid"):
            for feature, label in FEATURE_LABELS.items():
                if feature not in group:
                    continue
                r, p, n = _pearson(group[feature], group[target])
                rows.append(
                    {
                        "region": region,
                        "target": target,
                        "feature": feature,
                        "feature_label": label,
                        "r": round(r, 3) if r == r else np.nan,
                        "p_value": round(p, 4) if p == p else np.nan,
                        "n": n,
                        "significant_05": bool(p == p and p < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def plot_scatter_grid(merged: pd.DataFrame, path: Path | None = None) -> Path:
    features = ["precip_may_jun", "gtk_may_jun", "tmean_veg_apr_jul",
                "days_tmax_gt30", "frost_days_aprmay", "precip_apr_jul"]
    features = [feature for feature in features if feature in merged]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for axis, feature in zip(axes.flat, features):
        subset = merged.dropna(subset=[feature, "yield_resid"])
        axis.scatter(subset[feature], subset["yield_resid"], s=16, alpha=0.65)
        if len(subset) >= 3:
            coefficients = np.polyfit(subset[feature], subset["yield_resid"], 1)
            x_line = np.linspace(subset[feature].min(), subset[feature].max(), 50)
            axis.plot(x_line, np.polyval(coefficients, x_line), color="crimson")
            r, p, _ = _pearson(subset[feature], subset["yield_resid"])
            axis.set_title(f"{FEATURE_LABELS[feature]}\nr={r:.2f}, p={p:.3f}", fontsize=9)
        axis.axhline(0, color="grey", linewidth=0.8, linestyle=":")
        axis.set_ylabel("Урожайность − тренд, ц/га", fontsize=8)
        axis.grid(alpha=0.2, linestyle=":")
    for axis in list(axes.flat)[len(features):]:
        axis.axis("off")
    fig.suptitle("Связь погодных признаков с отклонением урожайности от тренда")
    fig.tight_layout()
    output = path or FIGURES_DIR / "yield_correlations.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_heatmap(report: pd.DataFrame, path: Path | None = None) -> Path:
    residual = report[report["target"] == "yield_resid"]
    pivot = residual.pivot_table(index="region", columns="feature", values="r")
    order = ["Все регионы"] + [region["name"] for region in REGIONS if region["name"] in pivot.index]
    pivot = pivot.reindex([region for region in order if region in pivot.index])
    pivot = pivot[[feature for feature in FEATURE_LABELS if feature in pivot.columns]]

    fig, axis = plt.subplots(figsize=(11, 4.8))
    image = axis.imshow(pivot.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(pivot.columns)),
                    [FEATURE_LABELS[column] for column in pivot.columns],
                    rotation=30, ha="right", fontsize=8)
    axis.set_yticks(range(len(pivot.index)), pivot.index, fontsize=8)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.values[row, column]
            if value == value:
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label="r (Пирсон)")
    axis.set_title("Корреляция отклонения урожайности от тренда с погодными признаками")
    fig.tight_layout()
    output = path or FIGURES_DIR / "correlation_heatmap.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main() -> None:
    matplotlib.use("Agg")
    yield_frame = load_clean_yield()
    if yield_frame is None:
        print(
            "clean_yield не найден. Положите data/processed/clean_yield.csv "
            "(колонки: region, year, yield_c_ha) или заполните таблицу clean_yield."
        )
        return
    features = pd.read_csv(DATA_PROCESSED / "season_features.csv")
    merged = add_trend(merge_with_features(yield_frame, features))
    report = correlation_report(merged)
    print(report[report["target"] == "yield_resid"].sort_values("r").to_string(index=False))
    plot_scatter_grid(merged)
    plot_heatmap(report)


if __name__ == "__main__":
    main()
