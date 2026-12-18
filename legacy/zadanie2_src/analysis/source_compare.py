"""Сравнение погодных источников NASA POWER и ERA5."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ERA5_SOURCE_ID, FIGURES_DIR, NASA_SOURCE_ID


def pair_sources(daily: pd.DataFrame) -> pd.DataFrame:
    """Inner join двух источников по (регион, дата)."""
    left = daily[daily["source_id"] == NASA_SOURCE_ID]
    right = daily[daily["source_id"] == ERA5_SOURCE_ID]
    return left.merge(
        right, on=["region_id", "region", "date"], suffixes=("_nasa", "_era5")
    )


def daily_metrics(pair: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (region_id, region), group in pair.groupby(["region_id", "region"]):
        clean = group.dropna(subset=["tmean_nasa", "tmean_era5", "precip_nasa", "precip_era5"])
        rows.append(
            {
                "region_id": region_id,
                "region": region,
                "n_days": len(clean),
                "corr_tmean_daily": round(clean["tmean_nasa"].corr(clean["tmean_era5"]), 3),
                "corr_precip_daily": round(
                    clean["precip_nasa"].corr(clean["precip_era5"]), 3
                ),
                "bias_tmean": round(
                    (clean["tmean_nasa"] - clean["tmean_era5"]).mean(), 2
                ),
                "mae_tmean": round(
                    (clean["tmean_nasa"] - clean["tmean_era5"]).abs().mean(), 2
                ),
                "bias_precip_daily": round(
                    (clean["precip_nasa"] - clean["precip_era5"]).mean(), 3
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("region_id")


def monthly_bias(pair: pd.DataFrame) -> pd.DataFrame:
    pair = pair.copy()
    pair["month"] = pair["date"].dt.month
    rows = []
    for (region, month), group in pair.groupby(["region", "month"]):
        rows.append(
            {
                "region": region,
                "month": month,
                "bias_tmean": (group["tmean_nasa"] - group["tmean_era5"]).mean(),
                "bias_precip_daily": (group["precip_nasa"] - group["precip_era5"]).mean(),
                "bias_precip_monthly": (
                    group.groupby(group["date"].dt.year)["precip_nasa"].sum()
                    - group.groupby(group["date"].dt.year)["precip_era5"].sum()
                ).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["region", "month"]).reset_index(drop=True)


def gtk_comparison(features: pd.DataFrame) -> pd.DataFrame:
    subset = features[["region", "year", "source_id", "gtk_may_jun", "gtk_class"]]
    wide = subset.pivot_table(
        index=["region", "year"], columns="source_id", values="gtk_may_jun"
    ).reset_index()
    wide = wide.rename(columns={NASA_SOURCE_ID: "gtk_nasa", ERA5_SOURCE_ID: "gtk_era5"})
    classes = subset.pivot_table(
        index=["region", "year"], columns="source_id", values="gtk_class", aggfunc="first"
    ).reset_index()
    classes = classes.rename(
        columns={NASA_SOURCE_ID: "class_nasa", ERA5_SOURCE_ID: "class_era5"}
    )
    wide = wide.merge(classes, on=["region", "year"], how="left")
    wide["gtk_diff"] = wide["gtk_nasa"] - wide["gtk_era5"]
    wide["same_class"] = wide["class_nasa"] == wide["class_era5"]
    return wide


def gtk_summary(gtk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, group in gtk.groupby("region"):
        rows.append(
            {
                "region": region,
                "corr_gtk": round(group["gtk_nasa"].corr(group["gtk_era5"]), 3),
                "mean_gtk_nasa": round(group["gtk_nasa"].mean(), 2),
                "mean_gtk_era5": round(group["gtk_era5"].mean(), 2),
                "mean_abs_diff": round(group["gtk_diff"].abs().mean(), 3),
                "max_abs_diff": round(group["gtk_diff"].abs().max(), 3),
                "class_agreement": round(group["same_class"].mean() * 100, 1),
            }
        )
    pooled = {
        "region": "Все регионы",
        "corr_gtk": round(gtk["gtk_nasa"].corr(gtk["gtk_era5"]), 3),
        "mean_gtk_nasa": round(gtk["gtk_nasa"].mean(), 2),
        "mean_gtk_era5": round(gtk["gtk_era5"].mean(), 2),
        "mean_abs_diff": round(gtk["gtk_diff"].abs().mean(), 3),
        "max_abs_diff": round(gtk["gtk_diff"].abs().max(), 3),
        "class_agreement": round(gtk["same_class"].mean() * 100, 1),
    }
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([pooled])], ignore_index=True)


def save_figures(metrics: pd.DataFrame, gtks: pd.DataFrame, monthly: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].bar(metrics["region"], metrics["bias_tmean"], color="#4C72B0")
    axes[0].set_title("Смещение Tmean: NASA POWER − ERA5, °C")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(metrics["region"], metrics["corr_precip_daily"], color="#55A868")
    axes[1].set_title("Корреляция суточных осадков NASA / ERA5")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "source_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for region, group in gtks.groupby("region"):
        axes[0].plot(group["year"], group["gtk_nasa"], label=f"{region} — NASA", linewidth=1)
        axes[0].plot(
            group["year"],
            group["gtk_era5"],
            linestyle="--",
            label=f"{region} — ERA5",
            linewidth=1,
        )
    axes[0].set_title("ГТК май–июнь по источникам")
    axes[0].set_ylabel("ГТК")
    axes[0].legend(fontsize=6, ncol=2)
    axes[0].grid(alpha=0.25, linestyle=":")

    axes[1].scatter(gtks["gtk_era5"], gtks["gtk_nasa"], s=18, alpha=0.7)
    limit = [0, max(gtks["gtk_nasa"].max(), gtks["gtk_era5"].max()) * 1.05]
    axes[1].plot(limit, limit, color="grey", linestyle=":")
    axes[1].set_xlabel("ГТК ERA5")
    axes[1].set_ylabel("ГТК NASA POWER")
    axes[1].set_title("ГТК: NASA POWER vs ERA5")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "gtk_sources.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from src.config import DATA_INTERIM, DATA_PROCESSED

    matplotlib.use("Agg")
    daily = pd.read_csv(DATA_INTERIM / "daily_weather.csv", parse_dates=["date"])
    features = pd.read_csv(DATA_PROCESSED / "season_features.csv")
    pair = pair_sources(daily)
    metrics = daily_metrics(pair)
    monthly = monthly_bias(pair)
    gtks = gtk_comparison(features)
    summary = gtk_summary(gtks)
    monthly.to_csv(DATA_INTERIM / "monthly_source_bias.csv", index=False, encoding="utf-8")
    summary.to_csv(DATA_INTERIM / "gtk_source_summary.csv", index=False, encoding="utf-8")
    save_figures(metrics, gtks, monthly)
    print(metrics.to_string(index=False))
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
