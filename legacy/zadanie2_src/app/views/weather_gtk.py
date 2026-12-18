"""Страница «Погода и ГТК»."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    ERA5_SOURCE_ID,
    GTK_DROUGHT_THRESHOLD,
    GTK_WATERLOG_THRESHOLD,
    NASA_SOURCE_ID,
    REGION_NAMES,
)
from src.analysis.source_compare import daily_metrics, gtk_comparison, gtk_summary, pair_sources

FEATURES_PATH = DATA_PROCESSED / "season_features.csv"
DAILY_PATH = DATA_INTERIM / "daily_weather.csv"
SOURCE_LABELS = {NASA_SOURCE_ID: "NASA POWER", ERA5_SOURCE_ID: "ERA5"}


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_csv(FEATURES_PATH)


@st.cache_data
def load_daily() -> pd.DataFrame:
    return pd.read_csv(DAILY_PATH, parse_dates=["date"])


@st.cache_data
def source_summary(daily: pd.DataFrame, features: pd.DataFrame):
    pair = pair_sources(daily)
    metrics = daily_metrics(pair)
    gtks = gtk_comparison(features)
    summary = gtk_summary(gtks)
    return metrics, summary


def gtk_figure(region: str, features: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for source_id, dash in ((NASA_SOURCE_ID, "solid"), (ERA5_SOURCE_ID, "dash")):
        subset = features[
            (features["region"] == region) & (features["source_id"] == source_id)
        ].sort_values("year")
        fig.add_trace(
            go.Scatter(
                x=subset["year"],
                y=subset["gtk_may_jun"],
                mode="lines+markers",
                name=SOURCE_LABELS[source_id],
                line={"dash": dash, "width": 2},
                marker={"size": 4},
                hovertemplate="%{x}: ГТК %{y:.2f}<extra></extra>",
            )
        )
    bands = [
        (0, 0.5, "#f4b6b6", "сильная засуха"),
        (0.5, 0.7, "#f9d9a6", "засуха"),
        (0.7, 1.5, "#c9e8c9", "оптимум"),
        (1.5, 3.5, "#b9d8f2", "переувлажнение"),
    ]
    for low, high, color, label in bands:
        fig.add_hrect(
            y0=low,
            y1=high,
            fillcolor=color,
            opacity=0.45,
            line_width=0,
            annotation_text=label,
            annotation_position="right",
            annotation_font_size=10,
        )
    fig.add_hline(y=GTK_DROUGHT_THRESHOLD, line_dash="dot", line_color="#8b4513")
    fig.add_hline(y=GTK_WATERLOG_THRESHOLD, line_dash="dot", line_color="#1f4e79")
    fig.update_layout(
        height=460,
        margin={"l": 10, "r": 70, "t": 30, "b": 10},
        yaxis_title="ГТК май–июнь",
        xaxis_title="Год урожая",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        hovermode="x unified",
    )
    return fig


def daily_figure(region: str, source_id: int, year: int, daily: pd.DataFrame) -> go.Figure:
    subset = daily[
        (daily["region"] == region)
        & (daily["source_id"] == source_id)
        & (daily["date"].dt.year == year)
    ].sort_values("date")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=subset["date"], y=subset["tmax"], name="Tmax", line={"color": "#d62728"}),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=subset["date"], y=subset["tmin"], name="Tmin", line={"color": "#1f77b4"}),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=subset["date"], y=subset["tmean"], name="Tmean", line={"color": "#444"}),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=subset["date"], y=subset["precip"], name="Осадки, мм", marker_color="#8cbcb9"),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Температура, °C", secondary_y=False)
    fig.update_yaxes(title_text="Осадки, мм/сут", secondary_y=True, showgrid=False)
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        hovermode="x unified",
    )
    return fig


def render() -> None:
    st.title("Погода и ГТК")
    st.caption(
        "NASA POWER и ERA5, 6 регионов ЮФО и ЦФО, 2000–2024. "
        "Одна точка на регион; ГТК — по методике Селянинова."
    )

    if not FEATURES_PATH.exists() or not DAILY_PATH.exists():
        st.error(
            "Нет подготовленных данных. Выполните:\n\n"
            "```\npython -m src.data_loading.load_all\n"
            "python -m src.cleaning.weather\n"
            "python -m src.features.season_features\n```"
        )
        return

    features = load_features()
    daily = load_daily()

    with st.sidebar:
        st.divider()
        region = st.selectbox("Регион", REGION_NAMES, index=0)
        source_label = st.radio("Источник", ["NASA POWER", "ERA5"], index=0)
        source_id = NASA_SOURCE_ID if source_label == "NASA POWER" else ERA5_SOURCE_ID

    region_features = features[(features["region"] == region)].sort_values(["source_id", "year"])
    selected = region_features[region_features["source_id"] == source_id].sort_values("year")
    latest = selected.iloc[-1]
    drought_years = selected[selected["gtk_may_jun"] < GTK_DROUGHT_THRESHOLD]

    columns = st.columns(4)
    columns[0].metric("ГТК последнего сезона", f"{latest['gtk_may_jun']:.2f}")
    columns[1].metric("Класс увлажнения", latest["gtk_class"])
    columns[2].metric("Средний ГТК", f"{selected['gtk_may_jun'].mean():.2f}")
    columns[3].metric("Лет с ГТК < 0,7", f"{len(drought_years)} из {len(selected)}")

    st.subheader(f"ГТК по годам: {region}")
    st.plotly_chart(gtk_figure(region, features), width="stretch")

    st.subheader("Сезонные признаки")
    table = selected[
        [
            "year",
            "precip_may_jun",
            "precip_apr_jul",
            "tmean_veg_apr_jul",
            "days_tmax_gt30",
            "frost_days_aprmay",
            "gtk_may_jun",
            "gtk_apr_jul",
            "gtk_class",
            "quality_flag",
        ]
    ].rename(
        columns={
            "year": "Год",
            "precip_may_jun": "Осадки май–июнь, мм",
            "precip_apr_jul": "Осадки апр–июль, мм",
            "tmean_veg_apr_jul": "T вегетации, °C",
            "days_tmax_gt30": "Дней > 30 °C",
            "frost_days_aprmay": "Дней заморозков",
            "gtk_may_jun": "ГТК май–июнь",
            "gtk_apr_jul": "ГТК апр–июль",
            "gtk_class": "Класс",
            "quality_flag": "Качество",
        }
    )
    st.dataframe(
        table.style.format(
            {
                "Осадки май–июнь, мм": "{:.1f}",
                "Осадки апр–июль, мм": "{:.1f}",
                "T вегетации, °C": "{:.2f}",
                "ГТК май–июнь": "{:.2f}",
                "ГТК апр–июль": "{:.2f}",
            }
        ),
        width="stretch",
        height=320,
    )

    st.subheader("Суточная погода за сезон")
    year = st.select_slider(
        "Год", options=sorted(daily["date"].dt.year.unique().tolist()), value=int(latest["year"])
    )
    st.plotly_chart(daily_figure(region, source_id, year, daily), width="stretch")

    st.divider()
    st.subheader("Сравнение источников")
    metrics, summary = source_summary(daily, features)

    left, right = st.columns(2)
    with left:
        st.markdown("**Суточные ряды: NASA POWER vs ERA5**")
        st.dataframe(
            metrics.rename(
                columns={
                    "region": "Регион",
                    "n_days": "Дней",
                    "corr_tmean_daily": "r (T)",
                    "corr_precip_daily": "r (осадки)",
                    "bias_tmean": "Bias T, °C",
                    "mae_tmean": "MAE T, °C",
                    "bias_precip_daily": "Bias осадков, мм/сут",
                }
            ).drop(columns=["region_id"]),
            width="stretch",
            hide_index=True,
        )
    with right:
        st.markdown("**ГТК май–июнь: совпадение источников**")
        st.dataframe(
            summary.rename(
                columns={
                    "region": "Регион",
                    "corr_gtk": "r (ГТК)",
                    "mean_gtk_nasa": "Средний ГТК NASA",
                    "mean_gtk_era5": "Средний ГТК ERA5",
                    "mean_abs_diff": "Средняя |Δ|",
                    "max_abs_diff": "Макс. |Δ|",
                    "class_agreement": "Совпадение классов, %",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Методика и ограничения"):
        st.markdown(
            """
            - **ГТК** = сумма осадков за май–июнь / (0,1 × сумма Tmean за дни выше +10 °C).
            - **Пороги:** < 0,5 — сильная засуха; 0,5–0,7 — засуха; 0,7–1,0 — недостаточное
              увлажнение; 1,0–1,5 — оптимум; > 1,5 — переувлажнение.
            - **Данные:** одна точка на регион (центр областного города). Регион в целом
              она не описывает — это ограничение стартового этапа.
            - **Источники:** NASA POWER (MERRA-2) и ERA5 через Open-Meteo. Классы ГТК
              совпадают лишь примерно в половине случаев, поэтому выводы о засухе
              устойчивы не для всех лет.
            - **Корреляция не доказывает причинность**, а ГТК — не прямой показатель
              ущерба урожаю.
            """
        )
