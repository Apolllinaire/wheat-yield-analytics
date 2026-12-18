"""Страница «Модель и прогноз»: как обучена модель и прогноз на будущие годы."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import forecast as F
from src import future
from src.app.ui import guide
from src.config import REPORTS

PILOT = ("Пилотная модель: обучена на 24 наблюдениях (6 регионов × 2021–2024). Прогноз на будущее строится по сценариям погоды "
         "из прошлых лет, это не метеопрогноз. Используйте его как ориентир для анализа, а не для решений на практике.")
COLORS = {"ERA5 (Open-Meteo)": "#6d4fe0", "NASA POWER": "#2bb8a6"}


@st.cache_data(show_spinner=False)
def _load(use_trend: bool, version: float):
    if use_trend:
        return future.load_or_build()
    return future.build(use_trend=False)


def _version() -> float:
    return future.OUT_FORECASTS.stat().st_mtime if future.OUT_FORECASTS.exists() else 0.0


def _training_tab():
    source = st.selectbox("Погодный источник, на котором обучена модель", list(F.SOURCES), key="train_src")
    tag = F.SOURCES[source]
    train = F.load_training(source)
    bundle = F.load_bundle(source)
    c = st.columns(4)
    c[0].metric("Строк для обучения", len(train))
    c[1].metric("Регионов", train.region.nunique())
    c[2].metric("Годы", f"{int(train.year.min())}–{int(train.year.max())}")
    c[3].metric("Модель", bundle["name"])
    st.caption("Плитки: сколько строк, регионов и какие годы использованы; «Модель» — лучшая по проверке. Берутся только годы, где есть и урожайность, и полная погода сезона. 2025 год не используется: погода за него собрана неполно. "
               "Модель учится предсказывать отклонение урожайности от обычного уровня региона.")
    mp = REPORTS / f"ml_pilot_metrics_{tag}.csv"
    if mp.exists():
        m = pd.read_csv(mp)
        piv = m.pivot(index="model", columns="scheme", values="MAE").round(2).reset_index().sort_values("loyo")
        a, b = st.columns([1, 1])
        a.markdown("**Ошибка моделей, ц/га (меньше — лучше)**")
        a.caption("baseline_* — простые «наивные» прогнозы, с ними сравниваем модели. loyo — скрываем один год; walk-forward — учимся на прошлом, прогнозируем следующий год.")
        a.dataframe(piv.rename(columns={"loyo": "скрываем год (loyo)", "walk_forward": "walk-forward"}), hide_index=True, use_container_width=True)
        fig = px.bar(piv.melt("model", var_name="проверка", value_name="MAE"), x="model", y="MAE", color="проверка", barmode="group")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="", yaxis_title="Ошибка MAE, ц/га")
        b.plotly_chart(fig, use_container_width=True)
        b.caption("Чем ниже столбец, тем точнее. Модель полезна, если её столбец ниже «baseline_region_mean».")
    pp = REPORTS / "predictions" / f"ml_pilot_predictions_{tag}.csv"
    if pp.exists():
        d = pd.read_csv(pp)
        d = d[(d.scheme == "loyo") & (d.model == bundle["name"])]
        if not d.empty:
            fig = px.scatter(d, x="y_true", y="y_pred", color="region", hover_data=["year"],
                             labels={"y_true": "Факт, ц/га", "y_pred": "Прогноз, ц/га"}, title=f"Факт и прогноз ({bundle['name']}, проверка loyo)")
            lo, hi = d[["y_true", "y_pred"]].min().min() - 3, d[["y_true", "y_pred"]].max().max() + 3
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="идеал"))
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Каждая точка — регион и год, который модель не видела при обучении. Чем ближе точка к пунктирной диагонали, тем точнее прогноз.")
    sp = REPORTS / f"ml_pilot_feature_signal_{tag}.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        s["признак"] = s.feature.map(F.FEATURE_LABELS)
        fig = px.bar(s.sort_values("spearman_with_anomaly"), x="spearman_with_anomaly", y="признак", orientation="h",
                     title="Связь признаков с отклонением урожайности (Спирмен, не причинность)")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Столбец вправо — при большем значении показателя урожайность выше; влево — ниже. Это связь, а не доказанная причина.")
    st.info("Если у источника NASA POWER модель не лучше наивного прогноза «средняя региона», это видно в таблице выше: вывод неустойчив.")


def _future_tab():
    c1, c2, c3 = st.columns([2, 1, 2])
    use_trend = c3.checkbox("Учитывать климатический тренд", True,
                            help="Сценарии = линейный тренд признаков по годам + отклонения прошлых сезонов. Без тренда: просто прошлые сезоны.")
    summ, scen, trends = _load(use_trend, _version() if use_trend else 0.0)
    region = c1.selectbox("Регион", sorted(summ.region.unique()))
    year = int(c2.selectbox("Год прогноза", sorted(summ.year.unique())))
    s = summ[summ.region == region]
    base = float(s.base_yield.iloc[0])

    fig = go.Figure()
    for src, col in COLORS.items():
        d = s[s.source == src].sort_values("year")
        fig.add_trace(go.Scatter(x=list(d.year) + list(d.year[::-1]), y=list(d.p90) + list(d.p10[::-1]), fill="toself",
                                 fillcolor="rgba(109,79,224,.10)", line=dict(width=0),
                                 name=f"{src.split(' (')[0]}: P10–P90", hoverinfo="skip", showlegend=True))
        fig.add_trace(go.Scatter(x=d.year, y=d.p50, mode="lines+markers", name=f"{src.split(' (')[0]}: медиана", line=dict(color=col)))
    fig.add_hline(y=base, line_dash="dash", line_color="#2b2750", annotation_text=f"норма региона {base:.1f}")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="урожайность, ц/га",
                      title=f"{region}: прогноз по годам (медиана и разброс сценариев погоды)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Линия — ожидаемая урожайность (медиана), светлая полоса — разброс сценариев погоды (от 10-го до 90-го процентиля), пунктир — обычная урожайность региона. Две линии — две модели, обученные на разных источниках погоды.")

    st.markdown(f"**Прогноз на {year} год**")
    cols = st.columns(len(F.SOURCES))
    for col, src in zip(cols, F.SOURCES):
        r = s[(s.source == src) & (s.year == year)].iloc[0]
        col.metric(f"{src.split(' (')[0]}: медиана, ц/га", f"{r.p50:.1f}")
        col.caption(f"Разброс погоды P10–P90: {r.p10:.1f}–{r.p90:.1f}. С учётом типичной ошибки модели: {r.low:.1f}–{r.high:.1f} ц/га. "
                    f"Засуха в {r.prob_drought*100:.0f} % сценариев; ниже нормы региона в {r.prob_below_norm*100:.0f} %.")
    d = scen[(scen.region == region) & (scen.year == year)]
    h = px.histogram(d, x="pred", color="source", nbins=12, barmode="overlay", opacity=.6,
                     labels={"pred": "Прогноз при сценарии погоды, ц/га"}, title=f"Распределение прогноза по {d.scenario_year.nunique()} сценариям погоды")
    h.add_vline(x=base, line_dash="dash", line_color="#2b2750")
    h.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(h, use_container_width=True)
    st.caption("Гистограмма: каждый столбик показывает, в скольких сценариях погоды прогноз получился в этом диапазоне. Тёмная пунктирная линия — норма региона; слева от неё — сценарии ниже нормы.")

    with st.expander("Таблица прогнозов всех регионов на выбранный год"):
        t = summ[summ.year == year][["region", "source", "base_yield", "p10", "p50", "p90", "low", "high", "prob_drought", "prob_below_norm"]].round(2)
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.download_button("Скачать прогнозы (CSV)", summ.to_csv(index=False).encode("utf-8-sig"), file_name="future_forecasts.csv", mime="text/csv")
    with st.expander("Как строится прогноз"):
        st.markdown("1. Берём погодные сезоны региона 2001–2024 (по каждому источнику).\n"
                    "2. Для каждого признака считаем линейный тренд по годам; сценарий будущего года = тренд + отклонение конкретного прошлого сезона.\n"
                    "3. Каждый сценарий подаём в обученную модель: прогноз = норма региона + поправка на погоду.\n"
                    "4. По сценариям получаем медиану, разброс P10–P90 и вероятности событий. Типичная ошибка модели (loyo) показана отдельно.")
    if st.button("Пересчитать и сохранить прогнозы"):
        future.save()
        st.cache_data.clear()
        st.rerun()
    st.warning(PILOT)


def render():
    st.subheader("Модель и прогноз на будущие годы")
    guide("обученная модель и её прогноз урожайности на 2026–2030 годы. Погоды будущего года никто не знает, поэтому прогноз строится по 24 сценариям погоды из прошлых лет.",
          "получить ожидаемую урожайность с разбросом и вероятностью засухи; результаты затем анализирует раздел «Аналитический модуль».",
          "вкладка «Как обучена модель» — на чём училась и насколько точна; вкладка «Прогноз на будущие годы» — выберите регион и год, график покажет ожидаемую урожайность и разброс.")
    t1, t2 = st.tabs(["🧠 Как обучена модель", "🔮 Прогноз на будущие годы"])
    with t1:
        _training_tab()
    with t2:
        _future_tab()
