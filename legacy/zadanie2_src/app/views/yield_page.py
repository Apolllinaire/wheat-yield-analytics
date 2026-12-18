"""Страница «Урожайность» — место участницы №1.

Страница намеренно не подменяет её работу: если clean_yield ещё нет,
показывается ожидаемый формат данных. Когда файл появится, график
строится автоматически.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATA_INTERIM, DATA_PROCESSED


def _load_yield() -> pd.DataFrame | None:
    for candidate in (DATA_PROCESSED / "clean_yield.csv", DATA_INTERIM / "clean_yield.csv"):
        if candidate.exists():
            frame = pd.read_csv(candidate)
            return frame
    return None


def render() -> None:
    st.title("Урожайность")
    frame = _load_yield()
    if frame is None:
        st.info(
            "Здесь будет страница участницы №1: выбор региона, график урожайности "
            "по годам с линией тренда, таблица и сравнение с FAOSTAT.\n\n"
            "Ожидаемый файл: `data/processed/clean_yield.csv` "
            "(колонки: `region`, `year`, `yield_c_ha`)."
        )
        return
    st.caption("Данные из clean_yield.csv участницы №1.")
    if {"region", "year", "yield_c_ha"}.issubset(frame.columns):
        regions = sorted(frame["region"].dropna().unique())
        selected = st.multiselect("Регионы", regions, default=regions[:3])
        subset = frame[frame["region"].isin(selected)]
        figure = px.line(
            subset.sort_values("year"),
            x="year",
            y="yield_c_ha",
            color="region",
            markers=True,
            labels={"year": "Год", "yield_c_ha": "Урожайность, ц/га", "region": "Регион"},
        )
        st.plotly_chart(figure, width="stretch")
        st.dataframe(subset, width="stretch", hide_index=True)
    else:
        st.warning("В clean_yield.csv нет ожидаемых колонок region, year, yield_c_ha.")
        st.dataframe(frame.head(20), width="stretch")
