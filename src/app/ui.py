"""Общие элементы интерфейса: пояснения к разделам и русские названия колонок."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

LBL = {
    "year": "Год", "region": "Регион", "district": "Округ", "yield_c_ha": "Урожайность, ц/га", "gtk": "ГТК (май–июнь)",
    "weather_source": "Источник погоды", "risk_level": "Уровень риска", "model_name": "Модель", "y_true": "Факт, ц/га",
    "y_pred": "Прогноз, ц/га", "precip_oct_jun": "Осадки октябрь–июнь, мм", "precip_may_jun": "Осадки май–июнь, мм",
    "tmean_season": "Средняя температура сезона, °C", "hot_days": "Дней с жарой выше 30 °C", "frost_days": "Дней с заморозком ниже 0 °C",
    "intense_frost_days": "Дней с сильным заморозком (−2 °C и ниже)", "gtk_class": "Увлажнение по ГТК",
    "weather_coverage": "Покрытие сезона данными", "gtk_coverage": "Покрытие мая–июня данными", "weather_quality": "Качество погоды",
    "drought_flag": "Засуха", "severe_drought_flag": "Сильная засуха", "frost_flag": "Сильные заморозки", "heat_flag": "Жара",
    "region_id": "Код региона", "crop": "Культура", "unit": "Единицы", "scope": "Охват хозяйств", "source": "Источник данных",
    "quality_flag": "Метка качества", "quality_note": "Примечание о качестве", "n_years": "Лет данных", "first_year": "Первый год",
    "last_year": "Последний год", "mean_yield": "Средняя урожайность, ц/га", "model_cohort": "Группа для моделей",
    "feature": "Признак", "pearson_r": "Корреляция источников (Пирсон)", "mean_abs_difference": "Средняя разница источников",
    "split": "Схема проверки", "n": "Наблюдений", "MAE": "Ошибка MAE, ц/га", "RMSE": "Ошибка RMSE, ц/га", "R2": "R² (1 — идеально)",
    "naive_MAE": "Ошибка наивного прогноза, ц/га", "MAE_improvement_vs_naive_pct": "Лучше наивного, %",
}


def guide(what: str, why: str, how: str):
    """Блок «Что это, зачем, как читать» в начале раздела."""
    e = html.escape
    st.markdown(f'<div class="guide"><b>Что это:</b> {e(what)}<br><b>Зачем:</b> {e(why)}<br><b>Как читать:</b> {e(how)}</div>', unsafe_allow_html=True)


def ru(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Подмножество колонок с русскими названиями; логические значения как «да / нет»."""
    d = df[[c for c in cols if c in df.columns]].copy() if cols else df.copy()
    for c in d.columns:
        if d[c].dtype == bool or set(d[c].dropna().unique()) <= {True, False, 0.0, 1.0} and c.endswith("_flag"):
            d[c] = d[c].map({True: "да", False: "нет", 1.0: "да", 0.0: "нет"})
    return d.rename(columns=LBL)
