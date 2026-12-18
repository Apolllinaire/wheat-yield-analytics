"""Демо-дашборд «Урожайность озимой пшеницы». Запуск: streamlit run app/streamlit_app.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean_yield.csv"
RF = ROOT / "data" / "raw" / "rosstat_rf_winter_wheat_2021_2025.csv"
FAO = ROOT / "data" / "raw" / "faostat_russia_wheat_2000_2024.csv"

st.set_page_config(page_title="Урожайность озимой пшеницы", layout="wide")
st.title("Урожайность озимой пшеницы")
st.warning(
    "Демо-версия: данные Росстата за 2021–2025 гг. по шести пилотным регионам. "
    "Полный ряд ЕМИСС за 2000–2024 гг. ещё не загружен, поэтому тренды по пяти точкам — только ориентир."
)


@st.cache_data
def load():
    df = pd.read_csv(CLEAN)
    rf = pd.read_csv(RF).set_index("year")["yield_c_ha"]
    fao = pd.read_csv(FAO).set_index("year")["yield_c_ha"]
    return df, rf, fao


if not CLEAN.exists():
    st.error(f"Не найден файл {CLEAN}. Запустите сборку данных из README.")
    st.stop()

df, rf, fao = load()
wide = df.pivot(index="year", columns="region", values="yield_c_ha").sort_index()

tab1, tab2, tab3 = st.tabs(["Регион", "Сравнение регионов", "Национальный контекст"])

with tab1:
    region = st.selectbox("Выберите регион", sorted(wide.columns))
    g = df[df.region == region].sort_values("year")
    c1, c2, c3 = st.columns(3)
    c1.metric("Среднее за период, ц/га", f"{g.yield_c_ha.mean():.1f}")
    c2.metric("Коэф. вариации, %", f"{g.yield_c_ha.std() / g.yield_c_ha.mean() * 100:.1f}")
    worst = g.loc[g.yield_c_ha.idxmin()]
    c3.metric("Худший год", f"{int(worst.year)}", f"{worst.yield_c_ha:.1f} ц/га", delta_color="off")
    st.line_chart(g.set_index("year")["yield_c_ha"], y_label="ц/га")
    k = np.polyfit(g.year, g.yield_c_ha, 1)[0]
    st.caption(f"Линия по {len(g)} точкам: {k:+.2f} ц/га в год. Ориентир, не долгосрочный тренд.")
    st.dataframe(g[["year", "yield_c_ha", "quality_flag", "quality_note"]], hide_index=True)

with tab2:
    st.subheader("Все регионы")
    st.line_chart(wide, y_label="ц/га")
    year = st.select_slider("Год для сравнения", options=list(wide.index), value=int(wide.index.max()))
    st.bar_chart(wide.loc[year].sort_values(ascending=False), y_label=f"ц/га, {year}")
    st.subheader("Отклонение от среднего по региону, ц/га")
    st.dataframe((wide - wide.mean()).round(1))

with tab3:
    comp = pd.DataFrame({
        "Среднее по 6 регионам": wide.mean(axis=1),
        "РФ, озимая пшеница (Росстат)": rf,
        "РФ, вся пшеница (FAOSTAT)": fao.reindex(wide.index),
    })
    st.line_chart(comp, y_label="ц/га")
    st.caption(
        "FAOSTAT — вся пшеница на национальном уровне, поэтому его уровень ниже. "
        "Сравнивается динамика, а не абсолютные значения. Значения FAOSTAT взяты с копии на стороннем сайте."
    )
    st.dataframe(comp.round(1))

st.info("Для итоговой версии загрузите выгрузку ЕМИСС (показатель 31533) за 2000–2024 гг. и повторите очистку и EDA.")
