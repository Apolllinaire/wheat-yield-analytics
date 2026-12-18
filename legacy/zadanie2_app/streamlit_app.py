"""Streamlit-приложение проекта. Запуск: streamlit run src/app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.app.views import weather_gtk, yield_page

st.set_page_config(
    page_title="Озимая пшеница: погода и ГТК",
    page_icon="🌾",
    layout="wide",
)

PAGES = {
    "Погода и ГТК": weather_gtk.render,
    "Урожайность": yield_page.render,
}

with st.sidebar:
    st.title("🌾 Озимая пшеница")
    st.caption("ЮФО и ЦФО, 2000–2024")
    page = st.radio("Раздел", list(PAGES), label_visibility="collapsed")

PAGES[page]()
