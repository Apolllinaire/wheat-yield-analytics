"""Оформление интерфейса: светлая лавандовая тема (белые карточки на фиолетовом градиенте) и палитра графиков."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PURPLE, PURPLE_DARK, INK = "#6d4fe0", "#4a32b0", "#1f1b3a"
PALETTE = [PURPLE, "#2bb8a6", "#f08c3c", "#d6498b", "#4c8dff", "#8a8fa3", "#3fb950", "#e5484d"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Manrope', 'Inter', 'Segoe UI', sans-serif; color: #1f1b3a; }
[data-testid="stAppViewContainer"] { background: linear-gradient(180deg, #e6dfff 0%, #cbbcfa 55%, #b39df0 100%); background-attachment: fixed; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(255,255,255,.55); backdrop-filter: blur(6px); border-right: 1px solid rgba(109,79,224,.15); }
.block-container { background: #fff; border-radius: 28px; box-shadow: 0 12px 40px rgba(94,64,190,.18); padding: 2.2rem 2.8rem 3rem !important; margin: 1.2rem auto 2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -.02em; color: #1f1b3a; font-weight: 700; }
h3 { font-size: 1.35rem; }
.hero { padding: 0 0 .6rem; }
.hero h1 { font-size: 2.5rem; line-height: 1.12; margin: .6rem 0 .5rem; font-weight: 800; }
.hero p { color: #5b5778; font-size: 1.05rem; max-width: 760px; margin: 0; }
.chip { display: inline-block; background: #f1ecff; color: #4a32b0; border: 1px solid #ddd3ff; padding: 4px 14px; border-radius: 999px; font-size: .82rem; font-weight: 600; margin-right: 8px; }
.guide { background: #f4f0ff; border: 1px solid #e3daff; border-left: 5px solid #6d4fe0; border-radius: 14px; padding: 14px 18px; margin: .4rem 0 1.1rem; color: #2b2750; line-height: 1.5; }
.guide b { color: #4a32b0; }
.feat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: .6rem 0 1.4rem; }
.feat { background: #fff; border: 1px solid #ece8fb; border-radius: 16px; padding: 18px; box-shadow: 0 4px 18px rgba(94,64,190,.07); }
.feat .ic { width: 34px; height: 34px; border-radius: 50%; background: #f1ecff; color: #6d4fe0; display: flex; align-items: center; justify-content: center; font-weight: 800; margin-bottom: 10px; }
.feat b { display: block; margin-bottom: 4px; }
.feat span { color: #5b5778; font-size: .92rem; }
[data-testid="stMetric"] { background: #fff !important; border: 1px solid #ece8fb !important; border-radius: 16px; padding: 16px 18px; box-shadow: 0 4px 18px rgba(94,64,190,.08); }
[data-testid="stMetric"] [data-testid="stMetricLabel"], [data-testid="stMetric"] [data-testid="stMetricLabel"] * { color: #5b5778 !important; opacity: 1 !important; font-weight: 600; }
[data-testid="stMetric"] [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] * { color: #6d4fe0 !important; opacity: 1 !important; font-weight: 800; }
[data-testid="stMetric"] [data-testid="stMetricDelta"], [data-testid="stMetric"] [data-testid="stMetricDelta"] * { color: #8a5a00 !important; }
.stButton button, [data-testid="stDownloadButton"] button { background: #6d4fe0; color: #fff; border: none; border-radius: 10px; padding: .45rem 1.2rem; font-weight: 600; }
.stButton button:hover, [data-testid="stDownloadButton"] button:hover { background: #4a32b0; color: #fff; }
[data-testid="stExpander"] { border: 1px solid #ece8fb; border-radius: 16px; background: #fff; box-shadow: 0 3px 14px rgba(94,64,190,.06); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #ece8fb; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #6d4fe0; }
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
@media (max-width: 900px) { .feat-grid { grid-template-columns: 1fr 1fr; } .block-container { padding: 1.2rem !important; } }
</style>
"""


def apply():
    """Подключает CSS и шаблон графиков."""
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(layout=go.Layout(
        colorway=PALETTE, font=dict(family="Manrope, Inter, Segoe UI, sans-serif", color="#2b2750"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#ece8fb", zerolinecolor="#ddd3ff", linecolor="#ddd3ff"),
        yaxis=dict(gridcolor="#ece8fb", zerolinecolor="#ddd3ff", linecolor="#ddd3ff"),
        legend=dict(bgcolor="rgba(0,0,0,0)"), title=dict(font=dict(size=15))))
    pio.templates["wheat"] = tpl
    pio.templates.default = "plotly_white+wheat"
