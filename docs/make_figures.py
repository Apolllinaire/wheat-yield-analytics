"""Рисует схемы для инструкции и графики для презентации из данных проекта.
Запуск из корня проекта:  python docs/make_figures.py   (результат: docs/img/*.png)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src import analytics as A
from src import forecast as F
from src import future
from src.config import PROCESSED, REPORTS

OUT = Path(__file__).resolve().parent / "img"
OUT.mkdir(exist_ok=True)
G, GL, B, BL, O, OL, R, GR = "#2e7d32", "#e8f5e9", "#1565c0", "#e3f2fd", "#ef6c00", "#fff3e0", "#c62828", "#eceff1"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, text, fc=GL, ec=G, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, color="#455a64", style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, lw=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl); ax.set_ylim(0, yl); ax.axis("off")
    return fig, ax


def d1():
    fig, ax = canvas(15, 4.2, 15, 3.6); ax.set_ylim(-0.5, 3.6)
    items = [("Источники", "Росстат\nNASA POWER\nERA5", BL, B), ("Подготовка", "признаки, ГТК,\nпроверка\nпокрытия", GL, G),
             ("Хранилище", "CSV и SQLite", GR, "#546e7a"), ("Модель", "обучена на\nгодах с данными", OL, O),
             ("Прогноз", "сценарии погоды\n2026–2030", OL, O), ("Аналитический\nмодуль", "риски, оповещения,\nрекомендации", GL, G),
             ("Человек", "агроаналитик\nпринимает решение", BL, B)]
    w, gap = 1.7, 0.35
    for i, (t, s, fc, ec) in enumerate(items):
        x = 0.25 + i * (w + gap)
        box(ax, x, 1.2, w, 1.7, "", fc, ec)
        ax.text(x + w / 2, 2.5, t, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, 1.8, s, ha="center", va="center", fontsize=8.5)
        ax.text(x + w / 2, 3.15, f"{i+1}", ha="center", fontsize=9, color=ec, fontweight="bold")
        if i < len(items) - 1:
            arrow(ax, (x + w, 2.05), (x + w + gap, 2.05))
    arrow(ax, (0.25 + 6 * (w + gap) + w / 2, 1.2), (0.25 + 2 * (w + gap) + w / 2, 1.2), color=R, rad=-0.3, ls="--")
    ax.text(7.6, -0.3, "обратная связь: факт урожайности после уборки возвращается в хранилище", ha="center", color=R, fontsize=9.5)
    ax.set_title("Конвейер системы: от данных к решению", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "01_pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def d2():
    steps = [("download_weather", "скачать погоду"), ("build_weather_features", "признаки и ГТК"), ("build_master", "склейка таблиц"),
             ("risks", "индикаторы риска"), ("ml_pilot", "обучение модели"), ("future", "прогноз 2026–2030"),
             ("build_database", "база SQLite"), ("streamlit run", "интерфейс")]
    fig, ax = canvas(13, 4.6, 13, 4.6)
    w, h = 2.8, 1.35
    for i, (cmd, desc) in enumerate(steps):
        r, c = divmod(i, 4)
        x, y = 0.3 + c * 3.2, 2.9 - r * 2.2
        fc, ec = (OL, O) if i in (4, 5) else (GL, G)
        box(ax, x, y, w, h, "", fc, ec)
        ax.text(x + 0.2, y + h - 0.3, f"{i+1}", fontsize=13, fontweight="bold", color=ec, va="center")
        ax.text(x + w / 2 + 0.15, y + h - 0.45, cmd, ha="center", fontsize=9.5, fontweight="bold", family="monospace")
        ax.text(x + w / 2, y + 0.38, desc, ha="center", fontsize=9.5)
        if c < 3:
            arrow(ax, (x + w, y + h / 2), (x + 3.2, y + h / 2))
    arrow(ax, (0.3 + 3 * 3.2 + w / 2, 2.9), (0.3 + w / 2, 2.9 - 2.2 + h), rad=0.12)
    ax.set_title("Порядок запуска (шаги 1–4 уже выполнены в поставке)", fontsize=12, fontweight="bold")
    fig.savefig(OUT / "02_run_order.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def d3():
    fig, ax = canvas(13, 6.2, 13, 6.2)
    box(ax, 0.2, 2.6, 2.2, 1.0, "wheat_yield_project", "#c8e6c9", G, 10, True)
    tree = [("src/", ["config.py", "ml_pilot.py", "future.py", "analytics.py", "app/ (Streamlit)"], G),
            ("data/", ["raw/", "interim/", "processed/"], B), ("models/", ["*.joblib"], O), ("reports/", ["future_*.csv", "ml_pilot_*", "figures/"], O),
            ("docs/", ["INSTRUCTION.md", "analytical_module.md"], "#6a1b9a"), ("tests/", ["test_*.py"], "#546e7a")]
    n = len(tree)
    for i, (name, kids, col) in enumerate(tree):
        y = 5.25 - i * 0.98
        box(ax, 3.4, y, 1.7, 0.7, name, "white", col, 10, True)
        arrow(ax, (2.4, 3.1), (3.4, y + 0.35), style="-", rad=0.0)
        for j, k in enumerate(kids[:5]):
            ax.text(5.4 + j * 1.55, y + 0.35, k, fontsize=8.3, va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec=col, lw=1))
    ax.set_title("Структура проекта", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "03_structure.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def d4():
    fig, ax = canvas(14, 3.4, 14, 3.4)
    items = [("Погода региона", "2001–2024\nпо двум источникам", BL, B), ("Тренд + остатки", "линейный тренд\nпризнаков по годам", GL, G),
             ("24 сценария", "на каждый будущий\nгод и регион", GL, G), ("Модель", "норма региона +\nпоправка на погоду", OL, O),
             ("Результат", "P10 / P50 / P90,\nвероятность засухи", BL, B)]
    w, gap = 2.3, 0.55
    for i, (t, s, fc, ec) in enumerate(items):
        x = 0.3 + i * (w + gap)
        box(ax, x, 0.9, w, 1.8, "", fc, ec)
        ax.text(x + w / 2, 2.2, t, ha="center", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, 1.5, s, ha="center", va="center", fontsize=9)
        if i < len(items) - 1:
            arrow(ax, (x + w, 1.8), (x + w + gap, 1.8))
    ax.text(7, 0.3, "диапазон для решения = P50 ± типичная ошибка модели (проверка leave-one-year-out)", ha="center", fontsize=10, color=R)
    ax.set_title("Как строится прогноз на будущий год", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "04_forecast.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def d5():
    fig, ax = canvas(14, 6.4, 14, 6.4)
    box(ax, 0.2, 2.5, 2.2, 1.6, "Прогнозы\nfuture_forecasts.csv\nfuture_scenarios.csv", OL, O, 9.5, True)
    types = ["Что ожидается?\n(описательная)", "Почему?\n(диагностическая)", "Как меняется по годам?\n(предиктивная)", "Что делать?\n(предписывающая)"]
    outs = ["Показатель", "График", "Оповещение", "Рекомендация"]
    for i, (t, o) in enumerate(zip(types, outs)):
        y = 4.85 - i * 1.15
        box(ax, 3.6, y, 3.6, 0.95, t, GL, G, 10)
        box(ax, 9.3, y, 2.3, 0.95, o, BL, B, 10.5, True)
        arrow(ax, (2.4, 3.3), (3.6, y + 0.47)); arrow(ax, (7.2, y + 0.47), (9.3, y + 0.47))
        arrow(ax, (11.6, y + 0.47), (12.35, 3.3), rad=0.0)
    box(ax, 12.35, 2.6, 1.5, 1.4, "Человек", "#c8e6c9", G, 11, True)
    box(ax, 3.6, 0.35, 8.0, 0.85, "Проверка доверия:  процесс → данные → модель  (порог тревоги + действие)", "#ffebee", R, 10.5, True)
    arrow(ax, (7.6, 1.2), (7.6, 0.2 + 1.05), style="-", color=R)
    ax.set_title("Аналитический модуль: четыре типа аналитики и четыре формы выдачи", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "05_analytics.png", dpi=150, bbox_inches="tight"); plt.close(fig)


# -------- графики из данных проекта (для презентации) --------
def figs():
    m = pd.read_csv(PROCESSED / "master_dataset.csv")
    y = m[m.yield_c_ha.notna()].drop_duplicates(["region", "year"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for r, g in y.groupby("region"):
        ax.plot(g.sort_values("year").year, g.sort_values("year").yield_c_ha, marker="o", label=r.replace(" область", "").replace(" край", ""))
    ax.set_ylabel("Урожайность, ц/га"); ax.set_title("Урожайность озимой пшеницы, 2021–2025 (Росстат)"); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=2)
    ax.set_xticks(sorted(y.year.unique()))
    fig.tight_layout(); fig.savefig(OUT / "fig1_yield.png", dpi=150); plt.close(fig)

    f = pd.read_csv(PROCESSED / "season_features.csv"); f = f[f.weather_quality == "ok"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for src, col in [("ERA5 (Open-Meteo)", "#1565c0"), ("NASA POWER", "#ef6c00")]:
        g = f[f.weather_source == src].groupby("year").gtk.mean()
        ax.plot(g.index, g.values, marker="o", ms=3.5, color=col, label=src)
    ax.axhline(0.7, color="red", ls="--", lw=1); ax.text(2001, 0.72, "засуха (ГТК < 0,7)", color="red", fontsize=8)
    ax.set_ylabel("ГТК май–июнь (среднее по 6 регионам)"); ax.set_title("ГТК Селянинова, 2001–2024"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig2_gtk.png", dpi=150); plt.close(fig)

    rows = []
    for src, tag in F.SOURCES.items():
        mt = pd.read_csv(REPORTS / f"ml_pilot_metrics_{tag}.csv"); mt = mt[mt.scheme == "loyo"].set_index("model").MAE
        best = F.load_bundle(src)["name"]
        rows += [(src.split(" (")[0], "Средняя по всем регионам", mt["baseline_global_mean"]),
                 (src.split(" (")[0], "Средняя по региону (наивный)", mt["baseline_region_mean"]), (src.split(" (")[0], "Лучшая модель\nисточника", mt[best])]
    d = pd.DataFrame(rows, columns=["src", "model", "MAE"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = d.model.unique(); x = np.arange(len(labs)); w = .38
    for i, (s, col) in enumerate([("ERA5", "#1565c0"), ("NASA POWER", "#ef6c00")]):
        v = [d[(d.src == s) & (d.model == l)].MAE.iloc[0] for l in labs]
        bars = ax.bar(x + (i - .5) * w, v, w, color=col, label=s)
        for b_, vv in zip(bars, v): ax.text(b_.get_x() + b_.get_width() / 2, vv + .15, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(" (", "\n(") for l in labs], fontsize=8)
    ax.set_ylabel("Ошибка MAE, ц/га (меньше — лучше)"); ax.set_title("Проверка «скрываем один год»: модель против наивных прогнозов"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig3_mae.png", dpi=150); plt.close(fig)

    d = pd.read_csv(REPORTS / "predictions" / "ml_pilot_predictions_era5.csv"); b = F.load_bundle("ERA5 (Open-Meteo)")["name"]
    d = d[(d.scheme == "loyo") & (d.model == b)]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for r, g in d.groupby("region"): ax.scatter(g.y_true, g.y_pred, s=45, label=r.replace(" область", "").replace(" край", ""))
    lo, hi = d[["y_true", "y_pred"]].min().min() - 3, d[["y_true", "y_pred"]].max().max() + 3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1); ax.set_xlabel("Факт, ц/га"); ax.set_ylabel("Прогноз, ц/га")
    ax.set_title(f"Факт и прогноз (ERA5, {b}, loyo)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig4_fact_pred.png", dpi=150); plt.close(fig)

    summ, scen, tr = future.load_or_build()
    reg = "Волгоградская область"
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for src, col in [("ERA5 (Open-Meteo)", "#1565c0"), ("NASA POWER", "#ef6c00")]:
        s = summ[(summ.region == reg) & (summ.source == src)].sort_values("year")
        ax.fill_between(s.year, s.p10, s.p90, color=col, alpha=.15); ax.plot(s.year, s.p50, marker="o", color=col, label=src.split(" (")[0])
    ax.axhline(summ[summ.region == reg].base_yield.iloc[0], color="k", ls="--", lw=1); ax.text(2026, summ[summ.region == reg].base_yield.iloc[0] + .3, "норма региона", fontsize=8)
    ax.set_xticks(sorted(summ.year.unique())); ax.set_ylabel("Урожайность, ц/га"); ax.set_title(f"{reg}: прогноз 2026–2030 (медиана и разброс P10–P90)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig5_forecast.png", dpi=150); plt.close(fig)

    rep = A.build_report(2027, None, (summ, scen, tr)); t = rep.table.sort_values("base_yield")
    col = {"высокий": "#e5484d", "повышенный": "#f5a623", "обычный": "#3fb950"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(t.region.str.replace(" область", "").str.replace(" край", ""), t.p50, color=[col[x] for x in t.risk_level],
            xerr=[t.p50 - t.low, t.high - t.p50], error_kw=dict(lw=1, capsize=3))
    ax.scatter(t.base_yield, range(len(t)), marker="|", s=300, color="k", zorder=3, label="норма региона")
    ax.set_xlabel("ц/га"); ax.set_title("Прогноз 2027: цвет — уровень риска, усы — прогноз ± типичная ошибка"); ax.legend(loc="lower right"); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig6_regions_risk.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for f in (d1, d2, d3, d4, d5, figs):
        f()
    print(sorted(p.name for p in OUT.glob("*.png")))
