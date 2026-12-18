"""Страница «Аналитический модуль»: анализ будущих прогнозов модели (по лекции)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as A
from src import future
from src import measures as M
from src.app.ui import guide

ICON = {"ok": "✅", "warn": "⚠️", "stop": "⛔", "na": "➖"}
RISK_COLOR = {"высокий": "#e5484d", "повышенный": "#f5a623", "обычный": "#3fb950"}


@st.cache_data(show_spinner=False)
def _data(version: float):
    return future.load_or_build()


def _alert(level: str, text: str):
    {"danger": st.error, "warning": st.warning, "info": st.info}.get(level, st.info)(text)


def _bar_regions(rep: A.Report):
    t = rep.table.sort_values("base_yield")
    fig = go.Figure()
    fig.add_bar(y=t.region, x=t.p50, orientation="h", name="Прогноз (цвет полосы = уровень риска)",
                marker_color=[RISK_COLOR[x] for x in t.risk_level],
                error_x=dict(type="data", symmetric=False, array=t.high - t.p50, arrayminus=t.p50 - t.low, visible=True))
    fig.add_trace(go.Scatter(y=t.region, x=t.base_yield, mode="markers", name="Норма региона",
                             marker=dict(symbol="line-ns", size=18, color="#2b2750", line=dict(width=2, color="#2b2750"))))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Урожайность, ц/га",
                      title=f"Прогноз {rep.year} по регионам: красный — высокий риск, оранжевый — повышенный, зелёный — обычный", title_font_size=13)
    return fig


def _dynamics_chart(rep: A.Report):
    d = rep.dynamics
    fig = px.line(d, x="year", y="p50", color="region", markers=True, labels={"p50": "Прогноз, ц/га", "year": "Год", "region": "Регион"},
                  title="Как меняется прогноз по годам (обратите внимание на шкалу)")
    fig.update_xaxes(dtick=1)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def render():
    st.subheader("Аналитический модуль")
    guide("анализ прогнозов урожайности на будущие годы: по каждому региону показаны ожидаемая урожайность, вероятность засухи и других рисков и план действий.",
          "заранее понять, где ждать проблем, и успеть принять меры, пока их можно принять: сменить сорт, подготовить влагу, застраховать урожай, пересчитать бюджет.",
          "выберите год и регион. Сверху — главное (цифры, графики, оповещения), ниже четыре вкладки: что ожидается, почему, как меняется по годам и что делать. "
          "Внизу блок «Можно ли верить цифре» показывает, насколько надёжен прогноз.")
    with st.expander("Шесть шагов конвейера и где они в проекте"):
        st.table(pd.DataFrame([
            ("1. Источники", "NASA POWER, ERA5, Росстат", "data/raw/, src/data_loading/"),
            ("2. Подготовка", "очистка, покрытие, признаки и ГТК", "src/features/, src/build_master.py"),
            ("3. Хранилище", "таблицы, SQLite, файлы прогнозов", "data/processed/, db/, reports/future_*.csv"),
            ("4. Модели", "модель урожайности + сценарии погоды", "src/ml_pilot.py, src/future.py"),
            ("5. Выдача", "показатель, график, оповещение, рекомендация", "эта страница"),
            ("6. Человек", "агроаналитик решает; факт возвращается в журнал", "reports/forecast_log.csv"),
        ], columns=["Шаг", "Что делает", "Где в проекте"]))

    path = future.OUT_FORECASTS
    data = _data(path.stat().st_mtime if path.exists() else 0.0)
    summ = data[0]
    c1, c2 = st.columns(2)
    year = int(c1.selectbox("Год прогноза", sorted(summ.year.unique())))
    region = c2.selectbox("Регион", ["Все регионы"] + sorted(summ.region.unique()))
    sel = None if region == "Все регионы" else region
    rep = A.build_report(year, sel, data)

    status = A.overall_status(rep.checks)
    {"ok": st.success, "warn": st.warning, "stop": st.error}[status](
        {"ok": "Проверки пройдены: цифрам можно доверять в пределах пилота.",
         "warn": "Есть предупреждения: прочитайте блок «Можно ли верить цифре» ниже, прежде чем использовать прогноз.",
         "stop": "Есть блокирующая проблема: прогнозу доверять нельзя."}[status])

    # --- четыре формы выдачи
    st.markdown("### Что видит пользователь")
    t = rep.table if sel is None else rep.table[rep.table.region == sel]
    a, b, c, d = st.columns(4)
    a.metric("Ожидаемая урожайность, ц/га", f"{t.p50.mean():.1f}", help="Среднее двух моделей; для «Всех регионов» — среднее по шести регионам")
    b.metric("Обычная урожайность (норма), ц/га", f"{t.base_yield.mean():.1f}", f"{t.p50.mean() - t.base_yield.mean():+.1f} прогноз к норме", delta_color="off", help="Средняя урожайность региона в обучающие годы 2021–2024")
    c.metric("Вероятность засухи", f"{t.prob_drought.mean()*100:.0f} %", help="Доля из 24 сценариев погоды, где ГТК ниже 0,7")
    d.metric("Регионов с высоким риском", int((t.risk_level == "высокий").sum()), help="Высокий риск: засуха в половине сценариев и чаще или ожидаемый недобор 10 % и более")
    g1, g2 = st.columns(2)
    g1.plotly_chart(_bar_regions(rep), use_container_width=True)
    g2.plotly_chart(_dynamics_chart(rep), use_container_width=True)
    st.caption("Левый график: длина полосы — ожидаемая урожайность, тёмная черта — норма региона, усы — типичная ошибка модели. "
               "Правый график: изменение прогноза по годам (годы почти не отличаются, потому что климатический тренд слабый).")
    st.markdown("### Светофор регионов")
    z, text, regs, cols = A.traffic_light(rep.table)
    hm = go.Figure(go.Heatmap(z=z, x=cols, y=regs, text=text, texttemplate="%{text}", zmin=0, zmax=1, showscale=False,
                              colorscale=[[0, "#3fb950"], [0.3, "#3fb950"], [0.3, "#f5a623"], [0.5, "#f5a623"], [0.5, "#e5484d"], [1, "#e5484d"]]))
    hm.update_layout(height=60 + 48 * len(regs), margin=dict(l=10, r=10, t=10, b=10), yaxis_autorange="reversed", xaxis_side="top")
    st.plotly_chart(hm, use_container_width=True)
    st.caption(f"Что это: для каждого региона вероятность события в {rep.year} году по 24 сценариям погоды (засуха, жара, заморозки, переувлажнение) "
               "и ожидаемый недобор к норме. Цвет: зелёный — меньше 30 %, оранжевый — 30–50 %, красный — 50 % и больше; "
               "для недобора оранжевый от 5 %, красный от 10 %. Регионы отсортированы от самого рискованного.")
    st.markdown("**Оповещения**")
    if rep.alerts:
        for lvl, txt in rep.alerts:
            _alert(lvl, txt)
    else:
        st.success("Тревожных сигналов нет.")
    st.markdown("**Рекомендации** (для обсуждения со специалистом)")
    for r in rep.recs:
        st.markdown(f"- {r}")

    # --- четыре типа аналитики
    st.markdown("### Четыре вопроса к прогнозу")
    t1, t2, t3, t4 = st.tabs(["Что ожидается?", "Почему?", "Как меняется по годам?", "Что делать?"])
    with t1:
        show = rep.table[["region", "base_yield", "p50_era5", "p50_nasa", "p50", "low", "high", "prob_drought", "prob_below_norm", "risk_level"]].round(2)
        show.columns = ["Регион", "Норма", "Модель ERA5", "Модель NASA", "Медиана", "Диапазон от", "Диапазон до",
                        "P(засуха)", "P(ниже нормы)", "Риск"]
        st.markdown("**Таблица: ожидаемая урожайность по регионам**")
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.caption("«Диапазон» = медиана ± типичная ошибка модели (проверка loyo). P(ниже нормы) считается относительно среднего 2021–2024, "
                   "поэтому значения выше 50 % означают, что обучающие годы были благоприятнее среднего сезона.")
    with t2:
        if sel is None:
            st.info("Выберите конкретный регион сверху, чтобы увидеть, какие погодные показатели сильнее всего связаны с прогнозом.")
        else:
            drv = rep.drivers.drop(columns=[]).round(2) if not rep.drivers.empty else rep.drivers
            if not drv.empty:
                st.markdown("**Что сильнее всего влияет на прогноз региона**")
                st.caption("Число от −1 до +1: минус — чем больше показатель, тем ниже прогноз; плюс — выше; чем дальше от нуля, тем сильнее связь (по 24 сценариям погоды).")
                st.dataframe(drv, hide_index=True, use_container_width=True)
        tr = rep.trends[["признак", "slope_per_decade", "p_min", "значим"]].round(3)
        tr.columns = ["Признак", "Тренд за десятилетие", "p-значение (мин.)", "Значим"]
        st.markdown("**Как менялась погода за 2001–2024 (тренды учтены в сценариях)**")
        st.caption("«Тренд за десятилетие» — на сколько в среднем меняется показатель за 10 лет; «Значим» = да, если тренд статистически надёжен (p < 0,05).")
        st.dataframe(tr, hide_index=True, use_container_width=True)
        st.caption("Это связь, а не причина: корреляции получены на малой выборке и не доказывают, что именно признак определяет урожай.")
    with t3:
        piv = rep.dynamics.pivot(index="region", columns="year", values="p50").round(1)
        st.markdown("**Ожидаемая урожайность по годам, ц/га (медиана двух моделей)**")
        st.dataframe(piv, use_container_width=True)
        st.caption("Тренд погоды слабый, поэтому прогнозы разных лет различаются мало; не стоит видеть смысл в разнице в десятые доли ц/га.")
    with t4:
        st.caption("Меры сгруппированы по срокам: так видно, что делать осенью, зимой, весной, летом и в течение сезона. "
                   "Это общие меры для озимой пшеницы: сорта, нормы и сроки подбирает агроном для вашей зоны, условия страхования уточняют у страховщика.")
        subset = rep.table if sel is None else rep.table[rep.table.region == sel]
        order = {"высокий": 0, "повышенный": 1, "обычный": 2}
        for _, row in subset.sort_values("risk_level", key=lambda c: c.map(order)).iterrows():
            plan, risks = M.build_plan(row)
            icon = {"высокий": "🔴", "повышенный": "🟠", "обычный": "🟢"}[row.risk_level]
            with st.expander(f"{icon} {row.region}: риск «{row.risk_level}», ожидается {row.p50:.1f} ц/га (норма {row.base_yield:.1f})", expanded=(sel is not None or row.risk_level == "высокий")):
                if risks:
                    st.markdown("**Почему нужны эти меры:**")
                    for _, why in risks:
                        st.markdown(f"- {why}")
                else:
                    st.success("Рисков выше порога нет. Достаточно базовых мер ниже.")
                st.markdown(f"**Закладывать в планы:** диапазон {row.low:.0f}–{row.high:.0f} ц/га, а не одно число.")
                work = A.merge_checklist(plan, row.region, rep.year)
                done_n = int(work["Сделано"].sum())
                st.progress(done_n / max(len(work), 1), text=f"Выполнено мер: {done_n} из {len(work)}")
                edited = st.data_editor(work, hide_index=True, use_container_width=True, key=f"chk_{row.region}_{rep.year}",
                                        disabled=["Риск", "Когда", "Что сделать", "Зачем", "Кто", "Приоритет"],
                                        column_config={"Сделано": st.column_config.CheckboxColumn("Сделано", help="Отметьте, когда мера выполнена"),
                                                       "Срок": st.column_config.DateColumn("Срок", help="Необязательно: до какой даты сделать"),
                                                       "Что сделать": st.column_config.TextColumn(width="large"), "Зачем": st.column_config.TextColumn(width="medium")})
                if st.button("Сохранить отметки", key=f"save_{row.region}_{rep.year}"):
                    A.save_checklist(edited, row.region, rep.year)
                    st.success("Отметки сохранены (файл reports/checklist.csv).")
                st.download_button("Скачать план (CSV)", plan.to_csv(index=False).encode("utf-8-sig"), file_name=f"plan_{row.region}_{rep.year}.csv", mime="text/csv", key=f"dl_{row.region}")
        st.caption("Эффект мер измеряется после уборки: факт урожайности вносится в журнал ниже и сравнивается с прогнозом.")

    # --- калькулятор
    st.markdown("### Калькулятор: сколько это в деньгах")
    st.caption("Что это: переводит ц/га в рубли для вашей площади и цены. Зачем: решения принимают в деньгах. Как читать: введите свои площадь и цену "
               "(значения по умолчанию — условный пример, замените их своими); таблица покажет выручку при норме, прогнозе и границах диапазона.")
    k1, k2, k3 = st.columns(3)
    names = list(rep.table.region)
    ci = k1.selectbox("Регион для расчёта", names, index=names.index(sel) if sel in names else 0, key="calc_region")
    area = k2.number_input("Площадь посевов, га", 1.0, 1_000_000.0, 1000.0, 100.0, help="Условный пример: 1000 га. Введите площадь озимой пшеницы вашей компании.")
    price = k3.number_input("Цена зерна, ₽ за тонну", 1.0, 100_000.0, 15000.0, 500.0, help="Условный пример. Введите цену контракта или рыночную цену.")
    rv = A.revenue_scenarios(rep.table[rep.table.region == ci].iloc[0], area, price)
    show_rv = rv.copy()
    for c in ["Валовой сбор, т", "Выручка, ₽", "Разница к норме, ₽"]:
        show_rv[c] = show_rv[c].map(lambda v: f"{v:,.0f}".replace(",", " "))
    show_rv["Урожайность, ц/га"] = show_rv["Урожайность, ц/га"].map(lambda v: f"{v:.1f}")
    st.dataframe(show_rv, hide_index=True, use_container_width=True)
    low = rv.loc[rv.Сценарий == "Нижняя граница диапазона", "Разница к норме, ₽"].iloc[0]
    st.metric("Риск потери выручки при нижней границе диапазона", f"{low:,.0f} ₽".replace(",", " "), help="Разница выручки при нижней границе диапазона и при обычной урожайности региона")
    st.caption("Расчёт простой: площадь × урожайность × цена, без затрат и налогов. Диапазон — прогноз ± типичная ошибка модели, а не гарантия.")

    # --- можно ли верить
    st.markdown("### Можно ли верить цифре?")
    st.caption("Порядок проверки: сначала процесс, затем данные, затем модель, и только потом точность.")
    tbl = pd.DataFrame([{"": ICON[c.status], "Уровень": c.layer, "Проверка": c.name, "Значение": c.value,
                         "Порог тревоги": c.threshold, "Что делать при тревоге": c.action} for c in rep.checks])
    st.dataframe(tbl, hide_index=True, use_container_width=True)

    # --- обратная связь
    st.markdown("### Журнал прогнозов (обратная связь)")
    if sel is not None and st.button("Записать прогноз этого региона и года в журнал"):
        A.log_forecast(rep.table[rep.table.region == sel].iloc[0])
        st.success("Записано. После уборки внесите факт урожайности.")
    log = A.read_log()
    if not log.empty:
        st.dataframe(log, use_container_width=True)
        i = st.number_input("Номер строки журнала (с 0)", 0, len(log) - 1, 0)
        fact = st.number_input("Фактическая урожайность, ц/га", 0.0, 100.0, 0.0, 0.1)
        if st.button("Внести факт") and fact > 0:
            A.set_fact(int(i), fact)
            st.rerun()
        done = log.dropna(subset=["fact_yield"])
        if not done.empty:
            st.metric("Средняя абсолютная ошибка по журналу, ц/га", f"{(done.fact_yield - done.pred_mean).abs().mean():.1f}")
