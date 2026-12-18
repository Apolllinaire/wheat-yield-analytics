"""Аналитический модуль системы (v9): анализирует БУДУЩИЕ прогнозы и собирает с них информацию.

Вход : reports/future_forecasts.csv (+ future_scenarios.csv, future_trends.csv), их строит src/future.py.
Выход: показатели, графики, оповещения и рекомендации для человека + проверка «можно ли верить цифре».

Структура повторяет лекцию «Аналитический модуль информационной системы»:
  шаги конвейера : источники → подготовка → хранилище → модели → выдача → человек (+ обратная связь)
  типы аналитики : описательная (что ожидается) · диагностическая (почему) · предиктивная (как меняется по годам)
                   · предписывающая (что делать)
  формы выдачи   : показатель · график · оповещение · рекомендация
  проверка доверия: процесс → данные → модель; у каждой проверки порог тревоги и действие

Пользователь: агроаналитик региона. Решение: какой сценарий урожая закладывать в планы на будущий год
и в каких регионах заранее готовиться к риску. Рекомендации — подсказки для обсуждения с агрономом.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src import forecast as F
from src import future
from src import measures
from src.config import REGIONS, REPORTS

LOG_PATH = REPORTS / "forecast_log.csv"
ERA5, NASA = "ERA5 (Open-Meteo)", "NASA POWER"

# Пороги тревоги (объяснимы одной фразой, см. docs/analytical_module.md)
TH = {
    "gtk_drought": 0.7,          # ГТК < 0,7 — засуха (Селянинов)
    "p_drought_high": 0.5,       # засуха в половине сценариев и больше — высокий риск
    "p_drought_mid": 0.3,        # в трети сценариев — повышенный
    "shortfall_high": 0.10,      # ожидаемая урожайность ниже нормы региона на 10 % и более
    "shortfall_mid": 0.05,
    "models_gap": 3.0,           # ц/га: расхождение прогнозов двух моделей
    "source_gap_drought": 0.30,  # расхождение вероятности засухи между ERA5 и NASA
    "min_history": 20,           # лет погодной истории для сценариев
    "max_horizon": 3,            # лет вперёд от последнего года истории, дальше — тренд ненадёжен
    "beat_naive": 0.90,          # MAE модели ≤ 90 % MAE наивного прогноза «средняя региона»
    "min_train": 100,            # наблюдений для непилотной модели
    "weak_response": 0.5,        # (P90−P10)/MAE меньше 0,5 — модель почти не реагирует на погоду
    "log_min_facts": 3,
    "log_error_factor": 1.5,
    "trend_p": 0.05,
}
LAST_HISTORY_YEAR = 2024


@dataclass
class Check:
    layer: str
    name: str
    status: str   # ok | warn | stop | na
    value: str
    threshold: str
    action: str


@dataclass
class Report:
    year: int
    region: str | None
    table: pd.DataFrame        # все регионы на выбранный год (оба источника объединены)
    dynamics: pd.DataFrame     # регион(ы) × годы
    drivers: pd.DataFrame      # что сильнее всего связано с прогнозом в сценариях
    trends: pd.DataFrame
    alerts: list
    recs: list
    checks: list


# ---------- 1. сбор информации с прогнозов ----------

def combine(summ: pd.DataFrame) -> pd.DataFrame:
    """Объединяет прогнозы двух моделей в одну строку на «регион–год»."""
    e = summ[summ.source == ERA5].set_index(["region", "year"])
    n = summ[summ.source == NASA].set_index(["region", "year"])
    j = e.join(n, lsuffix="_era5", rsuffix="_nasa", how="inner")
    out = pd.DataFrame(index=j.index)
    out["base_yield"] = j.base_yield_era5
    out["p50_era5"], out["p50_nasa"] = j.p50_era5, j.p50_nasa
    out["p50"] = (j.p50_era5 + j.p50_nasa) / 2
    out["p10"] = np.minimum(j.p10_era5, j.p10_nasa)
    out["p90"] = np.maximum(j.p90_era5, j.p90_nasa)
    out["low"] = (j.low_era5 + j.low_nasa) / 2
    out["high"] = (j.high_era5 + j.high_nasa) / 2
    out["gap_models"] = (j.p50_era5 - j.p50_nasa).abs()
    out["shortfall"] = (out.base_yield - out.p50) / out.base_yield
    out["prob_drought"] = (j.prob_drought_era5 + j.prob_drought_nasa) / 2
    out["gap_drought_sources"] = (j.prob_drought_era5 - j.prob_drought_nasa).abs()
    out["prob_frost"] = (j.prob_frost_era5 + j.prob_frost_nasa) / 2
    out["prob_heat"] = (j.prob_heat_era5 + j.prob_heat_nasa) / 2
    out["prob_wet"] = (j.prob_wet_era5 + j.prob_wet_nasa) / 2
    out["prob_below_norm"] = (j.prob_below_norm_era5 + j.prob_below_norm_nasa) / 2
    out["response_ratio"] = np.minimum((j.p90_era5 - j.p10_era5) / j.mae_loyo_era5, (j.p90_nasa - j.p10_nasa) / j.mae_loyo_nasa)
    out = out.reset_index()
    out["risk_level"] = out.apply(_risk_level, axis=1)
    return out


def _risk_level(r) -> str:
    if r.prob_drought >= TH["p_drought_high"] or r.shortfall >= TH["shortfall_high"]:
        return "высокий"
    if r.prob_drought >= TH["p_drought_mid"] or r.shortfall >= TH["shortfall_mid"]:
        return "повышенный"
    return "обычный"


def drivers(scen: pd.DataFrame, region: str, year: int) -> pd.DataFrame:
    """Какие погодные признаки сильнее связаны с прогнозом в сценариях (корреляция Спирмена, по источникам)."""
    rows = []
    for src in (ERA5, NASA):
        d = scen[(scen.region == region) & (scen.year == year) & (scen.source == src)]
        for k in F.FEATURES:
            if d[k].nunique() > 1 and d.anomaly.nunique() > 1:
                rows.append({"source": src, "feature": F.FEATURE_LABELS[k], "spearman": stats.spearmanr(d[k], d.anomaly)[0]})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.pivot(index="feature", columns="source", values="spearman")
    t["сила связи"] = t.abs().mean(axis=1)
    return t.sort_values("сила связи", ascending=False).reset_index()


def trends_for(trends: pd.DataFrame, region: str | None) -> pd.DataFrame:
    t = trends if region is None else trends[trends.region == region]
    g = t.groupby("feature").agg(slope_per_decade=("slope_per_decade", "mean"), p_min=("p_value", "min")).reset_index()
    g["признак"] = g.feature.map(F.FEATURE_LABELS)
    g["значим"] = g.p_min < TH["trend_p"]
    return g


# ---------- 2. оповещения и рекомендации ----------

def build_alerts(tab: pd.DataFrame, trends: pd.DataFrame, year: int) -> list:
    out = []
    for _, r in tab.sort_values("shortfall", ascending=False).iterrows():
        if r.risk_level == "высокий":
            out.append(("danger", f"{r.region}: ожидаемая урожайность {r.p50:.1f} ц/га при норме {r.base_yield:.1f} "
                                  f"({-r.shortfall*100:+.0f} %), засуха в {r.prob_drought*100:.0f} % сценариев {year} года."))
        elif r.risk_level == "повышенный":
            out.append(("warning", f"{r.region}: повышенный риск, засуха в {r.prob_drought*100:.0f} % сценариев, "
                                   f"прогноз {r.p50:.1f} ц/га при норме {r.base_yield:.1f}."))
    for _, r in tab[tab.gap_models > TH["models_gap"]].iterrows():
        out.append(("info", f"{r.region}: две модели расходятся на {r.gap_models:.1f} ц/га, используйте диапазон, а не одно число."))
    tt = trends[(trends.feature == "tmean_season") & (trends.p_value < TH["trend_p"])]
    if len(tt):
        out.append(("info", f"Значимый рост средней температуры сезона: в среднем {tt.slope_per_decade.mean():+.2f} °C за десятилетие."))
    return out


def build_recommendations(tab: pd.DataFrame, region: str | None) -> list:
    t = tab if region is None else tab[tab.region == region]
    recs = []
    hi = t[t.risk_level == "высокий"].region.tolist()
    mid = t[t.risk_level == "повышенный"].region.tolist()
    if hi:
        recs.append("Приоритет наблюдения: " + ", ".join(hi) + ". Заранее заложить в планы пониженный сценарий урожая и запросить у хозяйств данные о влаге в почве.")
    if mid:
        recs.append("Следить за погодой сезона: " + ", ".join(mid) + ". Пересчитать прогноз, когда будут данные за апрель–май.")
    if (t.prob_frost > 0.5).any():
        recs.append("Весенние заморозки возможны в половине сценариев и более: запланировать осмотр озимых после заморозков.")
    if (t.prob_heat > 0.5).any():
        recs.append("Жаркие дни весной вероятны: проверить планы по срокам уборки и сушки.")
    for _, r in t.iterrows():
        recs.append(f"{r.region}: в планах заложить диапазон {r.low:.0f}–{r.high:.0f} ц/га (прогноз ± типичная ошибка), а не одно число.")
    if not hi and not mid:
        recs.insert(0, "Выраженных рисков по сценариям нет: продолжать наблюдение, обновлять прогноз при новых данных.")
    recs.append("Подробный план мер по срокам — на вкладке «Что делать».")
    recs.append("Все подсказки — для обсуждения со специалистом: модель обучена на 24 наблюдениях и находит связи, а не причины.")
    return recs


# ---------- 3. проверка доверия ----------

def run_checks(summ: pd.DataFrame, tab: pd.DataFrame, trends: pd.DataFrame, year: int, region: str | None) -> list:
    t = tab if region is None else tab[tab.region == region]
    s = summ[summ.year == year] if region is None else summ[(summ.year == year) & (summ.region == region)]
    C = []
    C.append(Check("Процесс", "Решение пользователя определено", "ok", "какой сценарий урожая закладывать и где готовиться к риску",
                   "решение записано до модели", "Если решение не сформулировано, красивый график не приведёт к действию."))
    C.append(Check("Процесс", "Прогноз сценарный, а не метеопрогноз", "warn", "погода будущего года неизвестна, берутся сценарии из 2001–2024",
                   "прогноз на год, для которого нет фактической погоды",
                   "Когда появится погода сезона, пересчитать прогноз по фактическим данным (раздел «Модель и прогноз»)."))
    horizon = year - LAST_HISTORY_YEAR
    C.append(Check("Данные", "Горизонт прогноза", "ok" if horizon <= TH["max_horizon"] else "warn",
                   f"{horizon} лет от последнего года погоды ({LAST_HISTORY_YEAR})", f"≤ {TH['max_horizon']} лет",
                   "Дальние годы считать ориентиром: тренд погоды статистически слабый."))
    n_hist = int(trends.n.min()) if len(trends) else 0
    C.append(Check("Данные", "Длина погодной истории для сценариев", "ok" if n_hist >= TH["min_history"] else "warn",
                   f"{n_hist} сезонов", f"≥ {TH['min_history']}", "Загрузить более длинный ряд погоды."))
    sig = trends.assign(sig=trends.p_value < TH["trend_p"]).groupby("feature").sig.mean()
    n_sig = int((sig > 0.5).sum())
    C.append(Check("Данные", "Значимость климатического тренда", "ok" if n_sig >= 3 else "warn",
                   f"значим у {n_sig} из {len(sig)} признаков (в большинстве регионов)", f"p < {TH['trend_p']} минимум у 3 признаков",
                   "Тренд слабый: прогнозы разных лет почти не отличаются, не искать в различиях между годами смысл."))
    gap = float(t.gap_drought_sources.max()) if len(t) else 0.0
    C.append(Check("Данные", "Согласие ERA5 и NASA по вероятности засухи", "warn" if gap > TH["source_gap_drought"] else "ok",
                   f"максимальное расхождение {gap*100:.0f} п.п.", f"≤ {TH['source_gap_drought']*100:.0f} п.п.",
                   "Источники расходятся: сверить с метеостанцией региона, не опираться на один источник."))
    n_reg = summ.region.nunique()
    C.append(Check("Данные", "Скрытый показатель: охват регионов", "warn", f"прогноз есть для {n_reg} из {len(REGIONS)} регионов",
                   "все регионы ЦФО и ЮФО", "Дозагрузить погоду и урожайность остальных регионов (download_weather)."))
    for src in (ERA5, NASA):
        r = s[s.source == src]
        if r.empty:
            continue
        mae, naive = float(r.mae_loyo.iloc[0]), float(r.naive_mae_loyo.iloc[0])
        ok = mae <= TH["beat_naive"] * naive
        C.append(Check("Модель", f"Бьёт ли наивный прогноз ({src})", "ok" if ok else "warn", f"MAE {mae:.1f} против {naive:.1f} ц/га (loyo)",
                       f"MAE модели ≤ {TH['beat_naive']*100:.0f} % от MAE «средняя региона»",
                       "Если не бьёт, опираться на норму региона, а погодную поправку считать неподтверждённой."))
    g = float(t.gap_models.max()) if len(t) else 0.0
    C.append(Check("Модель", "Согласие двух моделей", "warn" if g > TH["models_gap"] else "ok", f"максимум {g:.1f} ц/га",
                   f"≤ {TH['models_gap']} ц/га", "При расхождении показывать диапазон, не решать по одному числу."))
    resp = float(t.response_ratio.min()) if len(t) else np.nan
    C.append(Check("Модель", "Реагирует ли прогноз на погоду", "warn" if resp < TH["weak_response"] else "ok",
                   f"разброс сценариев (P90−P10) = {resp:.2f} от типичной ошибки", f"≥ {TH['weak_response']}",
                   "Прогноз почти равен норме региона: погодная поправка меньше шума, не обещать точность."))
    C.append(Check("Модель", "Размер обучающей выборки", "warn", "24 наблюдения", f"≥ {TH['min_train']}",
                   "Пилот: итоговое качество оценить после добавления урожайности 2000–2018."))
    log = read_log()
    facts = log.dropna(subset=["fact_yield"]) if not log.empty else log
    if len(facts) >= TH["log_min_facts"] and len(s):
        err = float((facts.fact_yield - facts.pred_mean).abs().mean())
        lim = TH["log_error_factor"] * float(s.mae_loyo.mean())
        C.append(Check("Модель", "Реальная ошибка по журналу прогнозов", "warn" if err > lim else "ok",
                       f"{err:.1f} ц/га по {len(facts)} фактам", f"≤ {lim:.1f} ц/га", "Переобучить модель: на новых годах она хуже, чем в проверке."))
    else:
        C.append(Check("Модель", "Реальная ошибка по журналу прогнозов", "na", f"фактов в журнале: {len(facts)}",
                       f"нужно ≥ {TH['log_min_facts']}", "После уборки вносить факт урожайности (обратная связь)."))
    return C


def overall_status(checks: list) -> str:
    st = {c.status for c in checks}
    return "stop" if "stop" in st else "warn" if "warn" in st else "ok"


# ---------- журнал прогнозов (обратная связь) ----------

LOG_COLS = ["ts", "region", "year", "pred_mean", "pred_era5", "pred_nasa", "base_yield", "fact_yield"]


def read_log() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=LOG_COLS)
    try:
        return pd.read_csv(LOG_PATH)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=LOG_COLS)


def log_forecast(row: pd.Series, path=None) -> None:
    """row — строка из combine(): регион, год, прогнозы двух моделей."""
    p = path or LOG_PATH
    rec = {"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "region": row.region, "year": int(row.year),
           "pred_mean": float(row.p50), "pred_era5": float(row.p50_era5), "pred_nasa": float(row.p50_nasa),
           "base_yield": float(row.base_yield), "fact_yield": np.nan}
    p.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=LOG_COLS)
    pd.concat([old, pd.DataFrame([rec])], ignore_index=True).to_csv(p, index=False, encoding="utf-8-sig")


def set_fact(idx: int, fact: float, path=None) -> None:
    p = path or LOG_PATH
    d = pd.read_csv(p)
    d.loc[idx, "fact_yield"] = float(fact)
    d.to_csv(p, index=False, encoding="utf-8-sig")


# ---------- общий конвейер ----------

def build_report(year: int, region: str | None = None, data=None) -> Report:
    summ, scen, trends = data if data is not None else future.load_or_build()
    comb = combine(summ)
    tab = comb[comb.year == year].reset_index(drop=True)
    dyn = comb if region is None else comb[comb.region == region]
    drv = drivers(scen, region, year) if region else pd.DataFrame()
    tr = trends_for(trends, region)
    alerts = build_alerts(tab if region is None else tab[tab.region == region], trends, year)
    recs = build_recommendations(tab, region)
    checks = run_checks(summ, tab, trends, year, region)
    return Report(year, region, tab, dyn, drv, tr, alerts, recs, checks)


# ---------- светофор регионов, калькулятор, чек-лист (v9.2) ----------

CHECK_PATH = REPORTS / "checklist.csv"
CHECK_COLS = ["region", "year", "action", "done", "due"]
TRAFFIC_COLS = [("Засуха", "prob_drought"), ("Жара", "prob_heat"), ("Заморозки", "prob_frost"),
                ("Переувлажнение", "prob_wet"), ("Недобор к норме", "shortfall")]


def _shortfall_z(s: float) -> float:
    """Цветовая шкала недобора: <5 % зелёный, 5–10 % оранжевый, от 10 % красный (как в уровнях риска)."""
    s = max(float(s), 0.0)
    if s < 0.05:
        return s / 0.05 * 0.29
    if s < 0.10:
        return 0.30 + (s - 0.05) / 0.05 * 0.19
    return min(1.0, 0.50 + (s - 0.10) * 5)


def traffic_light(tab: pd.DataFrame):
    """Таблица «светофор»: регионы × риски. Возвращает (z для цвета, подписи, строки регионов)."""
    t = tab.assign(_o=tab.risk_level.map({"высокий": 0, "повышенный": 1, "обычный": 2})).sort_values(["_o", "prob_drought"], ascending=[True, False])
    z, text = [], []
    for _, r in t.iterrows():
        zr, tr = [], []
        for _, col in TRAFFIC_COLS:
            v = float(r[col])
            zr.append(_shortfall_z(v) if col == "shortfall" else min(v, 1.0))
            tr.append(f"{max(v, 0)*100:.0f} %")
        zr.append({"обычный": 0.1, "повышенный": 0.4, "высокий": 0.8}[r.risk_level]); tr.append(r.risk_level)
        z.append(zr); text.append(tr)
    return z, text, t.region.tolist(), [n for n, _ in TRAFFIC_COLS] + ["Уровень риска"]


def revenue_scenarios(row, area_ha: float, price_rub_t: float) -> pd.DataFrame:
    """Валовой сбор и выручка при норме, прогнозе и границах диапазона (1 ц = 0,1 т)."""
    if area_ha <= 0 or price_rub_t <= 0:
        raise ValueError("Площадь и цена должны быть больше нуля.")
    rows = [("Обычная урожайность (норма)", row.base_yield), ("Нижняя граница диапазона", row.low),
            ("Прогноз (медиана)", row.p50), ("Верхняя граница диапазона", row.high)]
    out = pd.DataFrame(rows, columns=["Сценарий", "Урожайность, ц/га"])
    out["Валовой сбор, т"] = out["Урожайность, ц/га"] * area_ha / 10
    out["Выручка, ₽"] = out["Валовой сбор, т"] * price_rub_t
    out["Разница к норме, ₽"] = out["Выручка, ₽"] - out["Выручка, ₽"].iloc[0]
    return out


def read_checklist(path=None) -> pd.DataFrame:
    p = path or CHECK_PATH
    if not p.exists():
        return pd.DataFrame(columns=CHECK_COLS)
    try:
        d = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=CHECK_COLS)
    d["done"] = d["done"].astype(bool)
    return d


def merge_checklist(plan: pd.DataFrame, region: str, year: int, path=None) -> pd.DataFrame:
    """Добавляет к плану мер колонки «Сделано» и «Срок» из сохранённого чек-листа."""
    saved = read_checklist(path)
    saved = saved[(saved.region == region) & (saved.year == year)].set_index("action")
    p = plan.copy()
    p.insert(0, "Сделано", p["Что сделать"].map(saved["done"]).fillna(False).astype(bool) if len(saved) else False)
    due = p["Что сделать"].map(saved["due"]) if len(saved) else pd.Series([None] * len(p), index=p.index)
    d = pd.to_datetime(due, errors="coerce")
    p.insert(1, "Срок", pd.Series([x.date() if pd.notna(x) else None for x in d], index=p.index, dtype=object))
    return p


def save_checklist(edited: pd.DataFrame, region: str, year: int, path=None) -> None:
    """Сохраняет отметки по региону и году, остальные регионы и годы не трогает."""
    p = path or CHECK_PATH
    old = read_checklist(p)
    old = old[~((old.region == region) & (old.year == year))]
    new = pd.DataFrame({"region": region, "year": year, "action": edited["Что сделать"].to_numpy(), "done": edited["Сделано"].astype(bool).to_numpy(),
                        "due": pd.to_datetime(edited["Срок"], errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()})
    new = new[new.done | new.due.notna()]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, new], ignore_index=True).to_csv(p, index=False, encoding="utf-8-sig")
