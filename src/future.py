"""Прогноз урожайности на БУДУЩИЕ годы (v9).

Проблема: погоды будущего года мы не знаем. Поэтому прогноз строится по СЦЕНАРИЯМ погоды:
  1. берём погодные сезоны региона за 2001–2024 (по каждому источнику отдельно);
  2. (по умолчанию) учитываем климатический тренд: для каждого признака линейный тренд по годам
     + остатки каждого прошлого сезона = один сценарий будущего года;
  3. каждый сценарий подаём в обученную модель (она обучена на годах, где есть урожайность и погода);
  4. по 24 сценариям получаем разброс прогноза (P10 / P50 / P90) и вероятности событий
     (засуха, сильные заморозки, жара, урожайность ниже нормы региона).

Это НЕ метеорологический прогноз и не обещание урожая: это «что ожидать при погоде, похожей на прошлые годы».
Реальная ошибка модели (по проверке leave-one-year-out) добавляется отдельно как ориентир диапазона.

Запуск:  python -m src.future      (сохранит reports/future_forecasts.csv, future_scenarios.csv, future_trends.csv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import forecast as F
from src.config import PROCESSED, REPORTS
from src.risks import classify

FUTURE_YEARS = list(range(2026, 2031))
OUT_FORECASTS = REPORTS / "future_forecasts.csv"
OUT_SCENARIOS = REPORTS / "future_scenarios.csv"
OUT_TRENDS = REPORTS / "future_trends.csv"
INT_FEATURES = ["hot_days", "frost_days", "intense_frost_days"]


def load_history() -> pd.DataFrame:
    """Погодные сезоны с полным покрытием (из season_features.csv)."""
    f = pd.read_csv(PROCESSED / "season_features.csv")
    return f[f.weather_quality == "ok"].dropna(subset=F.FEATURES).copy()


def _fix(x: pd.DataFrame) -> pd.DataFrame:
    """Приводит сценарные признаки к физически возможным значениям."""
    x = x.copy()
    for k, (lo, hi) in F.HARD_LIMITS.items():
        x[k] = x[k].clip(lo, hi)
    x["gtk"] = x["gtk"].clip(lower=0.05)
    x["precip_may_jun"] = np.minimum(x.precip_may_jun, x.precip_oct_jun)
    x["intense_frost_days"] = np.minimum(x.intense_frost_days, x.frost_days)
    for k in INT_FEATURES:
        x[k] = x[k].round()
    return x


def fit_trends(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in F.FEATURES:
        r = stats.linregress(h.year, h[k])
        rows.append({"feature": k, "slope_per_year": r.slope, "intercept": r.intercept,
                     "slope_per_decade": r.slope * 10, "p_value": r.pvalue, "n": len(h)})
    return pd.DataFrame(rows)


def make_scenarios(h: pd.DataFrame, year: int, use_trend: bool = True) -> pd.DataFrame:
    """Один сценарий на каждый прошлый сезон h (признаки + номер сценария)."""
    x = pd.DataFrame({"scenario_year": h.year.to_numpy()})
    tr = fit_trends(h).set_index("feature")
    for k in F.FEATURES:
        if use_trend:
            fit_hist = tr.loc[k, "intercept"] + tr.loc[k, "slope_per_year"] * h.year.to_numpy()
            x[k] = tr.loc[k, "intercept"] + tr.loc[k, "slope_per_year"] * year + (h[k].to_numpy() - fit_hist)
        else:
            x[k] = h[k].to_numpy()
    return _fix(x)


def build(years=FUTURE_YEARS, use_trend: bool = True):
    """Возвращает (summary, scenarios, trends) для всех регионов и обоих источников погоды."""
    hist = load_history()
    summ, scen, trends = [], [], []
    for source in F.SOURCES:
        bundle = F.load_bundle(source)
        mae, naive = F.load_error_levels(source, bundle["name"])
        for region in F.known_regions(bundle):
            h = hist[(hist.region == region) & (hist.weather_source == source)].sort_values("year")
            if len(h) < 8:
                continue
            t = fit_trends(h).assign(region=region, source=source)
            trends.append(t)
            base = float(bundle["region_mean"][region])
            for year in years:
                sc = make_scenarios(h, year, use_trend)
                pred = base + bundle["model"].predict(sc[bundle["features"]])
                risk = classify(sc.assign(weather_quality="ok"))
                terc = pd.qcut(sc.gtk.rank(method="first"), 3, labels=["dry", "mid", "wet"])
                row = {"region": region, "year": year, "source": source, "model": bundle["name"], "base_yield": base,
                       "n_scenarios": len(sc), "p10": np.percentile(pred, 10), "p50": np.percentile(pred, 50),
                       "p90": np.percentile(pred, 90), "mae_loyo": mae, "naive_mae_loyo": naive,
                       "prob_below_norm": float((pred < base).mean()),
                       "prob_drought": float(risk.drought_flag.mean()), "prob_severe_drought": float(risk.severe_drought_flag.mean()),
                       "prob_frost": float(risk.frost_flag.mean()), "prob_heat": float(risk.heat_flag.mean()),
                       "prob_wet": float((sc.gtk > 1.3).mean()),
                       "gtk_p50": float(sc.gtk.median()), "trend_used": use_trend}
                for lab in ("dry", "mid", "wet"):
                    row[f"pred_{lab}"] = float(np.median(pred[(terc == lab).to_numpy()]))
                row["low"] = row["p50"] - (mae or 0)
                row["high"] = row["p50"] + (mae or 0)
                summ.append(row)
                scen.append(sc.assign(region=region, year=year, source=source, pred=pred, anomaly=pred - base,
                                      risk_level=risk.risk_level.to_numpy()))
    return pd.DataFrame(summ), pd.concat(scen, ignore_index=True), pd.concat(trends, ignore_index=True)


def save(years=FUTURE_YEARS, use_trend: bool = True):
    summ, scen, trends = build(years, use_trend)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summ.to_csv(OUT_FORECASTS, index=False, encoding="utf-8-sig")
    scen.to_csv(OUT_SCENARIOS, index=False, encoding="utf-8-sig")
    trends.to_csv(OUT_TRENDS, index=False, encoding="utf-8-sig")
    return summ, scen, trends


def load_or_build():
    """Читает сохранённые прогнозы; если их нет, строит и сохраняет."""
    if OUT_FORECASTS.exists() and OUT_SCENARIOS.exists() and OUT_TRENDS.exists():
        return pd.read_csv(OUT_FORECASTS), pd.read_csv(OUT_SCENARIOS), pd.read_csv(OUT_TRENDS)
    return save()


def main():
    summ, _, tr = save()
    print(summ.groupby(["source", "year"])[["p50", "prob_drought", "prob_below_norm"]].mean().round(2).to_string())
    print(f"\nСохранено: {OUT_FORECASTS.name}, {OUT_SCENARIOS.name}, {OUT_TRENDS.name} ({len(summ)} прогнозов)")


if __name__ == "__main__":
    main()
