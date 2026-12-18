"""Пилотное машинное обучение (v8).

ЧТО ДЕЛАЕТ ЭТОТ СКРИПТ (простыми словами):
  1. Берёт таблицу master_dataset.csv (урожайность + погодные признаки).
  2. Оставляет только честные строки: есть урожайность И погода за сезон
     покрыта полностью (weather_quality == 'ok'). Сейчас это 6 регионов x 2021-2024 = 24 строки.
     Год 2025 НЕ берём: погода за него загружена только на ~34 %, это даст мусор.
  3. Сравнивает модели с простыми «наивными» прогнозами двумя способами проверки:
        - walk_forward: учимся на прошлом, предсказываем следующий год (как в жизни);
        - loyo (leave-one-year-out): убираем один год целиком, учимся на остальных.
          Это НЕ прогноз будущего, а проверка «объясняет ли погода разницу между годами».
  4. Сохраняет метрики, предсказания, графики, модель и отчёт.

ИДЕЯ МОДЕЛИ: урожайность = средний уровень региона + отклонение, вызванное погодой.
Средний уровень региона берём из train-лет; модель учится предсказывать только отклонение.
Так модель не путает «Краснодар вообще урожайнее Волгограда» с «в этом году была хорошая погода».

ВАЖНО: 24 наблюдения — очень мало. Это пилот, а не итоговая оценка.
Основной протокол (train до 2018 / test с 2019) по-прежнему требует длинного ряда урожайности.
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED, REPORTS, ROOT, SEED

warnings.filterwarnings("ignore")

FEATURES = ["precip_oct_jun", "precip_may_jun", "tmean_season", "hot_days",
            "frost_days", "intense_frost_days", "gtk"]
SMALL_FEATURES = ["gtk", "precip_may_jun", "hot_days"]  # короткий осмысленный набор для малой выборки
SOURCES = {"ERA5 (Open-Meteo)": "era5", "NASA POWER": "nasa"}  # погодные источники -> суффикс файлов


def make_models() -> dict:
    """Модели, которые предсказывают ОТКЛОНЕНИЕ от среднего региона."""
    return {
        "ridge_gtk": (Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=3.0))]), ["gtk"]),
        "ridge_small": (Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=5.0))]), SMALL_FEATURES),
        "ridge_all": (Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]), FEATURES),
        "random_forest": (RandomForestRegressor(n_estimators=400, max_depth=3, min_samples_leaf=2,
                                                max_features=0.7, random_state=SEED), FEATURES),
        "extra_trees": (ExtraTreesRegressor(n_estimators=400, max_depth=3, min_samples_leaf=2,
                                            max_features=0.7, random_state=SEED), FEATURES),
    }


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"n": len(y), "MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100),
            "R2": r2_score(y, p) if len(y) > 1 else np.nan}


def load_clean(source: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "master_dataset.csv")
    df = df[(df.weather_source == source) & df.yield_c_ha.notna()]
    df = df[df.weather_quality == "ok"].dropna(subset=FEATURES)  # честные строки
    return df.sort_values(["year", "region_id"]).reset_index(drop=True)


def region_mean(train: pd.DataFrame) -> pd.Series:
    return train.groupby("region").yield_c_ha.mean()


def predict_fold(train: pd.DataFrame, test: pd.DataFrame, name: str, model=None, cols=None) -> np.ndarray:
    """Прогноз = средний уровень региона по train + (поправка модели на погоду)."""
    rm = region_mean(train)
    base_test = test.region.map(rm).fillna(train.yield_c_ha.mean()).to_numpy()
    if name == "baseline_global_mean":
        return np.full(len(test), train.yield_c_ha.mean())
    if name == "baseline_region_mean":
        return base_test
    anomaly = train.yield_c_ha.to_numpy() - train.region.map(rm).to_numpy()
    m = model
    m.fit(train[cols], anomaly)
    return base_test + m.predict(test[cols])


def run_scheme(df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    years = sorted(df.year.unique())
    folds = []
    if scheme == "walk_forward":
        folds = [(df[df.year < y], df[df.year == y]) for y in years if len(df[df.year < y].year.unique()) >= 2]
    elif scheme == "loyo":
        folds = [(df[df.year != y], df[df.year == y]) for y in years]
    rows = []
    for tr, te in folds:
        names = ["baseline_global_mean", "baseline_region_mean"] + list(make_models())
        for name in names:
            if name.startswith("baseline"):
                pred = predict_fold(tr, te, name)
            else:
                model, cols = make_models()[name]
                pred = predict_fold(tr, te, name, model, cols)
            for (_, r), p in zip(te.iterrows(), pred):
                rows.append({"scheme": scheme, "model": name, "year": int(r.year), "region": r.region,
                             "y_true": r.yield_c_ha, "y_pred": float(p)})
    return pd.DataFrame(rows)


def feature_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Простая проверка: связаны ли признаки с отклонением урожайности от среднего региона?"""
    d = df.copy()
    d["anomaly"] = d.yield_c_ha - d.groupby("region").yield_c_ha.transform("mean")
    out = []
    for f in FEATURES:
        out.append({"feature": f, "spearman_with_anomaly": d[f].corr(d.anomaly, method="spearman"),
                    "pearson_with_anomaly": d[f].corr(d.anomaly)})
    return pd.DataFrame(out).sort_values("spearman_with_anomaly", key=abs, ascending=False)


def make_figures(pred: pd.DataFrame, metr: pd.DataFrame, signal: pd.DataFrame, source: str, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = REPORTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Сравнение моделей по MAE (меньше = лучше)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    piv = metr.pivot(index="model", columns="scheme", values="MAE").loc[
        ["baseline_global_mean", "baseline_region_mean", "ridge_gtk", "ridge_small", "ridge_all",
         "random_forest", "extra_trees"]]
    piv.plot.bar(ax=ax, rot=30)
    ax.set_ylabel("MAE, ц/га (меньше — лучше)")
    ax.set_title(f"Пилот ML: ошибка моделей (погода: {source}; n=24, 6 регионов × 2021–2024)")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"ml_pilot_model_comparison_{tag}.png", dpi=140)
    plt.close(fig)

    # 2. Факт против прогноза для лучшей модели в loyo
    loyo = metr[metr.scheme == "loyo"].sort_values("MAE")
    best = loyo[~loyo.model.str.startswith("baseline")].iloc[0].model
    d = pred[(pred.scheme == "loyo") & (pred.model == best)]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for reg, g in d.groupby("region"):
        ax.scatter(g.y_true, g.y_pred, label=reg.replace(" область", "").replace(" край", ""), s=50)
    lo, hi = min(d.y_true.min(), d.y_pred.min()) - 3, max(d.y_true.max(), d.y_pred.max()) + 3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Фактическая урожайность, ц/га")
    ax.set_ylabel("Прогноз модели, ц/га")
    ax.set_title(f"Факт и прогноз ({best}, проверка loyo)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"ml_pilot_actual_vs_pred_{tag}.png", dpi=140)
    plt.close(fig)

    # 3. Связь признаков с отклонением урожайности
    fig, ax = plt.subplots(figsize=(7, 4))
    s = signal.sort_values("spearman_with_anomaly")
    ax.barh(s.feature, s.spearman_with_anomaly)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Корреляция Спирмена с отклонением урожайности от среднего региона")
    ax.set_title("Какие погодные признаки связаны с урожайностью (n=24, не причинность)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"ml_pilot_feature_signal_{tag}.png", dpi=140)
    plt.close(fig)


def write_report(metr: pd.DataFrame, signal: pd.DataFrame, source: str, n: int, best_name: str, tag: str) -> None:
    def table(scheme):
        t = metr[metr.scheme == scheme].sort_values("MAE")
        lines = ["| модель | n | MAE | RMSE | R² |", "|---|---|---|---|---|"]
        for _, r in t.iterrows():
            lines.append(f"| {r.model} | {int(r.n)} | {r.MAE:.2f} | {r.RMSE:.2f} | {r.R2:.2f} |")
        return "\n".join(lines)

    base_wf = metr[(metr.scheme == "walk_forward") & (metr.model == "baseline_region_mean")].MAE.iloc[0]
    base_lo = metr[(metr.scheme == "loyo") & (metr.model == "baseline_region_mean")].MAE.iloc[0]
    txt = f"""# Пилотное машинное обучение (v8)

Источник погоды: **{source}**. Наблюдений: **{n}** (6 регионов × 2021–2024).
Год 2025 исключён: погодный сезон загружен лишь на ~34 %, это не настоящие признаки.

## Как устроена модель
Прогноз = средний уровень урожайности региона (по обучающим годам) + поправка модели на погоду.
Так модель учится объяснять *отклонение* от нормы региона, а не «Краснодар урожайнее Волгограда».

## Проверка 1. walk-forward (учимся на прошлом, прогнозируем следующий год; тест 2023 и 2024)
{table('walk_forward')}

## Проверка 2. leave-one-year-out (по очереди скрываем один год; это не прогноз будущего)
{table('loyo')}

Главный «наивный» соперник — `baseline_region_mean`: MAE {base_wf:.2f} (walk-forward) и {base_lo:.2f} (loyo).
Модель имеет смысл только если она его бьёт.

## Какие признаки связаны с отклонением урожайности
{signal.round(2).to_markdown(index=False)}

## Как читать результат (честно)
- Всего 24 строки и 4 года. Любые различия между моделями на таких данных могут быть случайными.
- Ни одна оценка здесь не является итоговой. Итоговая оценка по протоколу «train до 2018 / test с 2019»
  невозможна, пока нет урожайности за 2000–2018 (см. `docs/limitations.md`).
- Корреляция не доказывает причинность.
- Лучшая из ML-моделей по loyo: `{best_name}`. Если она не лучше `baseline_region_mean`,
  правильный вывод — «на текущем объёме данных погодные признаки не улучшают наивный прогноз».

## Что нужно, чтобы ML стал настоящим
1. Урожайность озимой пшеницы по регионам за 2000–2020 (ЕМИСС 31533 или бюллетени Росстата).
2. Погода 2000–2025 для всех 26 регионов (`python -m src.data_loading.download_weather`).
3. Повторить: `python -m src.build_master`, `python -m src.preflight_ml`, `python -m src.train_models`.
"""
    (REPORTS / f"ml_pilot_report_{tag}.md").write_text(txt, encoding="utf-8")


def run_source(source: str) -> pd.DataFrame:
    tag = SOURCES[source]
    df = load_clean(source)
    if df.empty:
        raise SystemExit("Нет честных строк для обучения (нужны урожайность и погода с quality=ok).")
    print(f"Источник: {source}. Строк для пилота: {len(df)}; годы: {sorted(df.year.unique())}; "
          f"регионов: {df.region.nunique()}")
    pred = pd.concat([run_scheme(df, "walk_forward"), run_scheme(df, "loyo")], ignore_index=True)
    rows = []
    for (scheme, model), g in pred.groupby(["scheme", "model"]):
        rows.append({"scheme": scheme, "model": model, **metrics(g.y_true, g.y_pred)})
    metr = pd.DataFrame(rows)
    signal = feature_signal(df)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "predictions").mkdir(exist_ok=True)
    metr.to_csv(REPORTS / f"ml_pilot_metrics_{tag}.csv", index=False)
    pred.to_csv(REPORTS / "predictions" / f"ml_pilot_predictions_{tag}.csv", index=False)
    signal.to_csv(REPORTS / f"ml_pilot_feature_signal_{tag}.csv", index=False)

    lo = metr[(metr.scheme == "loyo") & ~metr.model.str.startswith("baseline")].sort_values("MAE")
    best_name = lo.iloc[0].model
    make_figures(pred, metr, signal, source, tag)
    write_report(metr, signal, source, len(df), best_name, tag)

    # Итоговая «техническая» модель: обучаем на всех 24 строках. НЕ для практического прогноза.
    model, cols = make_models()[best_name]
    rm = region_mean(df)
    model.fit(df[cols], df.yield_c_ha - df.region.map(rm))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": cols, "region_mean": rm.to_dict()},
                ROOT / "models" / f"winter_wheat_pilot_v8_{tag}.joblib")
    (ROOT / "models" / f"winter_wheat_pilot_v8_{tag}_metadata.json").write_text(json.dumps(
        {"status": "pilot_not_validated", "model": best_name, "source": source, "n_train": len(df),
         "years": [int(y) for y in sorted(df.year.unique())], "regions": sorted(df.region.unique()),
         "note": "24 наблюдения; не использовать для практического прогноза"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(metr.sort_values(["scheme", "MAE"]).round(2).to_string(index=False))
    print("\nСвязь признаков с отклонением:\n", signal.round(2).to_string(index=False))
    metr.insert(0, "weather_source", source)
    return metr


def main() -> None:
    """Запускаем оба погодных источника: вывод считается надёжным, только если он держится на обоих."""
    allm = pd.concat([run_source(s) for s in SOURCES], ignore_index=True)
    allm.to_csv(REPORTS / "ml_pilot_metrics_all_sources.csv", index=False)
    print("\nИтог по обоим источникам сохранён: reports/ml_pilot_metrics_all_sources.csv")


if __name__ == "__main__":
    main()
