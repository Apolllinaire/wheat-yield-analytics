"""Доступ к обученной модели и проверка погодных признаков (v9).

Здесь нет прогнозов: прогнозы на будущие годы строит src/future.py, анализирует src/analytics.py.
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd

from src.config import REPORTS, ROOT
from src.features.gtk import gtk_class, gtk_selianinov
from src import ml_pilot

warnings.filterwarnings("ignore")

FEATURES = ml_pilot.FEATURES
SOURCES = ml_pilot.SOURCES  # {"ERA5 (Open-Meteo)": "era5", "NASA POWER": "nasa"}

FEATURE_LABELS = {
    "precip_oct_jun": "Осадки октябрь–июнь, мм",
    "precip_may_jun": "Осадки май–июнь, мм",
    "tmean_season": "Средняя температура октябрь–июнь, °C",
    "hot_days": "Дней с Tmax > 30 °C (апрель–июнь)",
    "frost_days": "Дней с Tmin < 0 °C (апрель–июнь)",
    "intense_frost_days": "Дней с Tmin ≤ −2 °C (апрель–июнь)",
    "gtk": "ГТК Селянинова (май–июнь)",
}

# Допустимые физические границы для проверки ввода (грубые, чтобы поймать опечатки)
HARD_LIMITS = {
    "precip_oct_jun": (0, 2000), "precip_may_jun": (0, 800), "tmean_season": (-15, 25),
    "hot_days": (0, 91), "frost_days": (0, 91), "intense_frost_days": (0, 91), "gtk": (0, 6),
}



# ---------- проверка признаков ----------

def validate_features(f: dict, ref: pd.DataFrame | None = None) -> tuple[list[str], list[str]]:
    """Возвращает (ошибки, предупреждения). Ошибки блокируют прогноз."""
    errors, warns = [], []
    for k in FEATURES:
        v = f.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"Не задан признак: {FEATURE_LABELS[k]}")
            continue
        lo, hi = HARD_LIMITS[k]
        if not lo <= float(v) <= hi:
            errors.append(f"{FEATURE_LABELS[k]}: значение {v} вне допустимых границ [{lo}; {hi}] — проверьте единицы и опечатки")
    if errors:
        return errors, warns
    if f["precip_may_jun"] > f["precip_oct_jun"]:
        errors.append("Осадки за май–июнь не могут быть больше осадков за октябрь–июнь (май–июнь входят в этот период).")
    if f["intense_frost_days"] > f["frost_days"]:
        errors.append("Дней с Tmin ≤ −2 °C не может быть больше, чем дней с Tmin < 0 °C.")
    if ref is not None and not ref.empty:
        for k in FEATURES:
            lo, hi = float(ref[k].min()), float(ref[k].max())
            if not lo <= float(f[k]) <= hi:
                warns.append(f"«{FEATURE_LABELS[k]}» = {f[k]:.2f} вне диапазона обучения [{lo:.2f}; {hi:.2f}]: "
                             "модель экстраполирует, деревья дадут «потолок» значения.")
    return errors, warns


# ---------- 3. модель ----------

def _tag(source: str) -> str:
    return SOURCES[source]


def load_training(source: str) -> pd.DataFrame:
    try:
        return ml_pilot.load_clean(source)
    except Exception:
        return pd.DataFrame()


def load_bundle(source: str) -> dict:
    """Загружает сохранённую пилотную модель. Если файл несовместим с версией sklearn — переобучает за секунды."""
    tag = _tag(source)
    path = ROOT / "models" / f"winter_wheat_pilot_v8_{tag}.joblib"
    meta_path = ROOT / "models" / f"winter_wheat_pilot_v8_{tag}_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if path.exists():
        try:
            b = joblib.load(path)
            b["meta"] = meta
            b["name"] = meta.get("model", "unknown")
            return b
        except Exception:
            pass
    df = load_training(source)
    if df.empty:
        raise FileNotFoundError("Нет обученной модели и нет данных для обучения. Выполните: python -m src.ml_pilot")
    metr = pd.read_csv(REPORTS / f"ml_pilot_metrics_{tag}.csv") if (REPORTS / f"ml_pilot_metrics_{tag}.csv").exists() else None
    name = meta.get("model")
    if not name and metr is not None:
        lo = metr[(metr.scheme == "loyo") & ~metr.model.str.startswith("baseline")].sort_values("MAE")
        name = lo.iloc[0].model
    name = name or "extra_trees"
    model, cols = ml_pilot.make_models()[name]
    rm = ml_pilot.region_mean(df)
    model.fit(df[cols], df.yield_c_ha - df.region.map(rm))
    return {"model": model, "features": cols, "region_mean": rm.to_dict(), "meta": meta, "name": name}


def load_error_levels(source: str, model_name: str) -> tuple[float | None, float | None]:
    """MAE модели и наивного прогноза региона в проверке leave-one-year-out (ц/га)."""
    p = REPORTS / f"ml_pilot_metrics_{_tag(source)}.csv"
    if not p.exists():
        return None, None
    m = pd.read_csv(p)
    m = m[m.scheme == "loyo"].set_index("model").MAE
    return (float(m[model_name]) if model_name in m.index else None,
            float(m["baseline_region_mean"]) if "baseline_region_mean" in m.index else None)


def known_regions(bundle: dict) -> list[str]:
    return sorted(bundle["region_mean"])
