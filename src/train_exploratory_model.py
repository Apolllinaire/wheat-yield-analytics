"""Reproduce exploratory Random Forest training on the currently available target series.
This is NOT the final protocol: the target panel is only 6 regions x 2021-2025.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["precip_oct_jun", "precip_may_jun", "tmean_season", "hot_days", "frost_days", "intense_frost_days", "gtk"]
SEED = 42

def main():
    data = pd.read_csv(ROOT / "data/processed/master_dataset.csv")
    data = data[(data.weather_source == "ERA5 (Open-Meteo)") & data.yield_c_ha.notna() & (data.year >= 2021) & (data.weather_quality == "ok")].copy()
    data = data.sort_values(["year", "region_id"])
    predictions = []
    for year in sorted(data.year.unique()):
        train, test = data[data.year < year], data[data.year == year]
        if train.year.nunique() < 2 or test.empty:
            continue
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestRegressor(n_estimators=500, max_depth=3, min_samples_leaf=2, max_features=0.8, random_state=SEED)),
        ])
        model.fit(train[FEATURES], train.yield_c_ha)
        for (_, row), pred in zip(test.iterrows(), model.predict(test[FEATURES])):
            predictions.append({"year": int(year), "region": row.region, "y_true": float(row.yield_c_ha), "y_pred": float(pred)})
    pred = pd.DataFrame(predictions)
    pred.to_csv(ROOT / "reports/predictions/ml_walk_forward_exploratory.csv", index=False)
    if len(pred):
        y, p = pred.y_true.to_numpy(), pred.y_pred.to_numpy()
        metrics = {"n": len(pred), "MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
                   "MAPE": float(np.mean(np.abs((y-p)/y))*100), "R2": r2_score(y, p)}
        print("Exploratory walk-forward metrics:", metrics)
    final = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestRegressor(n_estimators=500, max_depth=3, min_samples_leaf=2, max_features=0.8, random_state=SEED)),
    ])
    final.fit(data[FEATURES], data.yield_c_ha)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models/winter_wheat_rf_exploratory.joblib")
    print("Saved technical prototype. Do not use as validated operational forecast.")

if __name__ == "__main__":
    main()
