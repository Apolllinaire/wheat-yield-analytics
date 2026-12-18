"""Проверка готовности данных к финальному обучению без подмены метрик."""
import json
import pandas as pd
from src.config import PROCESSED, REPORTS, TRAIN_END_YEAR, TEST_START_YEAR, MIN_COVERAGE, REGIONS

FEATURES = ["precip_oct_jun", "precip_may_jun", "tmean_season", "hot_days",
            "frost_days", "intense_frost_days", "gtk"]

def main():
    path = PROCESSED / "master_dataset.csv"
    if not path.exists():
        raise SystemExit("Нет master_dataset.csv. Выполните сборку master.")
    df = pd.read_csv(path)
    required = {"region_id", "region", "year", "weather_source", "yield_c_ha", *FEATURES,
                "weather_coverage", "gtk_coverage"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"В master_dataset.csv отсутствуют поля: {missing}")
    rows = []
    for source, group in df.groupby("weather_source"):
        target = group[group.yield_c_ha.notna()].copy()
        train = target[target.year <= TRAIN_END_YEAR]
        test = target[target.year >= TEST_START_YEAR]
        usable = group[(group.weather_coverage >= MIN_COVERAGE) &
                       (group.gtk_coverage >= MIN_COVERAGE)]
        rows.append({
            "weather_source": source,
            "rows_total": len(group),
            "regions_with_weather": int(group.loc[group.weather_coverage.notna(), "region_id"].nunique()),
            "regions_with_target": int(target.region_id.nunique()),
            "target_rows_total": len(target),
            "train_rows": len(train),
            "train_years": int(train.year.nunique()),
            "test_rows": len(test),
            "test_years": int(test.year.nunique()),
            "regions_with_train_target": int(train.region_id.nunique()),
            "regions_with_test_target": int(test.region_id.nunique()),
            "rows_weather_coverage_ge_threshold": len(usable),
            "rows_with_all_features": int(usable[FEATURES].notna().all(axis=1).sum()),
            "eligible_for_final_ml": bool(train.year.nunique() >= 4 and len(test) > 0 and
                                           usable[FEATURES].notna().all(axis=1).sum() > 0)
        })
    out = pd.DataFrame(rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / "ml_readiness_by_source.csv", index=False, encoding="utf-8-sig")
    reasons = []
    if not df[df.yield_c_ha.notna()].query("year <= @TRAIN_END_YEAR").shape[0]:
        reasons.append(f"Нет целевой урожайности до {TRAIN_END_YEAR} года.")
    if not df[df.yield_c_ha.notna()].query("year >= @TEST_START_YEAR").shape[0]:
        reasons.append(f"Нет тестовой целевой урожайности начиная с {TEST_START_YEAR} года.")
    if not out.eligible_for_final_ml.any():
        reasons.append("Ни один погодный источник не прошёл совокупные условия допуска.")
    summary = {
        "train_period": f"до {TRAIN_END_YEAR} включительно",
        "test_period": f"{TEST_START_YEAR}+",
        "min_weather_coverage": MIN_COVERAGE,
        "sources": out.to_dict(orient="records"),
        "final_ml_allowed": bool(out.eligible_for_final_ml.any()),
        "blocking_reasons": reasons,
        "policy": "Не создавать фиктивные значения, не интерполировать урожайность, не публиковать метрики при отсутствии теста."
    }
    (REPORTS / "ml_readiness_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print("\nFINAL_ML_ALLOWED:", summary["final_ml_allowed"])
    for reason in reasons:
        print("BLOCK:", reason)

if __name__ == "__main__":
    main()
