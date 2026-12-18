"""Аудит готовности региональных рядов урожайности и погоды к ML."""
import json
import pandas as pd
from src.config import RAW, PROCESSED, INTERIM, REGIONS, START_YEAR, END_YEAR, TRAIN_END_YEAR, TEST_START_YEAR

def run():
    INTERIM.mkdir(parents=True, exist_ok=True)
    yield_path = PROCESSED / "yield_normalized.csv"
    if not yield_path.exists():
        raise SystemExit("Нет yield_normalized.csv. Сначала выполните python -m src.build_master")
    y = pd.read_csv(yield_path)
    rows = []
    for rid, region, district, slug, lat, lon in REGIONS:
        yr = y.loc[y.region_id == rid, "year"] if "region_id" in y else pd.Series(dtype=float)
        rec = {"region_id": rid, "region": region, "district": district,
               "yield_n": int(yr.notna().sum()), "yield_first_year": int(yr.min()) if len(yr.dropna()) else None,
               "yield_last_year": int(yr.max()) if len(yr.dropna()) else None,
               "yield_train_years": int(yr[yr <= TRAIN_END_YEAR].nunique()),
               "yield_test_years": int(yr[yr >= TEST_START_YEAR].nunique())}
        for folder, label in [("open_meteo", "era5"), ("nasa_power", "nasa")]:
            candidates = sorted((RAW / folder).glob(f"{slug}_{START_YEAR}_*.json"))
            f = candidates[-1] if candidates else None
            ok = False
            dates = 0
            if f is not None:
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                    if folder == "open_meteo":
                        dates = len(obj.get("daily", {}).get("time", []))
                        ok = dates > 0 and "error" not in obj
                    else:
                        par = obj.get("properties", {}).get("parameter", {}) or obj.get("parameters", {})
                        dates = len(par.get("T2M", {}))
                        ok = dates > 0 and bool(par)
                except Exception:
                    pass
            rec[f"{label}_file_ok"] = ok
            rec[f"{label}_daily_records"] = dates
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(INTERIM / "data_readiness_by_region.csv", index=False)
    summary = {
        "regions_total": len(REGIONS),
        "regions_with_yield": int((out.yield_n > 0).sum()),
        "regions_with_pre2019_yield": int((out.yield_train_years > 0).sum()),
        "regions_with_era5_file": int(out.era5_file_ok.sum()),
        "regions_with_nasa_file": int(out.nasa_file_ok.sum()),
        "target_train_years_present": sorted(int(v) for v in y.loc[y.year <= TRAIN_END_YEAR, "year"].dropna().unique()),
        "target_test_years_present": sorted(int(v) for v in y.loc[y.year >= TEST_START_YEAR, "year"].dropna().unique()),
        "main_ml_ready": bool((out.yield_train_years.sum() > 0) and out.era5_file_ok.all()),
        "note": "Наличие погодного файла не гарантирует достаточную полноту; смотрите weather_coverage в season_features.csv."
    }
    (INTERIM / "data_readiness_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return out, summary

if __name__ == "__main__":
    run()
