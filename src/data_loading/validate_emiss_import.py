"""Строгая проверка выгрузки ЕМИСС перед включением в master_dataset."""
from pathlib import Path
import argparse
import pandas as pd
from src.config import DATA, PROCESSED, INTERIM, REGIONS

EXPECTED = ["region", "year", "yield_c_ha", "crop", "unit", "scope", "source", "source_url"]
ALIASES = {
    "Москва": "г. Москва", "город Москва": "г. Москва",
    "Севастополь": "г. Севастополь", "город Севастополь": "г. Севастополь",
}
REGION_NAMES = {r[1] for r in REGIONS}

def validate(path: Path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing}")
    df = df[EXPECTED].copy()
    df["region"] = df.region.astype(str).str.strip().replace(ALIASES)
    df["year"] = pd.to_numeric(df.year.astype(str).str.replace(",", ".", regex=False), errors="coerce")
    df["yield_c_ha"] = pd.to_numeric(df.yield_c_ha.astype(str).str.replace(",", ".", regex=False), errors="coerce")
    df["crop"] = df.crop.astype(str).str.strip()
    df["unit"] = df.unit.astype(str).str.strip()
    df["scope"] = df.scope.astype(str).str.strip()
    errors = []
    if df[["region", "year", "yield_c_ha"]].isna().any().any():
        errors.append("Есть пустые или нечисловые регион/год/урожайность.")
    if not df.region.isin(REGION_NAMES).all():
        errors.append("Есть регионы вне реестра ЦФО/ЮФО: " + ", ".join(sorted(set(df.loc[~df.region.isin(REGION_NAMES), "region"]))))
    if not df.year.dropna().between(2000, 2025).all():
        errors.append("Год должен находиться в диапазоне 2000–2025.")
    if not df.yield_c_ha.dropna().between(0, 150).all():
        errors.append("Урожайность вне контрольного диапазона 0–150 ц/га; проверьте единицы.")
    if not df.crop.str.contains("пшеница озимая", case=False, na=False).all():
        errors.append("Культура должна быть именно «Пшеница озимая».")
    if not df.unit.str.fullmatch(r"ц\s*/\s*га", case=False, na=False).all():
        errors.append("Единица измерения должна быть ц/га.")
    if not df.scope.str.contains("хозяйства всех категорий", case=False, na=False).all():
        errors.append("Охват должен быть «Хозяйства всех категорий».")
    if df.duplicated(["region", "year"]).any():
        errors.append("Дубли по паре регион–год; устраните их по первоисточнику, не усредняйте.")
    if df.source.isna().any() or df.source_url.isna().any():
        errors.append("Для каждой записи обязательны источник и URL.")
    if errors:
        raise ValueError("\n".join(errors))
    df["year"] = df.year.astype(int)
    df = df.sort_values(["region", "year"]).reset_index(drop=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame([{
        "rows": len(df), "regions": df.region.nunique(),
        "year_min": int(df.year.min()), "year_max": int(df.year.max()),
        "missing_region_years_not_filled": True,
        "crop": "Пшеница озимая", "unit": "ц/га",
        "scope": "Хозяйства всех категорий", "status": "PASS"
    }])
    report.to_csv(INTERIM / "emiss_import_validation.csv", index=False)
    out = DATA / "raw" / "emiss" / "emiss_31533_long.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(report.to_string(index=False))
    print(f"Проверенный файл сохранён: {out}")
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(DATA / "raw" / "emiss" / "emiss_31533_candidate.csv"))
    args = p.parse_args()
    validate(Path(args.input))

if __name__ == "__main__":
    main()
