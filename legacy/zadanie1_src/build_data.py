# Сборка raw/clean из значений, вручную сверенных с четырьмя выпусками Roschart (Росстат)
import pandas as pd
EDITION = "https://roschart.ru/dataset/val1-{y}-urozhaynost-pshenica-ozimaya"
# Выпуск N содержит колонки «Хозяйства всех категорий — N» и «— N-1»
# (год: (выпуск, колонка))
SRC = {2021:(2022,"prev"), 2022:(2023,"prev"), 2023:(2024,"prev"), 2024:(2024,"cur"), 2025:(2025,"cur")}
# значения «хозяйства всех категорий», ц/га, как в таблицах (2021 — с точностью до 0,1 в источнике)
D = {
 "Белгородская область": {2021:45.0, 2022:56.25, 2023:58.70, 2024:38.48, 2025:51.35},
 "Курская область":      {2021:43.8, 2022:60.59, 2023:60.48, 2024:49.47, 2025:56.35},
 "Краснодарский край":   {2021:60.0, 2022:66.39, 2023:55.85, 2024:62.79, 2025:50.58},
 "Волгоградская область":{2021:25.9, 2022:35.43, 2023:33.21, 2024:20.49, 2025:30.52},
 "Ростовская область":   {2021:39.6, 2022:44.87, 2023:46.37, 2024:35.71, 2025:28.08},
 "Воронежская область":  {2021:29.5, 2022:47.63, 2023:46.60, 2024:28.54, 2025:42.20},
}
RF = {2021:34.30, 2022:44.46, 2023:40.87, 2024:35.41, 2025:39.29}
rows=[]
for reg,s in D.items():
    for y,v in s.items():
        ed=SRC[y][0]
        rows.append(dict(region=reg,year=y,yield_c_ha=v,crop="Пшеница озимая",unit="ц/га",
            scope="Хозяйства всех категорий",
            source="Росстат, бюллетень о состоянии сельского хозяйства (через Roschart)",
            source_url=EDITION.format(y=ed),
            precision="0.1 ц/га (округление источника)" if y==2021 else "0.01 ц/га"))
raw=pd.DataFrame(rows).sort_values(["region","year"])
raw.to_csv("data/raw/winter_wheat_regional_2021_2025.csv",index=False,encoding="utf-8-sig")
clean=raw.copy()
clean["quality_flag"]=clean.precision.map(lambda p:"rounded_source" if p.startswith("0.1") else "source_value")
clean["quality_note"]=clean.quality_flag.map({
 "rounded_source":"Значение 2021 г. взято из колонки «2021» выпуска 2022 г., где оно округлено до 0,1.",
 "source_value":"Значение перенесено из опубликованной таблицы; сверено с двумя выпусками, где год встречается дважды."})
clean=clean.drop(columns=["precision"])
clean.to_csv("data/processed/clean_yield.csv",index=False,encoding="utf-8-sig")
pd.DataFrame([dict(year=y,area="Российская Федерация",crop="Пшеница озимая",yield_c_ha=v,scope="Хозяйства всех категорий",
  source="Росстат (через Roschart)",source_url=EDITION.format(y=SRC[y][0])) for y,v in RF.items()]
 ).to_csv("data/raw/rosstat_rf_winter_wheat_2021_2025.csv",index=False,encoding="utf-8-sig")
print(clean.groupby("region").yield_c_ha.agg(["count","mean","min","max"]).round(2))
