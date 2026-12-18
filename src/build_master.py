"""Проверка и склейка урожайности с сезонной погодой.
Ключ master: (region_id, year, weather_source). Никаких искусственных значений.
"""
import pandas as pd, numpy as np, json
from src.config import ROOT, DATA, PROCESSED, INTERIM, REGIONS
YIELD=PROCESSED/'clean_yield.csv'
WEATHER=PROCESSED/'season_features.csv'
EMISS=DATA/'raw'/'emiss'/'emiss_31533_long.csv'
# Дополнительная региональная панель Росстата (26 регионов, 2023–2025).
# Файл не дублируется с отдельным срезом 2024–2025: используется единый источник.
REGIONAL_PANEL=DATA/'raw'/'regional_winter_wheat_2023_2025_26_regions_roschart.csv'

def registry():
    return pd.DataFrame(REGIONS,columns=['region_id','region','district','slug','latitude','longitude'])

def load_yield():
    frames=[]
    if YIELD.exists(): frames.append(pd.read_csv(YIELD,encoding='utf-8-sig'))
    if REGIONAL_PANEL.exists(): frames.append(pd.read_csv(REGIONAL_PANEL,encoding='utf-8-sig'))
    if EMISS.exists(): frames.append(pd.read_csv(EMISS,encoding='utf-8-sig'))
    if not frames: raise FileNotFoundError('Нет clean_yield.csv и emiss_31533_long.csv')
    y=pd.concat(frames,ignore_index=True,sort=False)
    # унификация имён полей и типов
    aliases={'region_name':'region','yield':'yield_c_ha','value':'yield_c_ha'}
    y=y.rename(columns={k:v for k,v in aliases.items() if k in y.columns and v not in y.columns})
    required=['region','year','yield_c_ha','crop','unit','scope']
    missing=[c for c in required if c not in y]
    if missing: raise ValueError(f'В урожайности отсутствуют колонки: {missing}')
    y['region']=y.region.astype(str).str.strip()
    aliases={'Москва':'г. Москва','город Москва':'г. Москва','Севастополь':'г. Севастополь','город Севастополь':'г. Севастополь'}
    y['region']=y.region.replace(aliases)
    y['year']=pd.to_numeric(y.year.astype(str).str.replace(',', '.', regex=False),errors='coerce').astype('Int64')
    y['yield_c_ha']=pd.to_numeric(y.yield_c_ha.astype(str).str.replace(',', '.', regex=False),errors='coerce')
    y=y.dropna(subset=['year','yield_c_ha']).copy(); y['year']=y.year.astype(int); y=y[y.year.between(2000,2025)]
    if 'crop' in y: y=y[y.crop.astype(str).str.contains('озим',case=False,na=False)]
    if 'unit' in y: y=y[y.unit.astype(str).str.contains('ц/га|ц / га',case=False,regex=True,na=False)]
    if 'scope' in y: y=y[y.scope.astype(str).str.contains('всех категорий',case=False,na=False)]
    for col,default in [('quality_flag','source_value'),('source','не указан'),('source_url','')]:
        if col not in y: y[col]=default
        y[col]=y[col].fillna(default)
    reg=registry(); y=y.merge(reg[['region','region_id','district']],on='region',how='inner')
    dup=y.duplicated(['region_id','year'],keep=False)
    if dup.any():
        # Приоритет: выгрузка ЕМИСС, затем региональная панель Росстата,
        # затем исходная пилотная таблица. Разные значения в одном приоритетном
        # источнике блокируют сборку; одинаковые значения схлопываются.
        src=y.source.astype(str).str.lower()
        y['src_rank']=np.select(
            [src.str.contains('емисс'), src.str.contains('росстат|росстат|rosstat')],
            [3,2], default=1
        )
        conflicts=(y[dup].groupby(['region_id','year']).agg(
            min_value=('yield_c_ha','min'),
            max_value=('yield_c_ha','max'),
            sources=('source',lambda z:'; '.join(sorted(set(z.astype(str)))))
        ).reset_index())
        conflicts.to_csv(INTERIM/'yield_conflicts.csv',index=False)
        selected=[]
        for _,g in y.groupby(['region_id','year'],sort=False):
            top=g[g.src_rank.eq(g.src_rank.max())]
            if top.yield_c_ha.round(6).nunique()>1:
                raise ValueError(f'Конфликт урожайности внутри приоритетного источника: {top.region.iloc[0]}, {top.year.iloc[0]}')
            # Проверяем и межисточниковые расхождения: не скрываем конфликт
            if g.yield_c_ha.round(6).nunique()>1:
                raise ValueError(f'Расхождение источников урожайности: {g.region.iloc[0]}, {g.year.iloc[0]}')
            selected.append(top.iloc[0])
        y=pd.DataFrame(selected).drop(columns='src_rank')
    return y

def main():
    PROCESSED.mkdir(exist_ok=True,parents=True); INTERIM.mkdir(exist_ok=True,parents=True)
    y=load_yield(); y.to_csv(PROCESSED/'yield_normalized.csv',index=False)
    if not WEATHER.exists(): raise FileNotFoundError('Нет season_features.csv. Сначала рассчитайте погоду.')
    w=pd.read_csv(WEATHER)
    m=w.merge(y[['region_id','region','year','yield_c_ha','quality_flag','source','source_url']],on=['region_id','region','year'],how='left',validate='many_to_one')
    m['target_available']=m.yield_c_ha.notna()
    m=m.sort_values(['region_id','year','weather_source'])
    m.to_csv(PROCESSED/'master_dataset.csv',index=False)
    coverage=(m.groupby(['region_id','region','district']).agg(weather_rows=('year','size'),yield_rows=('yield_c_ha','count')).reset_index())
    coverage=registry()[['region_id','region','district']].merge(coverage,on=['region_id','region','district'],how='left').fillna({'weather_rows':0,'yield_rows':0})
    coverage.to_csv(INTERIM/'master_coverage.csv',index=False)
    print(f'Master: {len(m)} строк; регионов с погодой {m.region_id.nunique()}; регионов с урожайностью {m.loc[m.target_available,"region_id"].nunique()}')
    print(coverage.to_string(index=False))
    return m
if __name__=='__main__': main()
