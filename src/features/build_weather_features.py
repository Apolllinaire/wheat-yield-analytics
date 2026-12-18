import json
import pandas as pd
import numpy as np
from src.config import RAW, INTERIM, PROCESSED, REGIONS, START_YEAR, END_YEAR, MIN_COVERAGE
from src.features.gtk import gtk_selianinov, gtk_class

def load_daily():
    rows=[]
    for source,folder in [('NASA POWER','nasa_power'),('ERA5 (Open-Meteo)','open_meteo')]:
        for rid,name,district,slug,lat,lon in REGIONS:
            folder_path=RAW/folder
            candidates=sorted(folder_path.glob(f'{slug}_{START_YEAR}_*.json'))
            if not candidates: continue
            p=candidates[-1]
            obj=json.loads(p.read_text(encoding='utf-8')); meta=obj.get('_project_meta',{})
            if folder=='nasa_power':
                pars=obj.get('properties',{}).get('parameter',{}) or obj.get('parameters',{})
                if not pars: continue
                dates=sorted(pars.get('T2M',{}))
                for d in dates:
                    def val(k):
                        x=pars.get(k,{}).get(d); return np.nan if x is None or x in (-999,-999.0) else float(x)
                    rows.append((rid,name,district,pd.to_datetime(d),source,val('T2M'),val('T2M_MIN'),val('T2M_MAX'),val('PRECTOTCORR')))
            else:
                daily=obj.get('daily',{}); dates=daily.get('time',[])
                keys=['temperature_2m_mean','temperature_2m_min','temperature_2m_max','precipitation_sum']
                for i,d in enumerate(dates):
                    vals=[daily.get(k,[None]*len(dates))[i] for k in keys]
                    rows.append((rid,name,district,pd.to_datetime(d),source,*[np.nan if v is None else float(v) for v in vals]))
    return pd.DataFrame(rows,columns=['region_id','region','district','date','weather_source','tmean','tmin','tmax','precip'])

def build():
    INTERIM.mkdir(parents=True,exist_ok=True); PROCESSED.mkdir(parents=True,exist_ok=True)
    d=load_daily()
    if d.empty: raise SystemExit('Нет дневных погодных файлов. Сначала запустите python -m src.data_loading.download_weather')
    d=d.drop_duplicates(['region_id','date','weather_source']).sort_values(['region_id','weather_source','date'])
    d.to_csv(INTERIM/'daily_weather_all_regions.csv',index=False)
    out=[]
    for (rid,region,district,source),g in d.groupby(['region_id','region','district','weather_source']):
        g=g.set_index('date').sort_index()
        for year in range(START_YEAR,END_YEAR+1):
            # Прогноз на 1 июля: погодные данные только до 30 июня включительно.
            w=g.loc[(g.index>=pd.Timestamp(year-1,10,1)) & (g.index<=pd.Timestamp(year,6,30))]
            spring=g.loc[(g.index>=pd.Timestamp(year,4,1)) & (g.index<=pd.Timestamp(year,6,30))]
            mayjun=g.loc[(g.index>=pd.Timestamp(year,5,1)) & (g.index<=pd.Timestamp(year,6,30))]
            expected=(pd.Timestamp(year,6,30)-pd.Timestamp(year-1,10,1)).days+1
            coverage=w.index.nunique()/expected if expected else 0
            expected_mj=(pd.Timestamp(year,6,30)-pd.Timestamp(year,5,1)).days+1
            coverage_mj=mayjun.index.nunique()/expected_mj if expected_mj else 0
            gtk=gtk_selianinov(mayjun.tmean,mayjun.precip)
            out.append({'region_id':rid,'region':region,'district':district,'year':year,'weather_source':source,
                'precip_oct_jun':w.precip.sum(min_count=1),'precip_may_jun':mayjun.precip.sum(min_count=1),
                'tmean_season':w.tmean.mean(),'hot_days':int((spring.tmax>30).sum()),
                'frost_days':int((spring.tmin<0).sum()),'intense_frost_days':int((spring.tmin<=-2).sum()),
                'gtk':gtk,'gtk_class':gtk_class(gtk),'weather_coverage':round(coverage,4),'gtk_coverage':round(coverage_mj,4),
                'weather_quality':'ok' if min(coverage,coverage_mj)>=MIN_COVERAGE else 'low_coverage'})
    f=pd.DataFrame(out); f.to_csv(PROCESSED/'season_features.csv',index=False)
    print(f'Сезонных строк: {len(f):,}; регионов: {f.region_id.nunique()}; источников: {f.weather_source.nunique()}')
    return f
if __name__=='__main__': build()
