"""Пороговая диагностика климатических условий. Это индикаторы, не оценка ущерба."""
import pandas as pd, numpy as np
from src.config import PROCESSED, REPORTS

def classify(df):
    x=df.copy()
    valid=x['gtk'].notna()
    if 'weather_quality' in x: valid=valid & x.weather_quality.eq('ok')
    x['drought_flag']=x['gtk'].lt(.7).where(valid)
    x['severe_drought_flag']=x['gtk'].lt(.5).where(valid)
    x['frost_flag']=x.get('intense_frost_days',pd.Series(np.nan,index=x.index)).gt(0).where(valid)
    x['heat_flag']=x.get('hot_days',pd.Series(np.nan,index=x.index)).ge(5).where(valid)
    severe=x['severe_drought_flag'].to_numpy(dtype=bool,na_value=False)
    drought=x['drought_flag'].to_numpy(dtype=bool,na_value=False)
    frost=x['frost_flag'].to_numpy(dtype=bool,na_value=False)
    heat=x['heat_flag'].to_numpy(dtype=bool,na_value=False)
    x['risk_level']=np.select([severe & (frost|heat),severe,drought|frost|heat],['высокий','повышенный','умеренный'],'низкий')
    x.loc[~valid,'risk_level']='нет данных'
    return x

def main():
    f=pd.read_csv(PROCESSED/'season_features.csv'); r=classify(f); REPORTS.mkdir(exist_ok=True,parents=True); r.to_csv(REPORTS/'risk_flags.csv',index=False)
    print(r.groupby(['weather_source','risk_level']).size().to_string())
if __name__=='__main__': main()
