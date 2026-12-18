import pandas as pd, numpy as np
from src.config import PROCESSED, REPORTS

def main():
    p=PROCESSED/'season_features.csv'
    if not p.exists(): raise SystemExit('Нет season_features.csv')
    d=pd.read_csv(p); d=d[d.weather_quality.eq('ok')].copy(); wide=d.pivot_table(index=['region_id','region','year'],columns='weather_source',values=['gtk','precip_may_jun','tmean_season']).reset_index()
    wide.columns=['_'.join(str(x) for x in c if x!='') if isinstance(c,tuple) else c for c in wide.columns]
    rows=[]
    for region,g in wide.groupby('region'):
        for feature in ['gtk','precip_may_jun','tmean_season']:
            cols=[c for c in g.columns if c.startswith(feature+'_')]
            if len(cols)<2: continue
            z=g[cols].dropna()
            rows.append({'region':region,'feature':feature,'n_years':len(z),'pearson_r':z.iloc[:,0].corr(z.iloc[:,1]) if len(z)>1 else np.nan,'mean_abs_difference':(z.iloc[:,0]-z.iloc[:,1]).abs().mean() if len(z) else np.nan})
    out=pd.DataFrame(rows); REPORTS.mkdir(exist_ok=True,parents=True); out.to_csv(REPORTS/'weather_source_comparison.csv',index=False); print(out.to_string(index=False))
if __name__=='__main__': main()
