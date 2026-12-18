import sqlite3, pandas as pd
from src.config import DB, ROOT, PROCESSED, REPORTS, REGIONS

def append_df(con, table, frame):
    if frame is not None and not frame.empty: frame.to_sql(table,con,if_exists='append',index=False)

def main():
    DB.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute('PRAGMA foreign_keys=ON')
        con.executescript((ROOT/'db'/'schema.sql').read_text(encoding='utf-8'))
        for table in ['forecasts','risk_flags','weather_features','yield_observations','regions']: con.execute(f'DELETE FROM {table}')
        reg=pd.DataFrame(REGIONS,columns=['region_id','region','district','slug','latitude','longitude']); append_df(con,'regions',reg)
        ypath=PROCESSED/'yield_normalized.csv'; wpath=PROCESSED/'season_features.csv'
        if ypath.exists():
            y=pd.read_csv(ypath); cols=['region_id','year']+[c for c in ['yield_c_ha','crop','unit','scope','source','source_url','quality_flag'] if c in y]; append_df(con,'yield_observations',y[cols])
        if wpath.exists():
            w=pd.read_csv(wpath); cols=['region_id','year','district','weather_source','precip_oct_jun','precip_may_jun','tmean_season','hot_days','frost_days','intense_frost_days','gtk','gtk_class','weather_coverage','gtk_coverage','weather_quality']; append_df(con,'weather_features',w[cols])
        p=REPORTS/'predictions'
        for f in p.glob('*.csv') if p.exists() else []:
            
            try: q=pd.read_csv(f)
            except pd.errors.EmptyDataError: continue
            if q.empty: continue
            cols=['model_name','region_id','region','year','weather_source','y_true','y_pred','split']
            if 'evaluation_scope' in q: cols.append('evaluation_scope')
            append_df(con,'forecasts',q[[c for c in cols if c in q]])
        risk=REPORTS/'risk_flags.csv'
        if risk.exists():
            q=pd.read_csv(risk); cols=['region_id','year','weather_source','drought_flag','severe_drought_flag','frost_flag','heat_flag','risk_level']; append_df(con,'risk_flags',q[cols])
    print(f'База обновлена: {DB}')
if __name__=='__main__': main()
