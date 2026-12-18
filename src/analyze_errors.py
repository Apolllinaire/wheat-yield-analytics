import pandas as pd
from src.config import REPORTS

def main():
    files=list((REPORTS/'predictions').glob('*.csv')) if (REPORTS/'predictions').exists() else []
    frames=[]
    for p in files:
        try: d=pd.read_csv(p)
        except pd.errors.EmptyDataError: continue
        if not d.empty: frames.append(d)
    if not frames: print('Нет прогнозов для анализа ошибок.'); return
    d=pd.concat(frames,ignore_index=True); d['error']=d.y_pred-d.y_true; d['abs_error']=d.error.abs()
    REPORTS.mkdir(exist_ok=True,parents=True); d.to_csv(REPORTS/'error_analysis_rows.csv',index=False)
    by=d.groupby(['model_name','region','weather_source']).agg(n=('abs_error','size'),MAE=('abs_error','mean'),bias=('error','mean')).reset_index(); by.to_csv(REPORTS/'error_analysis_by_region.csv',index=False); print(by.sort_values('MAE').to_string(index=False))
if __name__=='__main__': main()
