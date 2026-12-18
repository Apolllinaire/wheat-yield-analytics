import pandas as pd
from pathlib import Path
from src.config import REPORTS

def main():
    paths=[REPORTS/'baseline_metrics.csv',REPORTS/'ml_metrics.csv']
    frames=[]
    for p in paths:
        if p.exists():
            
            try: d=pd.read_csv(p)
            except pd.errors.EmptyDataError: continue
            if not d.empty: d['source_file']=p.name; frames.append(d)
    if not frames:
        print('Метрик пока нет: расширьте ряд урожайности и запустите evaluate/train_models.'); return
    out=pd.concat(frames,ignore_index=True,sort=False)
    pred_path=REPORTS/'predictions'/'baselines.csv'
    if pred_path.exists():
        try: pred=pd.read_csv(pred_path)
        except pd.errors.EmptyDataError: pred=pd.DataFrame()
        if not pred.empty:
            naive=pred[pred.model_name.eq('naive_last')][['region_id','year','split','y_pred']].rename(columns={'y_pred':'naive_pred'})
            for idx,row in out.iterrows():
                sub=pred[(pred.model_name==row.model_name)&(pred.weather_source==row.weather_source)&(pred.split==row.get('split'))]
                if sub.empty: continue
                joined=sub.merge(naive,on=['region_id','year','split'],how='inner')
                if len(joined):
                    naive_mae=(joined.y_true-joined.naive_pred).abs().mean()
                    out.loc[idx,'naive_MAE']=naive_mae
                    out.loc[idx,'MAE_improvement_vs_naive_pct']=(naive_mae-row.MAE)/naive_mae*100 if naive_mae else float('nan')
    out=out.sort_values(['MAE','RMSE'])
    out.to_csv(REPORTS/'leaderboard.csv',index=False); print(out.to_string(index=False))
if __name__=='__main__': main()
