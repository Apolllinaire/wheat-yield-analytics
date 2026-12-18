"""Временная валидация базовых моделей. Никакого случайного train_test_split."""
import warnings
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from src.config import PROCESSED, REPORTS, TRAIN_END_YEAR, TEST_START_YEAR

def metrics(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float); mask=np.isfinite(y)&np.isfinite(p); y,p=y[mask],p[mask]
    if not len(y): return {'n':0,'MAE':np.nan,'RMSE':np.nan,'MAPE':np.nan,'R2':np.nan}
    return {'n':len(y),'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**.5,'MAPE':np.mean(np.abs((y-p)/np.where(y==0,np.nan,y)))*100,'R2':r2_score(y,p) if len(y)>1 else np.nan}

def baseline_predictions(df):
    rows=[]
    # Методы без погодных признаков считаются один раз на регион, а не дублируются по источникам.
    base=df.drop_duplicates(['region_id','year']).copy()
    for (rid,reg),g in base.groupby(['region_id','region']):
        g=g.sort_values('year')
        for _,r in g[g.year>=TEST_START_YEAR].iterrows():
            hist=g[(g.year<r.year)&g.yield_c_ha.notna()]
            if len(hist)<2 or pd.isna(r.yield_c_ha): continue
            y=hist.yield_c_ha.to_numpy(float); years=hist.year.to_numpy(float)
            preds={'naive_last':y[-1], 'historical_mean':float(y.mean()), 'linear_trend':float(np.polyval(np.polyfit(years,y,1),r.year))}
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing
                if len(y)>=4: preds['holt_linear']=float(ExponentialSmoothing(y,trend='add',seasonal=None,initialization_method='estimated').fit(optimized=True).forecast(1)[0])
            except Exception: pass
            for model,pred in preds.items(): rows.append({'model_name':model,'region_id':rid,'region':reg,'year':int(r.year),'weather_source':'не используется','y_true':r.yield_c_ha,'y_pred':pred,'split':'walk_forward','evaluation_scope':'exploratory_short_target_series','valid_main_split':bool((g[g.year<=TRAIN_END_YEAR].yield_c_ha.notna()).shape[0]>=4)})
    # Линейная регрессия с ГТК — отдельный расчёт для каждого погодного источника.
    for (rid,reg,src),g in df.groupby(['region_id','region','weather_source']):
        g=g.sort_values('year')
        for _,r in g[g.year>=TEST_START_YEAR].iterrows():
            hist=g[(g.year<r.year)&g.yield_c_ha.notna()].dropna(subset=['gtk'])
            if len(hist)<4 or pd.isna(r.yield_c_ha) or pd.isna(r.gtk): continue
            lm=LinearRegression().fit(hist[['gtk']],hist.yield_c_ha)
            pred=float(lm.predict(pd.DataFrame({'gtk':[r.gtk]}))[0])
            rows.append({'model_name':'linear_gtk','region_id':rid,'region':reg,'year':int(r.year),'weather_source':src,'y_true':r.yield_c_ha,'y_pred':pred,'split':'walk_forward','evaluation_scope':'exploratory_short_target_series','valid_main_split':bool((g[g.year<=TRAIN_END_YEAR].yield_c_ha.notna()).shape[0]>=4)})
    return pd.DataFrame(rows)

def fixed_split_predictions(df):
    """Основной holdout: обучение <=2018, тест >=2019; никаких данных из теста в fit."""
    rows=[]
    base=df.drop_duplicates(['region_id','year']).copy()
    for (rid,reg),g in base.groupby(['region_id','region']):
        g=g.sort_values('year'); train=g[(g.year<=TRAIN_END_YEAR)&g.yield_c_ha.notna()]; test=g[(g.year>=TEST_START_YEAR)&g.yield_c_ha.notna()]
        if len(train)<4 or test.empty: continue
        y=train.yield_c_ha.to_numpy(float); years=train.year.to_numpy(float); last_year=int(train.year.max())
        trend=np.polyfit(years,y,1); mean=float(y.mean()); naive=float(y[-1])
        holt=None
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            holt=ExponentialSmoothing(y,trend='add',seasonal=None,initialization_method='estimated').fit(optimized=True)
        except Exception: pass
        for _,r in test.iterrows():
            preds={'naive_last':naive,'historical_mean':mean,'linear_trend':float(np.polyval(trend,r.year))}
            if holt is not None:
                horizon=max(1,int(r.year)-last_year)
                try: preds['holt_linear']=float(holt.forecast(horizon)[-1])
                except Exception: pass
            for model,pred in preds.items(): rows.append({'model_name':model,'region_id':rid,'region':reg,'year':int(r.year),'weather_source':'не используется','y_true':r.yield_c_ha,'y_pred':pred,'split':'test_2019_2025','evaluation_scope':'main_temporal_holdout','valid_main_split':True})
    # Регрессия с ГТК: отдельная модель для каждого источника погоды.
    for (rid,reg,src),g in df.groupby(['region_id','region','weather_source']):
        train=g[(g.year<=TRAIN_END_YEAR)&g.yield_c_ha.notna()].dropna(subset=['gtk'])
        test=g[(g.year>=TEST_START_YEAR)&g.yield_c_ha.notna()].dropna(subset=['gtk'])
        if len(train)<4 or test.empty: continue
        lm=LinearRegression().fit(train[['gtk']],train.yield_c_ha)
        for _,r in test.iterrows():
            pred=float(lm.predict(pd.DataFrame({'gtk':[r.gtk]}))[0])
            rows.append({'model_name':'linear_gtk','region_id':rid,'region':reg,'year':int(r.year),'weather_source':src,'y_true':r.yield_c_ha,'y_pred':pred,'split':'test_2019_2025','evaluation_scope':'main_temporal_holdout','valid_main_split':True})
    return pd.DataFrame(rows)

def main():
    p=PROCESSED/'master_dataset.csv'
    if not p.exists(): raise SystemExit('Сначала python -m src.build_master')
    d=pd.read_csv(p); d=d[d.yield_c_ha.notna()]
    if d.empty: raise SystemExit('Нет наблюдений урожайности.')
    pred=pd.concat([fixed_split_predictions(d),baseline_predictions(d)],ignore_index=True); REPORTS.mkdir(exist_ok=True,parents=True); (REPORTS/'predictions').mkdir(exist_ok=True)
    pred.to_csv(REPORTS/'predictions'/'baselines.csv',index=False)
    if pred.empty:
        print('Недостаточно исторических лет для walk-forward. Метрики не рассчитывались.'); return
    score=[]
    for (model,src,split),g in pred.groupby(['model_name','weather_source','split']): score.append({'model_name':model,'weather_source':src,'split':split,'evaluation_scope':g.evaluation_scope.iloc[0],'valid_main_split':bool(g.valid_main_split.all()),**metrics(g.y_true,g.y_pred)})
    s=pd.DataFrame(score).sort_values('MAE'); s.to_csv(REPORTS/'baseline_metrics.csv',index=False); print(s.to_string(index=False))
if __name__=='__main__': main()
