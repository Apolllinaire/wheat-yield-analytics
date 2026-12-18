"""Обучение ML только на урожайности до 2019 года; тест 2019+ и отдельный walk-forward."""
import warnings, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.config import PROCESSED, REPORTS, TRAIN_END_YEAR, TEST_START_YEAR, SEED
FEATURES=['precip_oct_jun','precip_may_jun','tmean_season','hot_days','frost_days','intense_frost_days','gtk']

def score(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {'n':len(y),'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**.5,'MAPE':float(np.mean(np.abs((y-p)/np.where(y==0,np.nan,y)))*100),'R2':r2_score(y,p) if len(y)>1 else np.nan}

def candidates():
    models={'RandomForest':(RandomForestRegressor(random_state=SEED),{'model__n_estimators':[300,600],'model__max_depth':[None,4,8],'model__min_samples_leaf':[1,2,4]} )}
    try:
        from lightgbm import LGBMRegressor
        models['LightGBM']=(LGBMRegressor(random_state=SEED,verbosity=-1),{'model__n_estimators':[100,300],'model__learning_rate':[.03,.07],'model__num_leaves':[7,15]})
    except ImportError: pass
    try:
        from catboost import CatBoostRegressor
        models['CatBoost']=(CatBoostRegressor(random_seed=SEED,verbose=False,allow_writing_files=False),{'model__iterations':[200,400],'model__depth':[3,5],'model__learning_rate':[.03,.07]})
    except ImportError: pass
    return models

def main():
    path=PROCESSED/'master_dataset.csv'
    if not path.exists(): raise SystemExit('Сначала соберите master_dataset.csv')
    df=pd.read_csv(path); df=df[df.yield_c_ha.notna()]
    if df.empty: raise SystemExit('Нет целевой переменной. ML не запускался.')
    allpred=[]; scores=[]; fitted={}
    for src,g in df.groupby('weather_source'):
        g=g.sort_values(['year','region_id']); train=g[g.year<=TRAIN_END_YEAR].dropna(subset=['yield_c_ha']); test=g[g.year>=TEST_START_YEAR].dropna(subset=['yield_c_ha'])
        if train.year.nunique()<4 or test.empty:
            print(f'{src}: пропуск ML — train years={train.year.nunique()}, test rows={len(test)}. Нужны расширенные данные ЕМИСС.')
            continue
        Xtr=train[FEATURES]; ytr=train.yield_c_ha; Xte=test[FEATURES]; yte=test.yield_c_ha
        # CV folds идут по времени, а не случайно. Все гиперпараметры выбираются только на train.
        
        years=sorted(train.year.unique())
        cv_splits=[]
        for val_year in years[-min(4,len(years)-1):]:
            tr_idx=np.flatnonzero(train.year.to_numpy()<val_year)
            va_idx=np.flatnonzero(train.year.to_numpy()==val_year)
            if len(tr_idx) and len(va_idx): cv_splits.append((tr_idx,va_idx))
        if len(cv_splits)<2:
            print(f'{src}: недостаточно временных фолдов для подбора гиперпараметров.'); continue
        for name,(est,grid) in candidates().items():
            pipe=Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('model',est)])
            try:
                search=GridSearchCV(pipe,grid,cv=cv_splits,scoring='neg_mean_absolute_error',n_jobs=-1)
                search.fit(Xtr,ytr); pred=search.predict(Xte)
                fitted[(name,src)]=search.best_estimator_
                for (_,r),p in zip(test.iterrows(),pred): allpred.append({'model_name':name,'region_id':r.region_id,'region':r.region,'year':r.year,'weather_source':src,'y_true':r.yield_c_ha,'y_pred':float(p),'split':'test_2019_plus'})
                scores.append({'model_name':name,'weather_source':src,**score(yte,pred),'best_params':json.dumps(search.best_params_,ensure_ascii=False)})
                print(name,src,score(yte,pred),search.best_params_)
            except Exception as e: print(f'{name}/{src}: ошибка обучения: {e}')
    REPORTS.mkdir(exist_ok=True,parents=True); (REPORTS/'predictions').mkdir(exist_ok=True)
    pd.DataFrame(allpred).to_csv(REPORTS/'predictions'/'ml_models.csv',index=False)
    pd.DataFrame(scores,columns=['model_name','weather_source','n','MAE','RMSE','MAPE','R2','best_params']).to_csv(REPORTS/'ml_metrics.csv',index=False)
    # Интерпретация SHAP — только если библиотека установлена и есть обученная модель.
    try:
        import shap
        rows=[]
        for (name,src),model in fitted.items():
            g=df[df.weather_source==src].sort_values('year').tail(100)
            explainer=shap.Explainer(model.named_steps['model'])
            imp=np.abs(explainer(model.named_steps['imputer'].transform(g[FEATURES])) .values).mean(axis=0)
            # SimpleImputer add_indicator меняет число колонок; сохраняем технические имена.
            names=model.named_steps['imputer'].get_feature_names_out(FEATURES)
            for feat,val in zip(names,imp): rows.append({'model_name':name,'weather_source':src,'feature':feat,'mean_abs_shap':float(val)})
        pd.DataFrame(rows).to_csv(REPORTS/'shap_importance.csv',index=False)
    except Exception as e: (REPORTS/'shap_status.txt').write_text(f'SHAP не рассчитан: {e}\n',encoding='utf-8')
if __name__=='__main__': main()
