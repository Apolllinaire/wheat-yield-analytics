"""Precision/recall только при наличии подтверждённой разметки известных засушливых лет."""
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from src.config import PROCESSED, REPORTS, DATA

def main():
    labels_path=DATA/'raw'/'known_drought_years.csv'
    features=pd.read_csv(REPORTS/'risk_flags.csv') if (REPORTS/'risk_flags.csv').exists() else pd.read_csv(PROCESSED/'season_features.csv')
    if not labels_path.exists():
        print('Разметка known_drought_years.csv отсутствует. Precision/recall не рассчитываются: это не должно подменяться произвольной «истиной».')
        return
    labels=pd.read_csv(labels_path); merged=features.merge(labels,on=['region','year'],how='inner')
    if merged.empty: print('Нет совпадающих наблюдений для валидации риска.'); return
    merged=merged.dropna(subset=['drought_observed','gtk'])
    if 'weather_quality' in merged: merged=merged[merged.weather_quality.eq('ok')]
    merged['predicted']=merged.gtk<.7
    y=merged.drought_observed.astype(int); p=merged.predicted.astype(int)
    result=pd.DataFrame([{'n':len(merged),'precision':precision_score(y,p,zero_division=0),'recall':recall_score(y,p,zero_division=0),'f1':f1_score(y,p,zero_division=0),'tn':confusion_matrix(y,p,labels=[0,1])[0,0],'fp':confusion_matrix(y,p,labels=[0,1])[0,1],'fn':confusion_matrix(y,p,labels=[0,1])[1,0],'tp':confusion_matrix(y,p,labels=[0,1])[1,1]}])
    result.to_csv(REPORTS/'risk_validation.csv',index=False); print(result.to_string(index=False))
if __name__=='__main__': main()
