import numpy as np
import pandas as pd

def gtk_selianinov(tmean, precip, threshold=10.0):
    """ГТК = сумма осадков за окно / (0.1 * сумма Tmean для дней Tmean > 10°C)."""
    t = pd.to_numeric(pd.Series(tmean), errors='coerce')
    p = pd.to_numeric(pd.Series(precip), errors='coerce')
    active = t > threshold
    denom = 0.1 * t[active].sum(min_count=1)
    if pd.isna(denom) or denom <= 0: return np.nan
    return float(p.sum(min_count=1) / denom)

def gtk_class(x):
    if pd.isna(x): return 'нет данных'
    if x < .5: return 'сильная засуха'
    if x < .7: return 'засуха'
    if x < 1.0: return 'недостаточное увлажнение'
    if x < 1.3: return 'достаточное увлажнение'
    return 'избыточное увлажнение'
