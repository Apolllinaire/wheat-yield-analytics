import pandas as pd
from src.features.gtk import gtk_selianinov, gtk_class

def test_gtk_hand_calculation():
    assert abs(gtk_selianinov(pd.Series([12,8,15]),pd.Series([5,3,0]))-(8/2.7))<1e-9

def test_gtk_missing_active_temperature():
    assert pd.isna(gtk_selianinov(pd.Series([5,9]),pd.Series([1,1])))

def test_gtk_thresholds():
    assert gtk_class(.49)=='сильная засуха'
    assert gtk_class(.6)=='засуха'
    assert gtk_class(.8)=='недостаточное увлажнение'
    assert gtk_class(1.1)=='достаточное увлажнение'
    assert gtk_class(1.4)=='избыточное увлажнение'
