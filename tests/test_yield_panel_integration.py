import pandas as pd
from src.build_master import load_yield

def test_regional_panel_is_loaded_into_yield_table():
    y = load_yield()
    assert y.region.nunique() == 26
    assert set([2023, 2024, 2025]).issubset(set(y.year))
    panel = y[y.year.isin([2023, 2024, 2025])]
    assert panel.groupby('year').region.nunique().to_dict() == {2023: 26, 2024: 26, 2025: 26}
    assert not y.duplicated(['region_id', 'year']).any()

def test_winter_wheat_units_and_scope_are_consistent():
    y = load_yield()
    assert y.crop.astype(str).str.contains('озим', case=False).all()
    assert y.unit.astype(str).str.contains('ц/га|ц / га', case=False, regex=True).all()
    assert y.scope.astype(str).str.contains('всех категорий', case=False).all()
