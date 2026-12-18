"""Гидротермический коэффициент Селянинова (ГТК).

Формула из рабочего документа:
    ГТК = сумма осадков за период / (0,1 × сумма Tmean за дни с Tmean > +10 °C)
Осадки берутся за весь период, температуры — только по дням выше порога.
"""
from __future__ import annotations

import pandas as pd


def gtk_selianinov(
    tmean: pd.Series,
    precip: pd.Series,
    warm_threshold: float = 10.0,
    precip_warm_days_only: bool = False,
) -> float:
    """Считает ГТК по выровненным рядам среднесуточной температуры и осадков.

    Пропуски температуры исключаются из суммы активных температур, пропуски
    осадков — из суммы осадков. Если активных температур нет, возвращается NaN:
    делить на ноль нельзя, а подставлять ноль было бы искажением.
    """
    temperature = pd.to_numeric(pd.Series(tmean), errors="coerce")
    rain = pd.to_numeric(pd.Series(precip), errors="coerce")
    active = temperature > warm_threshold
    warm_sum = float(temperature[active].sum())
    if warm_sum <= 0 or pd.isna(warm_sum):
        return float("nan")
    if precip_warm_days_only:
        total_precip = float(rain[active].sum())
    else:
        total_precip = float(rain.sum())
    return total_precip / (0.1 * warm_sum)


def _self_test() -> None:
    """Ручная проверка на калькуляторе: 8 мм / (0,1 × 27 °C) = 2,963."""
    tmean = pd.Series([12.0, 8.0, 15.0])
    precip = pd.Series([5.0, 3.0, 0.0])
    value = gtk_selianinov(tmean, precip)
    expected = 8.0 / 2.7
    assert abs(value - expected) < 1e-9, (value, expected)
    assert pd.isna(gtk_selianinov(pd.Series([5.0, 9.0]), pd.Series([1.0, 1.0])))


if __name__ == "__main__":
    _self_test()
    print("Проверка ГТК пройдена: 8 мм / (0,1 × 27 °C) =", gtk_selianinov(
        pd.Series([12.0, 8.0, 15.0]), pd.Series([5.0, 3.0, 0.0])
    ))
