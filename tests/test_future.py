"""Тесты прогноза на будущие годы и аналитического модуля. Запуск: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import analytics as A
from src import forecast as F
from src import future


class FutureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = future.build(years=[2026, 2028])
        cls.summ, cls.scen, cls.trends = cls.data

    def test_every_region_year_source_has_forecast(self):
        self.assertEqual(len(self.summ), 6 * 2 * 2)
        self.assertEqual(set(self.summ.source), set(F.SOURCES))

    def test_quantiles_ordered_and_range(self):
        s = self.summ
        self.assertTrue((s.p10 <= s.p50).all() and (s.p50 <= s.p90).all())
        self.assertTrue(((s.low < s.p50) & (s.p50 < s.high)).all())
        self.assertTrue(s.p50.between(10, 90).all())

    def test_probabilities_in_01(self):
        for c in ["prob_below_norm", "prob_drought", "prob_severe_drought", "prob_frost", "prob_heat"]:
            self.assertTrue(self.summ[c].between(0, 1).all(), c)

    def test_scenarios_are_physically_valid(self):
        sc = self.scen
        self.assertTrue((sc.precip_may_jun <= sc.precip_oct_jun + 1e-9).all())
        self.assertTrue((sc.intense_frost_days <= sc.frost_days).all())
        self.assertTrue((sc.gtk > 0).all())
        for k, (lo, hi) in F.HARD_LIMITS.items():
            self.assertTrue(sc[k].between(lo, hi).all(), k)

    def test_no_trend_reproduces_history(self):
        h = future.load_history()
        h = h[(h.region == "Ростовская область") & (h.weather_source == "ERA5 (Open-Meteo)")]
        sc = future.make_scenarios(h, 2030, use_trend=False)
        self.assertAlmostEqual(sc.gtk.sum(), np.clip(h.gtk, 0.05, 6).sum(), places=6)

    def test_trend_changes_with_year_only_through_trend(self):
        h = future.load_history()
        h = h[(h.region == "Ростовская область") & (h.weather_source == "ERA5 (Open-Meteo)")]
        a = future.make_scenarios(h, 2026).tmean_season.mean()
        b = future.make_scenarios(h, 2030).tmean_season.mean()
        slope = future.fit_trends(h).set_index("feature").loc["tmean_season", "slope_per_year"]
        self.assertAlmostEqual(b - a, slope * 4, places=6)

    def test_forecast_equals_norm_plus_model_anomaly(self):
        r = self.scen[(self.scen.region == "Ростовская область") & (self.scen.year == 2026) & (self.scen.source == "ERA5 (Open-Meteo)")]
        base = float(self.summ[(self.summ.region == "Ростовская область") & (self.summ.source == "ERA5 (Open-Meteo)")].base_yield.iloc[0])
        self.assertTrue(np.allclose(r.pred, base + r.anomaly))


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = future.build(years=[2026, 2027])

    def report(self, year=2027, region="Волгоградская область"):
        return A.build_report(year, region, self.data)

    def test_four_types_present(self):
        r = self.report()
        self.assertEqual(len(r.table), 6)                 # что ожидается
        self.assertFalse(r.drivers.empty)                 # почему
        self.assertEqual(r.dynamics.year.nunique(), 2)    # как меняется
        self.assertTrue(r.recs)                           # что делать

    def test_high_risk_region_gets_alert(self):
        r = self.report(region=None)
        hi = r.table[r.table.risk_level == "высокий"].region.tolist()
        self.assertIn("Волгоградская область", hi)
        self.assertTrue(any(l == "danger" and "Волгоградская" in t for l, t in r.alerts))

    def test_risk_level_rules(self):
        base = dict(prob_drought=0.0, shortfall=0.0)
        self.assertEqual(A._risk_level(pd.Series(base)), "обычный")
        self.assertEqual(A._risk_level(pd.Series(dict(base, prob_drought=0.3))), "повышенный")
        self.assertEqual(A._risk_level(pd.Series(dict(base, shortfall=0.1))), "высокий")

    def test_checks_have_threshold_and_action_in_three_layers(self):
        r = self.report()
        self.assertEqual({c.layer for c in r.checks}, {"Процесс", "Данные", "Модель"})
        for c in r.checks:
            self.assertTrue(c.threshold and c.action)

    def test_pilot_never_fully_green(self):
        self.assertNotEqual(A.overall_status(self.report().checks), "ok")

    def test_far_horizon_is_flagged(self):
        d = future.build(years=[2030])
        r = A.build_report(2030, None, d)
        c = [c for c in r.checks if c.name == "Горизонт прогноза"][0]
        self.assertEqual(c.status, "warn")

    def test_nasa_model_flagged_as_not_beating_naive(self):
        c = [c for c in self.report().checks if c.name.startswith("Бьёт ли наивный") and "NASA" in c.name][0]
        self.assertEqual(c.status, "warn")

    def test_log_roundtrip(self):
        r = self.report()
        row = r.table[r.table.region == "Волгоградская область"].iloc[0]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.csv"
            A.log_forecast(row, p)
            A.set_fact(0, 27.5, p)
            log = pd.read_csv(p)
            self.assertEqual(len(log), 1)
            self.assertAlmostEqual(log.fact_yield.iloc[0], 27.5)


if __name__ == "__main__":
    unittest.main()


class MeasuresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = future.build(years=[2027])
        cls.tab = A.build_report(2027, None, cls.data).table.set_index("region")

    def plan(self, region):
        from src import measures as M
        return M.build_plan(self.tab.loc[region])

    def test_high_risk_region_gets_drought_plan_with_urgent_priority(self):
        plan, risks = self.plan("Волгоградская область")
        self.assertIn("drought", [c for c, _ in risks])
        self.assertTrue(plan["Риск"].eq("Засуха").any())
        self.assertTrue((plan[plan["Риск"] != "Базовые меры"]["Приоритет"] == "срочно").all())

    def test_baseline_measures_always_present_and_no_duplicates(self):
        plan, _ = self.plan("Белгородская область")
        self.assertTrue(plan["Риск"].eq("Базовые меры").any())
        self.assertEqual(len(plan), plan["Что сделать"].nunique())

    def test_plan_sorted_by_season_and_has_all_columns(self):
        from src import measures as M
        plan, _ = self.plan("Волгоградская область")
        self.assertEqual(list(plan.columns), ["Риск", "Когда", "Что сделать", "Зачем", "Кто", "Приоритет"])
        idx = plan["Когда"].map({w: i for i, w in enumerate(M.WHEN_ORDER)})
        self.assertTrue(idx.is_monotonic_increasing)

    def test_low_risk_region_has_no_active_triggers_for_drought(self):
        _, risks = self.plan("Белгородская область")
        self.assertNotIn("drought", [c for c, _ in risks])


class DashboardToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = future.build(years=[2027])
        cls.tab = A.build_report(2027, None, data).table

    def test_traffic_light_shape_and_order(self):
        z, text, regs, cols = A.traffic_light(self.tab)
        self.assertEqual(len(z), 6)
        self.assertEqual(len(z[0]), len(cols))
        self.assertEqual(regs[0], "Волгоградская область")          # самый рискованный сверху
        self.assertTrue(all(0 <= v <= 1 for row in z for v in row))
        self.assertTrue(text[0][-1] in ("высокий", "повышенный", "обычный"))

    def test_shortfall_color_thresholds(self):
        self.assertLess(A._shortfall_z(0.04), 0.3)
        self.assertTrue(0.3 <= A._shortfall_z(0.07) < 0.5)
        self.assertGreaterEqual(A._shortfall_z(0.10), 0.5)

    def test_revenue_arithmetic(self):
        row = self.tab.iloc[0]
        r = A.revenue_scenarios(row, 100.0, 10000.0)
        norm = r.iloc[0]
        self.assertAlmostEqual(norm["Валовой сбор, т"], row.base_yield * 100 / 10)
        self.assertAlmostEqual(norm["Выручка, ₽"], row.base_yield * 100 / 10 * 10000)
        self.assertAlmostEqual(r["Разница к норме, ₽"].iloc[0], 0.0)
        self.assertTrue((r["Выручка, ₽"].iloc[1] <= r["Выручка, ₽"].iloc[3]))   # нижняя граница ≤ верхней

    def test_revenue_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            A.revenue_scenarios(self.tab.iloc[0], 0, 100)
        with self.assertRaises(ValueError):
            A.revenue_scenarios(self.tab.iloc[0], 10, -5)

    def test_checklist_roundtrip_keeps_other_regions(self):
        from src import measures as M
        v = self.tab[self.tab.region == "Волгоградская область"].iloc[0]
        b = self.tab[self.tab.region == "Белгородская область"].iloc[0]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.csv"
            for row in (v, b):
                plan, _ = M.build_plan(row)
                w = A.merge_checklist(plan, row.region, 2027, p)
                w.loc[0, "Сделано"] = True
                w.loc[1, "Срок"] = pd.Timestamp("2027-03-15").date()
                A.save_checklist(w, row.region, 2027, p)
            plan, _ = M.build_plan(v)
            back = A.merge_checklist(plan, v.region, 2027, p)
            self.assertTrue(back.loc[0, "Сделано"])
            self.assertEqual(str(back.loc[1, "Срок"]), "2027-03-15")
            self.assertEqual(int(back["Сделано"].sum()), 1)
            self.assertEqual(read := len(A.read_checklist(p).region.unique()), 2)
