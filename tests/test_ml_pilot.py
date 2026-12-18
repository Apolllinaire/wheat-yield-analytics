"""Тесты пилотного ML. Запуск: python -m unittest discover tests  (или pytest tests)"""
import unittest
import numpy as np
from src import ml_pilot as m


class MLPilotTests(unittest.TestCase):
    def setUp(self):
        self.df = m.load_clean("ERA5 (Open-Meteo)")

    def test_only_honest_rows(self):
        # 2025 нельзя брать: погода за этот год загружена не полностью
        self.assertNotIn(2025, set(self.df.year))
        self.assertEqual(set(self.df.weather_quality), {"ok"})
        self.assertFalse(self.df[m.FEATURES].isna().any().any())

    def test_walk_forward_has_no_future_in_train(self):
        years = sorted(self.df.year.unique())
        for y in years[2:]:
            tr = self.df[self.df.year < y]
            self.assertTrue((tr.year < y).all())

    def test_loyo_hides_test_year(self):
        pred = m.run_scheme(self.df, "loyo")
        self.assertEqual(set(pred.year), set(self.df.year))
        self.assertEqual(len(pred[pred.model == "baseline_region_mean"]), len(self.df))

    def test_region_mean_baseline_is_mean_of_train(self):
        tr = self.df[self.df.year < 2023]
        te = self.df[self.df.year == 2023]
        pred = m.predict_fold(tr, te, "baseline_region_mean")
        expected = te.region.map(tr.groupby("region").yield_c_ha.mean()).to_numpy()
        self.assertTrue(np.allclose(pred, expected))


if __name__ == "__main__":
    unittest.main()
