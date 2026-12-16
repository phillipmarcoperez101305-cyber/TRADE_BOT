"""Tests for time ordering, sample size, trend gates and research-only execution."""

import math
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from backtest import Report
from features import build_features
from test_project import CFG, SPEC, synthetic
from winrate import BASE, Rule, forward_frame, ranking, select, split


class WinRateTests(unittest.TestCase):
    def test_small_or_unprofitable_sample_cannot_win(self):
        report = Report(100, 0.75, 1.5, 0.08, 0.03, 1.0, 10300.0)
        for other in (
            replace(report, trades=12, win_rate=1.0),
            replace(report, net_return=-0.1),
            replace(report, profit_factor=0.99),
            replace(report, trades=0),
        ):
            self.assertEqual(ranking(other), -math.inf)
        self.assertTrue(0 < ranking(report) < 0.75)

    def test_direction_and_strength(self):
        frame = pd.DataFrame({"ema20_50": [1, -1, 1, -1, 1], "ema50_200": [1, -1, 1, 1, 1]})
        result = Rule(0.4, True).apply(
            frame, np.array([1, -1, -1, -1, 1]), np.array([0.4, 0.42, 0.5, 0.6, 0.39])
        )
        np.testing.assert_array_equal(result, [1, -1, 0, 0, 0])

    def test_selection_never_sees_later_window(self):
        bars = synthetic(3500)
        frame = bars.join(build_features(bars, CFG)).iloc[1199:]
        early, later = split(frame, 16)
        self.assertEqual(len(frame) - len(early) - len(later), 16)
        fake = Mock(classes_=np.array([-1, 0, 1]))
        fake.predict_proba.return_value = np.tile([0.4, 0.3, 0.3], (len(early), 1))
        report = Report(130, 0.5, 1.10, 0.08, 0.03, 1.0, 10300.0)
        best = replace(report, win_rate=0.60)
        with patch("winrate.simulate", side_effect=[report, best] + [report] * 16) as sim:
            rule, _ = select(early, fake, replace(CFG, min_probability=1 / 3), SPEC)
            self.assertEqual(rule, Rule(0.36, False))
            self.assertTrue(
                all(call.args[0].index.max() < later.index.min() for call in sim.call_args_list)
            )
        with patch("winrate.simulate", return_value=replace(report, trades=1)):
            rule, _ = select(early, fake, replace(CFG, min_probability=1 / 3), SPEC)
            self.assertEqual(rule, BASE)

    def test_forward_window_uses_only_new_candles(self):
        bars = synthetic(2000)
        recent = forward_frame(bars, bars.index[1499], CFG)
        self.assertTrue(recent.index.equals(bars.index[1500:]))
        self.assertFalse(recent.isna().any().any())
        with self.assertRaises(ValueError):
            forward_frame(bars, bars.index[-1], CFG)
        with self.assertRaises(ValueError):
            forward_frame(bars, bars.index[1], CFG)
        with self.assertRaises(ValueError):
            forward_frame(bars, bars.index[0] - pd.Timedelta(days=1), CFG)


if __name__ == "__main__":
    unittest.main()
