"""Offline broker retest regression checks. All price data and API objects are fabricated."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from unittest.mock import Mock, patch

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from test_project import SPEC, synthetic
from test_v2 import RULE, C
from v2_model import NAMES, design, probabilities
from v3_broker import funnel, periods, retest, verify


class Retest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = synthetic(14000)
        index = cls.bars.index
        sample = design(cls.bars.iloc[:2000], C).dropna()
        model = LogisticRegression(max_iter=200).fit(
            sample[NAMES], (sample.ret_1 > 0).astype(int)
        )
        cls.data = dict(
            broker=cls.bars.iloc[12000:],
            refit={"fit": (index[0], index[1999]), "calibration": (index[2020], index[3000])},
            models={side: CalibratedClassifierCV(FrozenEstimator(model)) for side in (-1, 1)},
            initial_equity=3000.0,
            contract=asdict(SPEC),
        )

    def test_diagnosis_and_last_bar(self):
        frame = pd.DataFrame(
            dict(
                ready=True,
                direction=[1, 1, 1, 1, 1],
                spread_ok=[1, 0, 1, 1, 1],
                p_buy=[0.8, 0.8, 0.41, 0.49, 0.9],
                p_sell=[0.2, 0.1, 0.3, 0.489, 0.1],
            )
        )
        with redirect_stdout(io.StringIO()):
            row = funnel(frame, RULE, "test")[0]
        self.assertEqual(
            [row[k] for k in ("ready", "trend", "spread", "score", "edge")], [4, 4, 3, 2, 1]
        )

    def test_partition(self):
        cal, val = periods(self.data, self.bars, C)
        self.assertEqual(cal.index[0], self.bars.index[2020])
        self.assertLess(cal.index[-1], val.index[0])
        self.assertEqual(val.index[-1], self.bars.index[12000 - C.horizon_bars - 2])
        with self.assertRaises(ValueError):
            periods(self.data, self.bars.tail(3800), C)

    def test_future_prices_do_not_change_calibration(self):
        other = self.bars.copy()
        other.iloc[12000:] += 500
        with redirect_stdout(io.StringIO()):
            first, _ = retest(self.data, self.bars, C, RULE)
            second, _ = retest(dict(self.data, broker=other.iloc[12000:]), other, C, RULE)
        self.assertEqual(first["thresholds"], second["thresholds"])
        _, valid = periods(self.data, self.bars, C)
        pd.testing.assert_frame_equal(
            probabilities(valid, first["models"]), probabilities(valid, second["models"])
        )

    def test_qualified_and_rejected(self):
        cal, val = periods(self.data, self.bars, C)
        selected = dict(
            direction="Buy",
            selected=True,
            eligible=True,
            cutoff=0.46,
            trades=31,
            stress_trades=30,
            net_return=0.02,
            stress_return=0.01,
            profit_factor=1.1,
        )
        result = dict(
            source="a",
            start=cal.index[0],
            cal_end=cal.index[-1],
            val_start=val.index[0],
            end=val.index[-1],
            selection=[selected],
            thresholds={1: 0.46, -1: None},
        )
        verify(self.data, result, "a", RULE)
        with self.assertRaises(ValueError):
            verify(self.data, result, "b", RULE)
        for field, value in [
            ("stress_trades", 29),
            ("net_return", 0),
            ("profit_factor", 0.9),
            ("selected", False),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(self.data, dict(result, selection=[{**selected, field: value}]), "a", RULE)

    def test_retest_never_launches_runner(self):
        from v3_broker import main

        ctx = Mock()
        ctx.__enter__ = Mock(return_value=ctx)
        ctx.__exit__ = Mock(return_value=False)
        ctx.history.return_value = self.bars
        with (
            patch("sys.argv", ["v3_broker.py", "retest"]),
            patch("v3_broker.DemoClient", return_value=ctx),
            patch("v3_broker.fingerprint", return_value="a"),
            patch("v3_broker.load_v3", return_value=self.data),
            patch("v3_broker.settings", return_value=C),
            patch("v3_broker.Policy.load", return_value=RULE),
            patch("v3_broker.verify_model"),
            patch("v3_broker.diagnose", return_value=[]),
            patch("v3_broker.replay", return_value=[]),
            patch("v3_broker.export"),
            patch("v3_broker.save") as saved,
            patch("v3_broker.launch_model") as start,
            patch("v3_broker.RotatingFileHandler"),
            patch("v3_broker.logging.basicConfig"),
            patch("v3_broker.ROOT"),
            redirect_stdout(io.StringIO()),
        ):
            main()
            saved.assert_called_once()
            start.assert_not_called()
            ctx.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
