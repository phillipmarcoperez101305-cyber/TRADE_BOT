"""V2 regression tests on synthetic candles and a simulated terminal."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from bot import Runner, State
from demo import DemoClient, DemoSafetyError, demo_settings, run_demo
from mt5_client import BrokerError
from test_project import CFG, SPEC, FakeAPI, synthetic
from train import save
from v2 import V2Runner
from v2_model import BAR, NAMES, Policy, design, higher, outcomes, signals, windows
from v2_review import choose, evaluate_v2, fit_v2, load_v2, run
from v2_risk import Closed, aggregate, history, restriction

RULE = Policy()
C = replace(CFG, risk_per_trade=0.005, initial_equity=3000.0)
NOW = pd.Timestamp("2026-01-12T15:00:00Z")


def trend(n: int, side: int) -> pd.DataFrame:
    close = 2000 + np.arange(n) * side * 0.10
    return pd.DataFrame(
        {
            "open": close - side * 0.10,
            "high": close + 0.50,
            "low": close - 0.50,
            "close": close,
            "spread": 15,
        },
        index=pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"),
    )


def deal(
    pid: int,
    entry: int,
    side: int,
    net: float = 0.0,
    volume: float = 0.01,
    magic: int = CFG.magic_number,
    stamp: pd.Timestamp = NOW,
):
    return NS(
        symbol="XAUUSDm",
        position_id=pid,
        entry=entry,
        magic=magic,
        type=side,
        volume=volume,
        time_msc=int(stamp.timestamp() * 1000),
        ticket=pid * 100 + entry,
        profit=net,
        swap=0.0,
        commission=0.0,
        fee=0.0,
    )


def terminal():
    api = FakeAPI()
    api.ACCOUNT_TRADE_MODE_DEMO = 0
    api.account.trade_mode = 0
    api.account.balance = api.account.equity = 3000.0
    api.DEAL_TYPE_BUY, api.DEAL_TYPE_SELL = 0, 1
    api.DEAL_ENTRY_IN, api.DEAL_ENTRY_OUT, api.DEAL_ENTRY_INOUT, api.DEAL_ENTRY_OUT_BY = (
        0,
        1,
        2,
        3,
    )
    api.history_deals_get = Mock(return_value=())
    return api


class FeaturesV2(unittest.TestCase):
    def test_closed_boundaries_and_broker_alignment(self):
        bars = trend(2100, 1)
        # 02:00 UTC equals 04:00 at this broker, so 01:45 UTC completes the bucket.
        x = higher(bars.close, 4, "Etc/GMT-2")
        j = 16 * 96 + 7
        self.assertEqual(x.index[j].strftime("%H:%M"), "01:45")
        self.assertNotEqual(x.h4_gap.iat[j], x.h4_gap.iat[j - 1])
        self.assertEqual(x.h4_gap.iat[j], x.h4_gap.iat[j + 15])
        partial = bars.drop(bars.index[j - 3])
        broken = higher(partial.close, 4, "Etc/GMT-2")
        self.assertTrue(np.isnan(broken.loc[x.index[j], "h4_gap"]))
        self.assertTrue(np.isnan(broken.loc[x.index[j + 15], "h4_gap"]))

    def test_future_and_rolling_parity(self):
        bars = synthetic(2900)
        before = design(bars.iloc[:2173], C)
        bars.iloc[2173:, bars.columns.get_loc("high")] += 200
        full = design(bars, C)
        pd.testing.assert_frame_equal(before, full.iloc[:2173])
        live = design(bars.iloc[973:2173], C)
        np.testing.assert_allclose(before[NAMES].iloc[-1], live[NAMES].iloc[-1], atol=1e-10)
        self.assertEqual(live.direction.iat[-1], before.direction.iat[-1])

    def test_rebound_blocks_persistent_sell(self):
        bars = trend(1600, -1)
        bars.iloc[-1, bars.columns.get_loc("close")] += 0.25
        x = design(bars, C).tail(2).copy()
        self.assertEqual(x.h4.iat[-1], -1)
        self.assertEqual(x.h1.iat[-1], -1)
        x["p_buy"], x["p_sell"] = 0.10, 0.90
        self.assertEqual(signals(x, {-1: 0.46}, RULE).tolist(), [-1, 0])
        self.assertEqual(signals(x, {-1: None}, RULE).tolist(), [0, 0])

    def test_no_weak_signals_or_spread_bypass(self):
        frame = design(trend(1300, 1), C).tail(4).copy()
        frame["p_buy"] = [0.59, 0.48, 0.44, 0.80]
        frame["p_sell"] = [0.60, 0.475, 0.10, 0.10]
        frame["spread_ok"] = [1, 1, 1, 0]
        np.testing.assert_array_equal(signals(frame, {1: 0.46}, RULE), np.zeros(4))
        with self.assertRaises(ValueError):
            signals(frame, {1: 1 / 3}, RULE)

    def test_profits_match_single_trade_simulation(self):
        bars = design(synthetic(1400), C).iloc[1200:]
        for side in (1, -1):
            y = outcomes(bars, side, C, SPEC)
            self.assertTrue(y.tail(C.horizon_bars + 1).isna().all())
            for i in range(0, 150, 6):
                sample = bars.iloc[i : i + C.horizon_bars + 2]
                sig = np.zeros(len(sample), int)
                sig[0] = side
                result, _ = run(sample, sig, C, SPEC, RULE)
                self.assertEqual(result.trades, 1)
                self.assertEqual(y.iat[i], int(result.net_return > 0))

    def test_unknown_tail_and_collision(self):
        frame = trend(5, 1)
        frame["atr_14"] = 1.0
        frame.iloc[1, frame.columns.get_loc("high")] += 10
        frame.iloc[1, frame.columns.get_loc("low")] -= 10
        for side in (1, -1):
            self.assertEqual(outcomes(frame, side, replace(C, horizon_bars=2), SPEC).iat[0], 0)

    def test_walk_forward_purges(self):
        folds = windows(50000, C.horizon_bars)
        self.assertEqual(len(folds), 5)
        for i, (fit, cal, val, test) in enumerate(folds):
            for left, right in ((fit, cal), (cal, val), (val, test)):
                self.assertLess(left.stop - 1 + C.horizon_bars + 1, right.start)
            if i:
                self.assertEqual(test.start, folds[i - 1][-1].stop)
        self.assertEqual(folds[-1][-1].stop, folds[-1][-1].start)
        with self.assertRaises(ValueError):
            windows(2000, 16)

    def test_validation_requires_sample_and_positive_stress(self):
        frame = design(trend(1300, 1), C).tail(100).copy()
        frame["p_buy"], frame["p_sell"] = 0.70, 0.20
        with patch("v2_review.run") as simulate:

            def costed(bars, side, cfg, spec, policy):
                return NS(
                    trades=60,
                    profit_factor=1.1,
                    win_rate=0.51,
                    net_return=-0.03 if cfg.slippage_points > 3 else 0.05,
                    max_drawdown=0.05,
                ), None

            simulate.side_effect = costed
            self.assertEqual(choose(frame, C, SPEC, RULE)[0], {1: None, -1: None})
            simulate.side_effect = None
            simulate.return_value = (
                NS(
                    trades=60,
                    profit_factor=1.1,
                    win_rate=0.51,
                    net_return=0.05,
                    max_drawdown=0.05,
                ),
                None,
            )
            self.assertEqual(choose(frame, C, SPEC, RULE)[0], {1: 0.46, -1: None})
            simulate.return_value[0].trades = 5
            self.assertEqual(choose(frame, C, SPEC, RULE)[0], {1: None, -1: None})

    def test_training_and_separate_artifact(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            path = Path(root) / "v2.joblib"
            data = fit_v2(synthetic(5600), C, RULE, SPEC, "XAUUSDm", "demo", "USD")
            self.assertIsNot(data["models"][1], data["models"][-1])
            self.assertEqual(data["walk"].fold.nunique(), 4)
            save(data, path)
            restored = load_v2(C, RULE, path)
            evaluate_v2(restored, C, RULE, Path(root))
            self.assertEqual(len(pd.read_csv(Path(root) / "folds.csv")), 4)
            self.assertEqual(len(pd.read_csv(Path(root) / "comparison.csv")), 5)
            with self.assertRaises(ValueError):
                load_v2(C, replace(RULE, losses=3), path)


class ProtectionV2(unittest.TestCase):
    def test_cooldown_across_midnight_and_reset(self):
        def close(t, x):
            return Closed(22, -1, t - BAR, t, 0.01, x, "stop")

        losses = [close(NOW - pd.Timedelta(hours=1), -10), close(NOW, -10)]
        cfg = replace(C, broker_timezone="Asia/Tokyo")
        self.assertIn("cooldown", restriction(losses, NOW, 2980, cfg, RULE))
        self.assertIn(
            "cooldown", restriction(losses, NOW + pd.Timedelta(minutes=239), 2980, cfg, RULE)
        )
        self.assertFalse(restriction(losses, NOW + pd.Timedelta(hours=4), 2980, cfg, RULE))
        self.assertFalse(restriction(losses + [close(NOW, 4)], NOW, 2984, cfg, RULE))
        self.assertIn("daily net", restriction([close(NOW, -45)], NOW, 2955, cfg, RULE))
        self.assertFalse(
            restriction([close(NOW, -45)], NOW + pd.Timedelta(days=1), 2955, cfg, RULE)
        )

    def test_strategy_tag_uses_opening_deal(self):
        with DemoClient(C, terminal()) as client:
            a, b = deal(5, 0, 0), deal(6, 0, 1)
            a.comment = "xau-v2"
            b.comment = "xau-ml"
            rows = aggregate([a, b, deal(5, 1, 1, 3), deal(6, 1, 0, -5)], client, set())
            self.assertEqual(
                [(t.strategy, t.net) for t in rows], [("V2", 3), ("earlier/other", -5)]
            )

    def test_position_costs_partial_and_foreign(self):
        api = terminal()
        with DemoClient(C, api) as client:
            entry = deal(1, 0, 1, volume=0.02)
            entry.commission = -1.0
            first = deal(1, 1, 0, -3)
            last = deal(1, 1, 0, 1.0, magic=0, stamp=NOW + BAR)
            last.swap = -0.5
            last.fee = -0.1
            raw = [last, entry, first, deal(2, 0, 1, magic=99), deal(2, 1, 0, 111, magic=99)]
            (item,) = aggregate(raw, client, set())
            self.assertEqual(item.side, -1)
            self.assertEqual(item.lots, 0.02)
            self.assertAlmostEqual(item.net, -3.60)
            self.assertEqual(aggregate([entry, first], client, {1}), [])
            with self.assertRaises(BrokerError):
                aggregate([entry, first], client, set())

    def test_no_reentry_after_two_losses_in_replay(self):
        frame = trend(10, -1)
        frame["atr_14"] = 1.0
        frame["high"] += 5
        result, log = run(frame, np.full(len(frame), -1), C, SPEC, RULE)
        self.assertEqual(result.trades, 2)
        self.assertEqual(log.blocked, 7)

    def test_history_and_clock_shift(self):
        api = terminal()
        api.history_deals_get.return_value = [deal(9, 0, 0), deal(9, 1, 1, 8)]
        with DemoClient(replace(C, mt5_timestamp_shift_hours=2), api) as client:
            (trade,) = history(client)
            self.assertEqual(trade.time, NOW - pd.Timedelta(hours=2))
            self.assertEqual(trade.side, 1)

    def setUp(self):
        self.api = terminal()
        self.state = State(":memory:")
        self.addCleanup(self.state.db.close)
        self.client = self.enterContext(DemoClient(C, self.api))
        self.client.cfg = demo_settings(C, 42, False)
        self.data = dict(
            policy=asdict(RULE), thresholds={1: 0.5, -1: 0.5}, cutoff=pd.Timestamp(0, tz="UTC")
        )
        self.runner = V2Runner(self.client, self.data, self.state)

    def test_broker_losses_survive_restart(self):
        now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=4)
        self.api.history_deals_get.return_value = [
            deal(i, e, e, net=-10 * e, stamp=now) for i in (1, 2) for e in (0, 1)
        ]
        self.assertIn("cooldown", self.runner.protection())
        other = V2Runner(self.client, self.data, self.state)
        self.assertIn("cooldown", other.protection())
        with (
            patch("v2.history", side_effect=BrokerError("offline")),
            self.assertRaises(BrokerError),
        ):
            other.eligible(SPEC)

    def test_realized_latch_and_pending_history(self):
        self.runner.on_reconciled({}, NS(order=55))
        self.assertIn("waiting", self.runner.protection())
        self.api.account.balance = 2940
        now = pd.Timestamp.now(tz="UTC")
        self.api.history_deals_get.return_value = [
            deal(55, 0, 0, stamp=now),
            deal(55, 1, 1, -60, stamp=now),
        ]
        self.assertIn("daily net", self.runner.protection())
        self.assertTrue(self.state.locked)
        self.assertIn("latched", self.runner.protection())

    def test_expiry_rejects_v1_position(self):
        with self.assertRaises(DemoSafetyError):
            self.runner.expire([NS(symbol=self.client.symbol, comment="xau-ml")], trend(1200, -1))
        self.api.order_send.assert_not_called()

    def test_end_to_end_demo_new_bar_and_no_duplicate(self):
        for key in ("open", "close", "high", "low", "spread"):
            self.api.bars[key] = trend(len(self.api.bars), 1)[key].to_numpy()
        models = {1: Mock(classes_=np.array([0, 1])), -1: Mock(classes_=np.array([0, 1]))}
        models[1].predict_proba.return_value = np.array([[0.3, 0.7]])
        models[-1].predict_proba.return_value = np.array([[0.8, 0.2]])
        self.data.update(
            models=models, contract=asdict(SPEC), symbol="XAUUSDm", currency="USD", server="demo"
        )
        self.api.bars.close[-1] = np.nan

        def fill(req):
            self.assertEqual(req["comment"], "xau-v2")
            self.api.positions_get.return_value = [
                NS(**req, ticket=55, identifier=55, time=self.api.now)
            ]
            return NS(retcode=10009, order=55, deal=56)

        self.api.order_send.side_effect = fill

        def twice(runner):
            runner.poll()
            runner.poll()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("demo.ROOT", Path(folder)),
            patch.object(Runner, "run", twice),
            patch("bot.time.time", return_value=self.api.now + 3),
            DemoClient(C, self.api) as client,
        ):
            run_demo(client, self.data, start=True, runner_type=V2Runner)
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_called_once()
        self.assertEqual(self.api.order_send.call_args.args[0]["type"], 0)
        models[1].predict_proba.assert_called_once()

    def test_cannot_enable_legacy_test(self):
        with self.assertRaises(DemoSafetyError):
            run_demo(
                self.client, self.data, start=True, execution_test=True, runner_type=V2Runner
            )


if __name__ == "__main__":
    unittest.main()
