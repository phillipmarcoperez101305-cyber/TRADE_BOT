"""Synthetic, terminal-free regression and safety checks for the V4 demo."""

from __future__ import annotations

import io
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from backtest import Report
from bot import Runner, State
from demo import DemoClient, DemoSafetyError, demo_settings, run_demo
from mt5_client import BrokerError, UncertainExecution
from test_project import SPEC, synthetic
from test_v2 import RULE, C, deal, terminal, trend
from train import save
from v2_model import BAR, NAMES, outcomes
from v2_risk import Closed, aggregate
from v4 import V4Runner, main
from v4_research import (
    COSTS,
    FORMAT,
    fit,
    load_v4,
    months,
    rejection,
    report_rows,
    run,
    signature,
    tagged,
    thresholds,
    validate,
    validation_summary,
    windows,
)
from v4_strategy import broker_quotes, decisions, entries, tighten


def qualified() -> dict:
    report = asdict(Report(41, 0.56, 1.2, 0.03, 0.08, 1.1, 3240))
    name = "Buy trend"
    evidence = []
    for cost in COSTS:
        evidence.extend(
            [
                dict(cost=cost, candidate=name, **report),
                dict(
                    cost=cost,
                    candidate="portfolio",
                    by_setup={name: dict(trades=41, net=240.0, profit_factor=1.2)},
                    **report,
                ),
            ]
        )
    models = {side: Mock(classes_=np.array([0, 1])) for side in (-1, 1)}
    for s in (-1, 1):
        models[s].predict_proba.return_value = np.array([[0.2, 0.8] if s == 1 else [0.8, 0.2]])
    stamp = pd.Timestamp("2020-01-01", tz="UTC")
    return dict(
        format=FORMAT,
        features=NAMES,
        models=models,
        selected=[name],
        reasons=[],
        thresholds={1: RULE.floor, -1: None},
        evidence=evidence,
        policy=asdict(RULE),
        signature=signature(C, RULE),
        symbol="XAUUSDm",
        server="demo",
        currency="USD",
        login=42,
        contract=asdict(SPEC),
        validation_end=stamp,
        test_start=stamp + BAR,
        cutoff=stamp + 2 * BAR,
    )


class Research(unittest.TestCase):
    def test_purged_windows(self):
        spans = windows(50000, 16)
        for idx, (train, cal, val, test) in enumerate(spans):
            for left, right in ((train, cal), (cal, val), (val, test)):
                self.assertEqual(right.start - left.stop, 17)
            if idx:
                self.assertEqual(spans[idx - 1][-1].stop, test.start)
        self.assertEqual(spans[-1][-1].stop, 50000)
        with self.assertRaises(ValueError):
            windows(2000, 16)

    def test_spreads_and_features_are_causal(self):
        bars = synthetic(3000)
        frame = broker_quotes(entries(bars, C), C, SPEC)
        bars.iloc[2400:] += 100
        altered = broker_quotes(entries(bars, C), C, SPEC)
        pd.testing.assert_frame_equal(frame.iloc[:2400], altered.iloc[:2400])
        self.assertEqual(frame.cost_points.iat[2400], altered.cost_points.iat[2400])
        self.assertGreaterEqual(frame.cost_points.iat[2400], bars.spread.iat[2399])
        costly = broker_quotes(bars, C, SPEC, True)
        self.assertGreater(costly.cost_points.iat[2400], frame.cost_points.iat[2400])

    def test_regime_side_and_setup(self):
        for side, name, regime in ((1, "Buy", "bullish"), (-1, "Sell", "bearish")):
            bars = trend(1800, side)
            x = entries(bars, C).tail(1).assign(p_buy=0.5 + side * 0.2, p_sell=0.5 - side * 0.2)
            self.assertEqual(x.regime.iat[0], regime)
            self.assertEqual(decisions(x, [name + " trend"], RULE)[0], side)
            self.assertEqual(decisions(x, [], RULE)[0], 0)
            bars.loc[bars.index[-2], "low" if side == 1 else "high"] -= side * 2
            for k in ("close", "high", "low", "open"):
                bars.loc[bars.index[-1], k] += side * 1
            self.assertEqual(entries(bars, C).setup.iat[-1], "pullback")
        flat = trend(1800, 1).assign(open=100.0, high=101.0, low=99.0, close=100.0)
        self.assertEqual(entries(flat, C).regime.iat[-1], "sideways")
        self.assertEqual(entries(flat, C).direction.iat[-1], 0)

    def test_tighten_monotonic_both_directions(self):
        for side in (-1, 1):
            stop = 100 - side * 1.5
            self.assertEqual(
                tighten(side, 100, stop, 100 + side * 0.9, 1, 100 + side, SPEC, C), stop
            )
            be = tighten(side, 100, stop, 100 + side, 1, 100 + side, SPEC, C)
            self.assertAlmostEqual(be, 100 + 0.03 * side)
            trail = tighten(side, 100, be, 100 + side * 1.8, 1, 100 + side * 1.8, SPEC, C)
            self.assertAlmostEqual(trail, 100 + 0.55 * side)
            self.assertEqual(tighten(side, 100, trail, 100 + side, 1, 100 + side, SPEC, C), trail)
            self.assertEqual(tighten(side, 100, stop, 100 + side * 1.8, 1, 100, SPEC, C), stop)

    def test_later_stop_never_on_prior_bar_and_gap_before_trailing(self):
        x = trend(22, 1).assign(
            open=100.0, close=100.0, high=100.2, low=99.8, spread=10.0, atr_14=1.0
        )
        x.loc[x.index[1], ["close", "high"]] = [101.8, 101.9]
        x.loc[x.index[2], ["open", "high", "low"]] = [101.8, 101.9, 99.9]
        orders = np.zeros(len(x))
        orders[0] = 1
        for gap in (False, True):
            if gap:
                x.loc[x.index[2], ["open", "low"]] = [97.0, 96.0]
            quoted = broker_quotes(x, C, SPEC)
            t = run(quoted, orders, C, RULE, SPEC)[1].closed_trades[0]
            self.assertEqual(t.net > 0, not gap)
            self.assertEqual(t.reason, "gap stop" if gap else "stop")
            label = outcomes(quoted, 1, C, SPEC, adjust=tighten).iat[0]
            self.assertEqual(label, float(t.net > 0))

    def test_labels_and_individual_replays(self):
        quoted = broker_quotes(synthetic(300).assign(atr_14=1.6), C, SPEC)
        for s in (1, -1):
            y = outcomes(quoted, s, C, SPEC, adjust=tighten)
            self.assertTrue(y.tail(C.horizon_bars + 1).isna().all())
            for i in range(10, 250, 11):
                single = quoted.iloc[i : i + 20]
                orders = np.zeros(len(single))
                orders[0] = s
                t = run(single, orders, C, RULE, SPEC)[1].closed_trades[0]
                self.assertEqual(float(t.net > 0), y.iat[i])

    def test_months_use_broker_exit(self):
        stamp = pd.Timestamp("2025-12-31T22:45Z")
        t = Closed(2, 1, stamp - BAR, stamp, 0.01, 6, "target")
        summary = months([t], "Etc/GMT-2")
        self.assertEqual(summary.month.iat[0], "2026-01")
        self.assertEqual(summary.iloc[1].net, 6)
        self.assertEqual(summary.iloc[2].trades, 0)

    def test_negative_replay_veto_and_missing_evidence(self):
        data = qualified()
        self.assertFalse(validate(data, C, RULE))
        data["evidence"][-1].update(net_return=-0.0813, profit_factor=0.777)
        self.assertTrue(rejection(data["selected"], data["evidence"], RULE))
        with self.assertRaises(ValueError):
            validate(data, C, RULE)
        with self.assertRaises(ValueError):
            rejection(data["selected"], data["evidence"][:-1], RULE)
        data = qualified()
        data["evidence"][-1]["by_setup"]["Buy trend"]["net"] = -5
        self.assertTrue(rejection(data["selected"], data["evidence"], RULE))

    def test_export_mixed_empty_folds_without_pandas_warnings(self):
        stamp = pd.Timestamp("2025-01-02", tz="UTC")
        frame = pd.DataFrame(dict(regime=["bullish"], setup=["pullback"]), index=[stamp])
        item = Closed(1, 1, stamp + BAR, stamp + BAR * 2, 0.01, -2, "stop")
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            for make in (
                lambda trades: tagged(frame, trades),
                lambda trades: months(trades, "UTC"),
            ):
                full, empty = make([item]), make([])
                joined = report_rows(
                    [full.assign(fold=1), empty.assign(fold=2), empty.assign(fold=3)]
                )
                pd.testing.assert_frame_equal(joined, full.assign(fold=1))
                pd.testing.assert_frame_equal(report_rows([empty, empty]), empty)

    def test_older_validation_report_with_missing_or_stale_csv(self):
        data = qualified()
        rows = [
            dict(r, signals=77, stage="validation", fold=3)
            for r in data["evidence"]
            if r["candidate"] != "portfolio"
        ]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            self.assertNotIn("77 signals", validation_summary(data, folder)[1])
            pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
            self.assertIn("77 signals", validation_summary(data, folder)[1])
            rows[-1]["trades"] = 777
            pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
            self.assertNotIn("77 signals", validation_summary(data, folder)[1])

    def test_validation_explains_failures_without_arming(self):
        data = qualified()
        data["evidence"][0].update(trades=0, signals=0)
        self.assertIn("no signals", validation_summary(data)[1])
        data["evidence"][0].update(signals=60)
        self.assertIn("signals but no fills", validation_summary(data)[1])
        data["evidence"][0].update(trades=15, profit_factor=0.7, net_return=-0.1)
        reason = validation_summary(data)[1]
        self.assertIn("need 30 trades", reason)
        self.assertIn("return must be positive", reason)
        self.assertIn("PF must exceed 1", reason)
        with self.assertRaises(ValueError):
            validate(data, C, RULE)

    def test_train_round_trip_and_reports(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            folder = Path(root)
            data = fit(synthetic(10000), C, RULE, SPEC, "XAUUSDm", "demo", "USD", 42, folder)
            path = folder / "test.joblib"
            save(data, path)
            loaded = load_v4(C, RULE, path)
            self.assertEqual(loaded["reasons"], data["reasons"])
            with self.assertRaises(ValueError):
                load_v4(replace(C, max_spread_points=44), RULE, path)
            results = pd.read_csv(folder / "results.csv")
            self.assertEqual(len(results[results.stage == "test"]), 6)
            for name in ("signals", "breakdown", "monthly", "trades", "equity"):
                self.assertTrue((folder / f"{name}.csv").exists())


class Execution(unittest.TestCase):
    def setUp(self):
        self.api = terminal()
        self.api.TRADE_ACTION_SLTP = 6
        self.api.info.trade_freeze_level = 0
        self.data = qualified()
        self.client = self.enterContext(DemoClient(C, self.api))
        self.client.cfg = demo_settings(C, 42, False)
        self.state = State(":memory:")
        self.addCleanup(self.state.db.close)
        self.runner = V4Runner(self.client, self.data, self.state)
        self.enterContext(patch("bot.time.time", return_value=self.api.now + 1))
        self.runner.rollover = pd.Timestamp(self.api.now, unit="s", tz="UTC")
        self.pos = NS(
            symbol="XAUUSDm",
            ticket=3,
            identifier=3,
            magic=C.magic_number,
            comment="xau-v4",
            type=0,
            volume=0.01,
            price_open=1998.0,
            sl=1996.0,
            tp=2002.0,
            time=self.api.now - 900,
        )
        self.api.positions_get.return_value = [self.pos]

    def test_verified_stop_and_tp(self):
        def modify(payload):
            self.assertEqual(payload["action"], 6)
            self.assertEqual(payload["tp"], 2002.0)
            self.assertNotIn("type_filling", payload)
            self.api.positions_get.return_value = [NS(**{**vars(self.pos), "sl": payload["sl"]})]
            return NS(retcode=10009)

        self.api.order_send.side_effect = modify
        self.runner.adjust(self.pos, 1999.8, 1.0)
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_called_once()
        self.assertFalse(self.state.pending)

    def test_unknown_stop_and_no_resend(self):
        self.api.order_send.return_value = None
        with self.assertRaises(UncertainExecution):
            self.runner.adjust(self.pos, 1999.8, 1.0)
        self.assertTrue(self.state.pending)
        with self.assertRaises(UncertainExecution):
            self.runner.poll()
        self.api.order_send.assert_called_once()

    def test_foreign_or_changed_or_frozen_stop_rejected(self):
        self.pos.comment = "xau-v3"
        with self.assertRaises(DemoSafetyError):
            self.runner.adjust(self.pos, 1999.8, 1.0)
        self.pos.comment = "xau-v4"
        self.api.info.trade_freeze_level = 300
        with self.assertRaises(BrokerError):
            self.runner.adjust(self.pos, 1999.8, 1.0)
        self.api.info.trade_freeze_level = 0
        self.api.positions_get.return_value = [NS(**{**vars(self.pos), "sl": 1997.0})]
        with self.assertRaises(BrokerError):
            self.runner.adjust(self.pos, 1999.8, 1.0)
        self.api.order_send.assert_not_called()
        self.assertFalse(self.state.pending)

    def test_paper_stop_and_account_switch(self):
        self.client.cfg = C
        V4Runner(self.client, self.data, self.state).adjust(self.pos, 1999.8, 1.0)
        self.api.order_send.assert_not_called()
        self.api.account.trade_mode = 2
        with self.assertRaises(DemoSafetyError):
            self.client.call("account_info")

    def test_loss_cooldown_across_versions(self):
        self.api.positions_get.return_value = []
        now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=2)
        items = [deal(i, j, j, -10 * j, stamp=now) for i in (1, 2) for j in (0, 1)]
        items[0].comment = "xau-v4"
        self.api.history_deals_get.return_value = items
        self.assertEqual(aggregate(items, self.client, set())[0].strategy, "V4")
        self.assertFalse(self.runner.eligible(SPEC))
        self.api.order_send.assert_not_called()

    def test_run_blocks_before_launch_after_failed_test(self):
        self.data["evidence"][-1]["net_return"] = -0.05
        reasons = rejection(self.data["selected"], self.data["evidence"], RULE)
        self.data.update(
            reasons=reasons, thresholds=thresholds(self.data["selected"], reasons, RULE)
        )
        with (
            patch("sys.argv", ["v4.py", "run"]),
            patch("v4.ROOT"),
            patch("v4.logging.basicConfig"),
            patch("v4.RotatingFileHandler"),
            patch("v4.settings", return_value=C),
            patch("v4.Policy.load", return_value=RULE),
            patch("v4.train", return_value=self.data),
            patch("v4.launch_model") as launch,
            redirect_stdout(io.StringIO()),
            self.assertRaises(DemoSafetyError),
        ):
            main()
        launch.assert_not_called()

    def test_approved_model_sends_once_on_next_candle(self):
        api = self.api
        api.positions_get.return_value = []
        self.client.cfg = C
        for k in ("open", "high", "low", "close", "spread"):
            api.bars[k] = trend(len(api.bars), 1)[k].to_numpy()
        api.bars.close[-1] = np.nan

        def fill(payload):
            self.assertEqual(payload["comment"], "xau-v4")
            api.positions_get.return_value = [
                NS(**payload, ticket=55, identifier=55, time=api.now)
            ]
            return NS(retcode=10009, order=55, deal=56)

        api.order_send.side_effect = fill

        def ticks(runner):
            runner.poll()
            runner.poll()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("demo.ROOT", Path(folder)),
            patch.object(Runner, "run", ticks),
        ):
            run_demo(self.client, self.data, start=True, runner_type=V4Runner)
        api.order_check.assert_called_once()
        api.order_send.assert_called_once()
        self.data["models"][1].predict_proba.assert_called_once()


if __name__ == "__main__":
    unittest.main()
