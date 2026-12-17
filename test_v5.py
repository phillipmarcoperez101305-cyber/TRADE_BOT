"""Terminal-free checks for V5 signal timing, test vetoes and persistent virtual trades."""

from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest import Report
from bot import Runner, State
from demo import DemoClient, DemoSafetyError, demo_settings, run_demo
from test_project import SPEC, FakeAPI, synthetic
from test_v2 import RULE, C, deal, terminal, trend
from test_v4 import qualified
from train import save
from v2_model import BAR
from v2_risk import aggregate
from v4_research import COSTS
from v5 import ForwardRunner, V5Runner, dispatch
from v5_paper import Monitor, ledger, summarize
from v5_research import FORMAT, fit, funnel, load_v5, selection, validate, verdict
from v5_strategy import FEATURES, KEYS, decisions, entries, levels, session_flags


def fixture(blocked: bool = False) -> dict:
    data = qualified()
    key = "Buy breakout"
    rows = []
    for cost in COSTS:
        for candidate in KEYS:
            r = Report(41, 0.56, 1.2, 0.03, 0.08, 1.1, 3240)
            if candidate != key:
                r = replace(r, profit_factor=0.9, net_return=-0.03, final_equity=2910)
            rows.append(dict(candidate=candidate, cost=cost, signals=60, **asdict(r)))
        pf = 0.9 if blocked and cost == "stress" else 1.2
        net = -90 if pf < 1 else 240
        rows.append(
            dict(
                candidate="portfolio",
                cost=cost,
                signals=60,
                by_setup={key: dict(trades=41, net=net, profit_factor=pf)},
                **asdict(Report(41, 0.56, pf, 0.03, net / 3000, 1.1, 3000 + net)),
            )
        )
    reasons, thresholds = verdict([key], rows, RULE)
    data.update(
        format=FORMAT,
        features=FEATURES,
        selected=[key],
        evidence=rows,
        filters=[],
        test_start=data["validation_end"] + 20 * BAR,
        cutoff=data["validation_end"] + 40 * BAR,
        book_id="a" * 32,
        initial_equity=3000.0,
        reasons=reasons,
        thresholds=thresholds,
    )
    return data


class Signals(unittest.TestCase):
    def test_closed_prefix_and_recent_parity(self):
        bars = synthetic(3200)
        full = entries(bars, C)
        prefix = entries(bars.iloc[:2380], C)
        pd.testing.assert_frame_equal(prefix, full.iloc[:2380])
        for end in (1861, 2054, 2971, 3200):
            recent = entries(bars.iloc[end - 1200 : end], C)
            pd.testing.assert_frame_equal(
                recent.tail(1), full.iloc[end - 1 : end], atol=1e-10, rtol=1e-10
            )
        self.assertTrue(full.adx14.dropna().between(0, 100).all())
        self.assertTrue((full.loc[full.direction != 0, "adx14"] >= 20).all())
        self.assertTrue(full.loc[full.direction != 0, "atr_ratio"].between(0.5, 2).all())

    def test_frozen_retest_both_sides_and_gap(self):
        x = trend(32, 1).assign(open=99.0, high=100.0, low=98.0, close=99.0, atr_14=1.0)
        x.iloc[20:, :4] = [100.0, 101.0, 99.95, 100.5]
        x.iloc[20, :4] = [99.0, 102.0, 98.0, 101.0]
        for side in (1, -1):
            y = x.copy()
            if side < 0:
                y[["open", "high", "low", "close"]] = (
                    200 - x[["open", "low", "high", "close"]].to_numpy()
                )
            result = levels(y)
            self.assertEqual(result.break_side.iat[20], side)
            self.assertEqual(result.retest_side.iat[21], side)
            self.assertEqual(result.level.iat[21], 100.0)
            self.assertEqual(result.retest_side.abs().sum(), 1)
            y.index = y.index[:21].append(y.index[21:] + BAR)
            self.assertEqual(levels(y).retest_side.abs().sum(), 0)
        x.iloc[21:29, :4] = [101.0, 101.8, 100.7, 101.2]
        self.assertEqual(levels(x).retest_side.abs().sum(), 0)
        x.iloc[21, :4] = [100.0, 101.0, 98.0, 99.0]
        x.iloc[22, :4] = [100.0, 101.0, 99.95, 100.5]
        self.assertEqual(levels(x).retest_side.abs().sum(), 0)

    def test_independent_scores_without_opposing_race(self):
        x = pd.DataFrame(
            dict(
                direction=[1, -1, 1, -1, 1],
                setup=["breakout", "retest", "breakout", "retest", "breakout"],
                p_buy=[0.48, 0.95, 0.45, 0.95, 0.49],
                p_sell=[0.95, 0.49, 0.99, 0.48, 0.49],
                ready=True,
                spread_ok=[1, 1, 1, 0, 1],
            )
        )
        np.testing.assert_array_equal(decisions(x, list(KEYS), RULE), [1, -1, 0, 0, 1])
        np.testing.assert_array_equal(decisions(x, ["Sell retest"], RULE), [0, -1, 0, 0, 0])
        self.assertFalse(decisions(x, [], RULE).any())

    def test_dst_and_entry_timestamp(self):
        stamps = pd.to_datetime(
            [
                "2025-01-06 12:00",
                "2025-03-17 12:00",
                "2025-07-07 07:00",
                "2025-07-07 16:00",
                "2025-07-06 13:00",
            ],
            utc=True,
        )
        self.assertEqual(
            session_flags(stamps).session.tolist(),
            ["London", "Overlap", "London", "New York", "Other"],
        )
        bars = synthetic(1300)
        bars.index = pd.date_range(end=stamps[2] - BAR, periods=len(bars), freq="15min")
        self.assertEqual(entries(bars, C).session.iat[-1], "London")

    def test_signal_funnel_matches_actions(self):
        x = entries(synthetic(3400), C).assign(p_buy=0.8, p_sell=0.8)
        for row in funnel(x, RULE):
            counts = [
                row[k] for k in ("pattern", "trend", "adx", "volatility", "spread", "score")
            ]
            self.assertEqual(counts, sorted(counts, reverse=True))
            self.assertEqual(
                counts[-1], np.count_nonzero(decisions(x, [row["candidate"]], RULE)[:-1])
            )


class Qualification(unittest.TestCase):
    def test_recheck_evidence(self):
        self.assertEqual(validate(fixture(), C, RULE), [])
        self.assertTrue(validate(fixture(True), C, RULE))
        data = fixture()
        for corrupt in (
            dict(selected=["Sell breakout"]),
            dict(test_start=data["validation_end"] + BAR),
            dict(evidence=data["evidence"][:-1]),
            dict(evidence=data["evidence"][1:]),
            dict(reasons=["blocked"]),
            dict(thresholds={1: 0.4, -1: 0.4}),
        ):
            with self.assertRaises(ValueError):
                validate(data | corrupt, C, RULE)
        data["evidence"][0]["trades"] = 29
        self.assertEqual(selection(data["evidence"], RULE), [])
        with self.assertRaises(ValueError):
            validate(data, C, RULE)

    def test_blocked_fallback_never_launches_execution(self):
        with (
            patch("v5.monitor") as paper,
            patch("v5.launch_model") as launch,
            redirect_stdout(io.StringIO()),
        ):
            data = fixture(True)
            dispatch("run", C, RULE, data)
            paper.assert_called_once()
            self.assertTrue(paper.call_args.args[0].dry_run)
            for action in ("check", "start"):
                with self.assertRaises(DemoSafetyError):
                    dispatch(action, C, RULE, data)
            launch.assert_not_called()
            dispatch("run", C, RULE, fixture())
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], "start")
            self.assertIs(launch.call_args.args[4], V5Runner)

    def test_research_outputs_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = fit(synthetic(7200), C, RULE, SPEC, "XAUUSDm", "demo", "USD", 42, root)
            save(data, root / "model")
            self.assertEqual(load_v5(C, RULE, root / "model")["selected"], data["selected"])
            scores = pd.read_csv(root / "comparisons.csv")
            self.assertEqual(len(scores), 3 * 2 * 6)
            self.assertEqual(len(pd.read_csv(root / "filters.csv")), 3 * 2 * 4)
            breakdown = pd.read_csv(root / "breakdown.csv")
            counts = (
                breakdown[breakdown.category == "session"]
                .groupby(["fold", "cost", "candidate"])
                .trades.sum()
            )
            for row in scores.itertuples():
                if row.candidate in ("portfolio", "rules only", "all ML setups"):
                    self.assertEqual(row.trades, counts[row.fold, row.cost, row.candidate])
            self.assertTrue(pd.read_csv(root / "signals.csv").time.is_unique)


class Execution(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.api = terminal()
        self.api.bars = FakeAPI(2600).bars
        self.api.now = int(self.api.bars.time[-1])
        self.api.symbol_info_tick.return_value.time = self.api.now
        self.client = self.enterContext(DemoClient(C, self.api))
        self.clock = self.enterContext(patch("bot.time.time", return_value=self.api.now + 1))
        self.data = fixture()
        x = trend(len(self.api.bars), 1)
        for k in x.columns:
            self.api.bars[k] = x[k].to_numpy()
        for k in ("high", "close"):
            self.api.bars[k][-2] += 1
        self.api.bars.close[-1] = np.nan

    def forward(self, data: dict, login: int = 42) -> None:
        """Pass through the same launcher, preflight and runner used on Windows."""

        def ticks(runner):
            runner.poll()
            runner.poll()

        with (
            patch.dict("sys.modules", {"MetaTrader5": self.api}),
            patch("demo.ROOT", self.root),
            patch("v5.OUTPUT", self.root),
            patch.object(Runner, "run", ticks),
            redirect_stdout(io.StringIO()),
        ):
            dispatch("forward", replace(C, mt5_login=login), RULE, data)

    def test_forward_no_selection_sends_one_checked_demo_order(self):
        data = fixture(True)
        data["selected"] = []
        for row in data["evidence"]:
            if row["candidate"] == "portfolio":
                row.update(
                    by_setup={},
                    signals=0,
                    trades=0,
                    net_return=0,
                    final_equity=3000,
                    profit_factor=float("nan"),
                )
            else:
                row.update(net_return=-0.03, profit_factor=0.9, final_equity=2910)
        data["reasons"], data["thresholds"] = verdict([], data["evidence"], RULE)

        def fill(payload):
            self.api.order_check.assert_called_once_with(payload)
            self.assertEqual(payload["comment"], "xau-v5-forward")
            self.assertLess(payload["sl"], payload["price"])
            self.assertGreater(payload["tp"], payload["price"])
            self.assertLessEqual(
                float(SPEC.loss_per_lot(payload["price"] - payload["sl"], C)) * payload["volume"],
                15.0001,
            )
            self.api.positions_get.return_value = [
                NS(**payload, ticket=55, identifier=55, time=self.api.now)
            ]
            return NS(retcode=10009, order=55, deal=56)

        self.api.order_send.side_effect = fill
        self.forward(data)
        self.forward(data)
        self.api.order_send.assert_called_once()
        self.assertTrue(validate(data, C, RULE))
        self.assertEqual(data["thresholds"], {1: None, -1: None})
        self.assertEqual(data["selected"], [])
        items = [deal(55, 0, 0), deal(55, 1, 1, 7.0)]
        items[0].comment = "xau-v5-forward"
        self.assertEqual(aggregate(items, self.client, set())[0].strategy, "V5-forward")

    def test_forward_keeps_probability_and_blocked_direction_rules(self):
        data = fixture(True)
        data["models"][1].predict_proba.return_value = np.array([[0.9, 0.1]])
        self.forward(data)
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()
        self.client.cfg = demo_settings(C, 42, False)
        state = State(":memory:")
        self.addCleanup(state.db.close)
        self.assertEqual(
            ForwardRunner(self.client, fixture(), state).active_setups(), ["Buy breakout"]
        )
        self.assertEqual(ForwardRunner(self.client, data, state).active_setups(), list(KEYS))

    def test_forward_malformed_evidence_or_login_refused(self):
        for login in (0, 43):
            with self.assertRaises(DemoSafetyError):
                self.forward(fixture(True), login)
        data = fixture(True)
        data["evidence"].pop()
        with self.assertRaises(ValueError):
            self.forward(data)
        self.api.account.trade_mode = 2
        with self.assertRaises(DemoSafetyError):
            self.forward(fixture(True))
        self.api.order_send.assert_not_called()

    def test_forward_account_switch_after_check_stops_send(self):
        def switch(payload):
            self.api.account.trade_mode = 2
            return NS(retcode=0, comment="Done")

        self.api.order_check.side_effect = switch
        with self.assertRaises(DemoSafetyError):
            self.forward(fixture(True))
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_not_called()

    def test_forward_cannot_take_over_standard_trade(self):
        self.api.positions_get.return_value = [
            NS(symbol="XAUUSDm", magic=C.magic_number, comment="xau-v5")
        ]
        with self.assertRaises(DemoSafetyError):
            self.forward(fixture(True))
        self.api.order_send.assert_not_called()

    def test_forward_respects_loss_cooldown(self):
        now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=10)
        self.api.history_deals_get.return_value = [
            deal(pid, j, j, -12.0 * j, stamp=now) for pid in (11, 12) for j in (0, 1)
        ]
        self.forward(fixture(True))
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()

    def test_demo_qualified_once_on_closed_breakout(self):
        def fill(payload):
            self.assertEqual(payload["comment"], "xau-v5")
            self.api.positions_get.return_value = [
                NS(**payload, ticket=55, identifier=55, time=self.api.now)
            ]
            return NS(retcode=10009, order=55, deal=56)

        self.api.order_send.side_effect = fill

        def twice(runner):
            runner.poll()
            runner.poll()

        with patch("demo.ROOT", self.root), patch.object(Runner, "run", twice):
            run_demo(self.client, self.data, start=True, runner_type=V5Runner)
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_called_once()
        self.data["models"][1].predict_proba.assert_called_once()
        self.assertTrue(self.client.cfg.dry_run)

    def test_blocked_runner_and_account_switch(self):
        state = State(":memory:")
        self.addCleanup(state.db.close)
        self.client.cfg = demo_settings(C, 42, False)
        with self.assertRaises(DemoSafetyError):
            V5Runner(self.client, fixture(True), state)
        with self.assertRaises(DemoSafetyError):
            V5Runner(self.client, self.data | {"login": 1234}, state)
        self.api.account.trade_mode = 2
        with self.assertRaises(DemoSafetyError):
            V5Runner(self.client, self.data, state)
        self.api.order_send.assert_not_called()

    def test_cross_version_tracking(self):
        items = [deal(1, 0, 0), deal(1, 1, 1, 15.0)]
        items[0].comment = "xau-v5"
        self.assertEqual(aggregate(items, self.client, set())[0].strategy, "V5")

    def test_offline_interval_cannot_create_retroactive_trades(self):
        db = self.enterContext(closing(sqlite3.connect(self.root / "test.sqlite")))
        bars = self.api.bars.copy()
        self.api.bars = bars[:-4]
        self.clock.return_value -= 3600
        watcher = Monitor(self.client, self.data, db, self.root)
        watcher.poll()
        self.api.bars = bars
        self.clock.return_value += 3600
        watcher.poll()
        frame = ledger(db)
        self.assertEqual(
            frame.status.tolist(), ["start", "missed", "missed", "missed", "observed"]
        )
        self.assertEqual(frame.model.tolist(), [0, 0, 0, 0, 1])
        self.data["models"][1].predict_proba.assert_called_once()
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()

    def test_paper_refuses_armed_client(self):
        db = self.enterContext(closing(sqlite3.connect(self.root / "test.sqlite")))
        self.client.cfg = demo_settings(C, 42, False)
        with self.assertRaises(DemoSafetyError):
            Monitor(self.client, self.data, db, self.root)
        self.api.order_send.assert_not_called()

    def test_paper_persists_without_retroactive_entries_or_orders(self):
        db = self.enterContext(closing(sqlite3.connect(self.root / "test.sqlite")))
        data = fixture(True)
        all_bars = self.api.bars.copy()
        self.api.bars = all_bars[:-1]
        self.clock.return_value -= 900
        watcher = Monitor(self.client, data, db, self.root)
        watcher.poll()
        self.assertEqual(ledger(db).status.tolist(), ["start"])
        self.api.bars = all_bars
        self.clock.return_value += 900
        watcher.poll()
        watcher.poll()
        self.assertEqual(ledger(db).model.tolist(), [0, 1])
        watcher = Monitor(self.client, data, db, self.root)
        watcher.poll()
        self.assertEqual(len(ledger(db)), 2)
        data["models"][1].predict_proba.assert_called_once()
        prev = all_bars.close[-2]
        extra = all_bars[-1:].copy()
        extra.time += 900
        all_bars.open[-1], all_bars.high[-1], all_bars.low[-1], all_bars.close[-1] = (
            prev,
            prev + 0.9,
            prev - 0.1,
            prev + 0.8,
        )
        self.api.bars = np.concatenate([all_bars, extra]).view(np.recarray)
        self.clock.return_value += 950
        watcher.poll()
        frame = ledger(db)
        self.assertEqual(frame.status.iat[-1], "missed")
        self.assertEqual(frame.model.iat[-1], 0)
        result = summarize(frame, C, data, self.root)
        self.assertEqual(result.position.tolist(), ["Buy", "Buy"])
        self.assertEqual(result.trades.sum(), 0)
        self.assertTrue((result.floating > 0).all())
        extra.time += 900
        (
            self.api.bars.open[-1],
            self.api.bars.high[-1],
            self.api.bars.low[-1],
            self.api.bars.close[-1],
        ) = prev + 0.8, prev + 9, prev + 0.5, prev + 6
        self.api.bars = np.concatenate([self.api.bars, extra]).view(np.recarray)
        self.clock.return_value += 900
        watcher.poll()
        settled = pd.read_csv(self.root / "summary.csv")
        self.assertEqual(settled.trades.tolist(), [1, 1])
        self.assertTrue((settled.realized > 0).all())
        np.testing.assert_allclose(settled.floating, 0, atol=1e-9)
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
