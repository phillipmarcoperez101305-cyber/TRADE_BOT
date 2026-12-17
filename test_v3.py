"""Offline checks of the V3 importer, time boundaries, simulation and demo-only runner."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from bot import Runner, State
from demo import DemoClient, DemoSafetyError, run_demo
from test_project import SPEC, synthetic
from test_v2 import RULE, C, deal, terminal, trend
from train import save
from v2_model import BAR, NAMES, design, outcomes
from v2_review import run
from v2_risk import aggregate
from v3 import V3Runner
from v3_data import PRICES, discover, read_pair, spreads
from v3_download import download
from v3_research import fit_v3, load_v3, partition, regimes, report, rolling, validate


def paired(n: int) -> pd.DataFrame:
    bid = synthetic(n)
    ask = bid[PRICES].add(bid.spread * SPEC.point, axis=0)
    return bid[PRICES].join(ask.add_prefix("ask_"))


def write_bars(path: Path, frame: pd.DataFrame) -> None:
    table = frame[PRICES].copy()
    table.insert(0, "timestamp", table.index.as_unit("ms").asi8)
    table["volume"] = 0.1
    table.to_csv(path, index=False)


class ImportV3(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bid = self.root / "xauusd-m15-bid-2020.csv"
        self.ask = self.root / "xauusd-m15-ask-2020.csv"
        self.raw = synthetic(30)[PRICES]
        write_bars(self.bid, self.raw)
        write_bars(self.ask, (self.raw + 0.157).iloc[::-1])
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_milliseconds_pairing_fractional_points_and_unclosed(self):
        result = read_pair(
            discover(self.root, "bid"),
            discover(self.root, "ask"),
            now=self.raw.index[-1] + BAR / 2,
        )
        self.assertTrue(result.index.equals(self.raw.index[:-1]))
        np.testing.assert_allclose(spreads(result, 0.01).spread, 15.7)
        np.testing.assert_allclose(result.ask_open, result.open + 0.157)
        with self.assertRaises(ValueError):
            discover(self.root / "missing", "ask")

    def test_duplicate_across_exports(self):
        more = self.root / "part2.csv"
        write_bars(more, self.raw.iloc[-7:])
        self.assertEqual(len(read_pair([self.bid, more], [self.ask])), 30)
        write_bars(more, self.raw.iloc[-7:] + 0.001)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            read_pair([self.bid, more], [self.ask])

    def test_unmatched_crossed_and_invalid(self):
        write_bars(self.ask, (self.raw + 0.1).drop(self.raw.index[3]))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            read_pair([self.bid], [self.ask])
        match = read_pair([self.bid], [self.ask], allow_unpaired=True)
        self.assertNotIn(self.raw.index[3], match.index)
        write_bars(self.ask, self.raw - 0.1)
        with self.assertRaisesRegex(ValueError, "Ask below"):
            read_pair([self.bid], [self.ask])
        write_bars(self.ask, self.raw.assign(high=10))
        with self.assertRaisesRegex(ValueError, "OHLC"):
            read_pair([self.bid], [self.ask])
        shifted = self.raw.copy()
        shifted.index += pd.Timedelta(minutes=1)
        write_bars(self.ask, shifted)
        with self.assertRaisesRegex(ValueError, "quarter-hour"):
            read_pair([self.bid], [self.ask])

    def test_download_resume_validates_chunks_and_stops_on_error(self):
        def fetch(command, **options):
            stem = command[command.index("-fn") + 1]
            write_bars(
                Path(options["cwd"]) / (stem + ".csv"), self.raw + (0.2 if "ask" in stem else 0)
            )
            return NS(returncode=0)

        with (
            patch("v3_download.shutil.which", return_value="npx"),
            patch("v3_download.subprocess.run", side_effect=fetch) as call,
        ):
            for _ in range(2):
                download(self.root, date(2020, 1, 1), date(2020, 1, 2))
            self.assertEqual(call.call_count, 2)
            call.side_effect = None
            call.return_value = NS(returncode=1)
            with self.assertRaisesRegex(ValueError, "Download failed"):
                download(self.root, date(2020, 1, 2), date(2020, 1, 3))
            self.assertFalse(list(self.root.glob("*2020-01-03.csv")))


class ResearchV3(unittest.TestCase):
    def test_closed_only_and_regime_invariance(self):
        raw = spreads(paired(1800), SPEC.point)
        before = raw.iloc[:1500]
        after = raw.copy()
        after.iloc[1500:, :8] += 500
        pd.testing.assert_frame_equal(
            design(before, C)[NAMES], design(after, C)[NAMES].iloc[:1500]
        )
        pd.testing.assert_series_equal(regimes(before), regimes(after).iloc[:1500])
        self.assertEqual(set(regimes(before)), {"bullish", "bearish", "sideways"})

    def test_rolling_constant_lengths_and_strict_purges(self):
        for n in (11517, 543904):
            splits = rolling(n, C.horizon_bars)
            self.assertEqual(len(splits), 5)
            self.assertEqual(len({s[0].stop - s[0].start for s in splits}), 1)
            for i, (train, cal, val, test) in enumerate(splits):
                for left, right in ((train, cal), (cal, val), (val, test)):
                    self.assertLess(left.stop - 1 + C.horizon_bars + 1, right.start)
                if i:
                    self.assertGreater(train.start, splits[i - 1][0].start)
                    self.assertEqual(test.start, splits[i - 1][-1].stop)
            self.assertEqual(splits[-1][-1].start, n)

    def test_no_holdout_prices_can_reach_fit(self):
        duka = paired(16000)
        broker = synthetic(16000).iloc[7000:]
        boundary = duka.index[13000]
        a, b, pos = partition(duka, broker, C, boundary)
        self.assertEqual(b.index[pos], boundary)
        self.assertLess(a.index[-1] + (C.horizon_bars + 1) * BAR, boundary)
        duka.loc[boundary:] += 50
        broker.loc[boundary:] += 40
        pd.testing.assert_frame_equal(a, partition(duka, broker, C, boundary)[0])
        self.assertNotIn("ask_open", b)
        with self.assertRaises(ValueError):
            partition(duka, broker, C, broker.index[-20])

    def test_ask_spike_triggers_short_stop_in_label_and_replay(self):
        frame = trend(19, -1)
        frame[PRICES] = 2000.0
        frame["atr_14"] = 1.0
        for col in PRICES:
            frame["ask_" + col] = 2000.15
        frame.loc[frame.index[1], "ask_high"] = 2002.0
        frame.loc[frame.index[1], "ask_low"] = 1997.0
        frame.loc[frame.index[1], "low"] = 1996.9
        signal = np.zeros(len(frame))
        signal[0] = -1
        self.assertEqual(outcomes(frame, -1, C, SPEC).iat[0], 0)
        journal = run(frame, signal, C, SPEC, RULE)[1]
        self.assertEqual(journal.closed_trades[0].reason, "stop")
        frame.loc[frame.index[1], "ask_high"] = 2000.16
        self.assertEqual(outcomes(frame, -1, C, SPEC).iat[0], 1)
        self.assertEqual(run(frame, signal, C, SPEC, RULE)[1].closed_trades[0].reason, "target")

    def test_open_spread_gate_and_long_entry_cost(self):
        frame = trend(19, 1)
        frame[PRICES] = 2000.0
        frame["atr_14"] = 1.0
        for col in PRICES:
            frame["ask_" + col] = 2000.1
        frame.loc[frame.index[1], ["ask_open", "ask_high"]] = 2000.70
        side = np.zeros(len(frame))
        side[0] = 1
        self.assertEqual(run(frame, side, C, SPEC, RULE)[0].trades, 0)
        frame.loc[frame.index[1], "ask_open"] = 2000.20
        t = run(frame, side, C, SPEC, RULE)[1].closed_trades[0]
        self.assertAlmostEqual(t.net, SPEC.pnl(-0.26, t.lots))

    def test_train_replay_reports_and_reject_overlap(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            raw = synthetic(16000)
            data = fit_v3(
                paired(16000),
                raw.iloc[-5000:],
                C,
                RULE,
                SPEC,
                "XAUUSDm",
                "demo",
                "USD",
                raw.index[13000],
            )
            self.assertEqual(len(data["broker"]), 3000)
            self.assertEqual(data["walk"].fold.nunique(), 4)
            self.assertEqual(data["cutoff"], raw.index[-1])
            path = root / "model.joblib"
            save(data, path)
            restored = load_v3(C, RULE, path)
            report(restored, C, RULE, root)
            for mode in ("mt5", "dukascopy"):
                rows = pd.read_csv(root / mode / "regimes.csv")
                cmp = pd.read_csv(root / mode / "comparison.csv")
                self.assertEqual(len(rows), 15)
                for row in cmp.itertuples():
                    group = rows[rows.strategy == row.strategy]
                    self.assertEqual(group.trades.sum(), row.trades)
                    self.assertAlmostEqual(group.net.sum(), row.net)
            with self.assertRaises(ValueError):
                load_v3(replace(C, slippage_points=5), RULE, path)
            restored["research_end"] = restored["broker"].index[0]
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate(restored, C, RULE)


class DemoV3(unittest.TestCase):
    def test_demo_only_and_version_ownership(self):
        api = terminal()
        state = State(":memory:")
        self.addCleanup(state.db.close)
        with self.assertRaises(DemoSafetyError):
            V3Runner(Mock(), {}, state)
        with DemoClient(C, api) as client:
            trade = deal(1, 0, 0)
            trade.comment = "xau-v3"
            self.assertEqual(
                aggregate([trade, deal(1, 1, 1, 1)], client, set())[0].strategy, "V3"
            )
            runner = V3Runner(client, dict(policy=asdict(RULE)), state)
            with self.assertRaises(DemoSafetyError):
                runner.expire([NS(comment="xau-v2", symbol=client.symbol)], trend(40, 1))
            api.order_send.assert_not_called()

    def test_verified_demo_one_order_and_no_duplicate(self):
        api = terminal()
        for k in [*PRICES, "spread"]:
            api.bars[k] = trend(len(api.bars), 1)[k].to_numpy()
        api.bars.close[-1] = np.nan
        models = {s: Mock(classes_=np.array([0, 1])) for s in (-1, 1)}
        models[1].predict_proba.return_value = np.array([[0.30, 0.70]])
        models[-1].predict_proba.return_value = np.array([[0.80, 0.20]])
        data = dict(
            symbol="XAUUSDm",
            server="demo",
            currency="USD",
            contract=asdict(SPEC),
            policy=asdict(RULE),
            thresholds={1: 0.5, -1: None},
            models=models,
            cutoff=pd.Timestamp(0, tz="UTC"),
        )

        def fill(payload):
            self.assertEqual(payload["comment"], "xau-v3")
            api.positions_get.return_value = [
                NS(**payload, ticket=55, identifier=55, time=api.now)
            ]
            return NS(retcode=10009, order=55, deal=56)

        api.order_send.side_effect = fill

        def twice(runner):
            runner.poll()
            runner.poll()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("demo.ROOT", Path(folder)),
            patch.object(Runner, "run", twice),
            patch("bot.time.time", return_value=api.now + 2),
            DemoClient(C, api) as client,
        ):
            run_demo(client, data, runner_type=V3Runner)
            api.order_send.assert_not_called()
            run_demo(client, data, start=True, runner_type=V3Runner)
        api.order_check.assert_called_once()
        api.order_send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
