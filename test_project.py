"""Deterministic offline checks. These tests never import the Windows MT5 package."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from backtest import evaluate, load_artifact, simulate
from bot import Runner, State
from config import Settings, boolean
from features import build_features, targets
from mt5_client import BrokerError, Contract, MT5Client, UncertainExecution
from train import fit, partitions, save

CFG = Settings()
SPEC = Contract(0.01, 0.01, 1.0, 1.0, 0.01, 100.0, 0.01, 2, 0, True)


def synthetic(n: int = 5200) -> pd.DataFrame:
    """Fabricated candles with nontrivial OHLC paths. Never trade this dataset."""
    rng = np.random.default_rng(23823)
    prices = 2000 + np.cumsum(rng.normal(0, 1, n + 1))
    op, c = prices[:-1], prices[1:]
    return pd.DataFrame(
        {
            "open": op,
            "close": c,
            "high": np.maximum(op, c) + rng.uniform(0, 0.5, n),
            "low": np.minimum(op, c) - rng.uniform(0, 0.5, n),
            "spread": rng.integers(10, 26, n),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC"),
    )


class FakeAPI:
    """Small emulation of the MT5 Python call boundary."""

    TIMEFRAME_M15 = 15
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    SYMBOL_TRADE_EXECUTION_MARKET = 2
    TRADE_RETCODE_INVALID_FILL = 10030
    TRADE_RETCODE_DONE = 10009
    POSITION_TYPE_BUY, ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 0, 1
    TRADE_ACTION_DEAL, ORDER_TIME_GTC = 1, 0

    def __init__(self, n: int = 1250):
        self.account = NS(
            login=42,
            server="demo",
            equity=10000,
            currency="USD",
            margin_mode=2,
            trade_allowed=True,
            trade_expert=True,
        )
        self.terminal = NS(
            maxbars=100000, connected=True, trade_allowed=True, tradeapi_disabled=False
        )
        self.info = NS(
            name="XAUUSDm",
            visible=True,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=1.0,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=100.0,
            digits=2,
            trade_stops_level=0,
            filling_mode=3,
            trade_exemode=2,
        )
        self.now = int(time.time()) // 900 * 900
        bars = synthetic(n)
        bars["time"] = self.now - np.arange(n - 1, -1, -1) * 900
        self.bars = bars.to_records(index=False)
        self.initialize = Mock(return_value=True)
        self.shutdown = Mock()
        self.terminal_info = Mock(return_value=self.terminal)
        self.account_info = Mock(return_value=self.account)
        self.last_error = Mock(return_value=(-4, "no history"))
        self.symbols_get = Mock(return_value=[self.info])
        self.symbol_info = Mock(return_value=self.info)
        self.symbol_select = Mock(return_value=True)
        self.positions_get = Mock(return_value=())
        self.orders_get = Mock(return_value=())
        self.symbol_info_tick = Mock(return_value=NS(time=self.now, bid=2000.0, ask=2000.15))
        self.order_check = Mock(return_value=NS(retcode=0, comment="Done"))
        self.order_send = Mock(return_value=NS(retcode=10009, order=55, deal=56))
        self.max_chunk = 10000

    def copy_rates_from_pos(self, symbol, tf, pos, count):
        end = len(self.bars) - pos
        return self.bars[max(0, end - count) : end] if end > 0 else None

    def copy_rates_range(self, symbol, tf, start, end):
        times = self.bars.time
        return self.bars[(times >= int(start.timestamp())) & (times <= int(end.timestamp()))][
            : self.max_chunk
        ]


class TestPipeline(unittest.TestCase):
    def test_settings(self):
        self.assertTrue(boolean("true"))
        for text in ("0", "Fa1se", ""):
            with self.assertRaises(ValueError):
                boolean(text)
        for args in (
            dict(dry_run=False),
            dict(risk_per_trade=float("nan")),
            dict(mt5_timeframe="Q4"),
        ):
            with self.assertRaises(ValueError):
                Settings(**args)
        cfg = replace(CFG, session_start_hour=22, session_end_hour=4)
        self.assertTrue(cfg.in_session(0))
        self.assertFalse(cfg.in_session(4))

    def test_prefix_invariance_and_broker_time(self):
        bars = synthetic(2100)
        cfg = replace(CFG, broker_timezone="Asia/Tokyo")
        x = build_features(bars, cfg)
        prefix = build_features(bars.iloc[:1800], cfg)
        pd.testing.assert_frame_equal(x.iloc[:1800], prefix)
        live = build_features(bars.iloc[600:1800], cfg)
        np.testing.assert_allclose(live.iloc[-1], prefix.iloc[-1], atol=1e-10)
        self.assertAlmostEqual(x.hour_sin.iloc[0], np.sin(2 * np.pi * 9 / 24))

    def test_labels_and_purge(self):
        bars = synthetic(5000)
        x = build_features(bars, CFG)
        y = targets(bars, x, CFG, SPEC)
        self.assertTrue(y.iloc[-16:].isna().all())
        a, b, c = partitions(len(y), 16)
        self.assertLess(a.stop - 1 + 16, b.start)
        self.assertLess(b.stop - 1 + 16, c.start)
        bars.iloc[b.start :, bars.columns.get_loc("high")] += 100
        pd.testing.assert_series_equal(y.iloc[a], targets(bars, x, CFG, SPEC).iloc[a])
        self.assertEqual(set(y.dropna()), {-1, 0, 1})

    def test_collision_and_next_entry(self):
        bars = synthetic(4)
        bars.loc[:, ["open", "high", "low", "close"]] = 2000.0
        bars["spread"] = 0.0
        bars["atr_14"] = 1.0
        bars.iloc[1, bars.columns.get_loc("high")] = 2005.0
        bars.iloc[1, bars.columns.get_loc("low")] = 1995.0
        cfg = replace(CFG, horizon_bars=1, slippage_points=0)
        self.assertEqual(targets(bars, bars, cfg, SPEC).iat[0], 0)
        for direction in (-1, 1):
            report = simulate(bars, np.array([direction, 0, 0, 0]), cfg, SPEC)
            self.assertEqual(report.trades, 1)
            self.assertEqual(report.win_rate, 0)
            self.assertAlmostEqual(report.final_equity, 9901.0)
        # The spread observed at the END of the entry bar cannot block its entry.
        bars.iloc[1, bars.columns.get_loc("spread")] = 999.0
        self.assertEqual(simulate(bars, np.array([1, 0, 0, 0]), cfg, SPEC).trades, 1)
        self.assertEqual(simulate(bars, np.array([0, 0, 0, 1]), cfg, SPEC).trades, 0)

    def test_directional_targets(self):
        bars = synthetic(4)
        bars.loc[:, ["open", "high", "low", "close"]] = 2000.0
        bars["spread"] = 0.0
        bars["atr_14"] = 1.0
        bars.iloc[1, bars.columns.get_loc("high")] = 2003.0
        bars.iloc[2, bars.columns.get_loc("low")] = 1997.0
        cfg = replace(CFG, horizon_bars=1, slippage_points=0)
        labels = targets(bars, bars, cfg, SPEC)
        self.assertEqual(labels.iloc[:3].tolist(), [1, -1, 0])
        self.assertTrue(np.isnan(labels.iat[3]))

    def test_model_roundtrip(self):
        cfg = replace(CFG, min_probability=0.34)
        data = fit(synthetic(), cfg, SPEC, "XAUUSD", "USD", "synthetic")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            save(data, path)
            report = evaluate(load_artifact(cfg, path), cfg)
            self.assertGreater(report.trades, 0)
            self.assertEqual(report, evaluate(data, cfg))
            with self.assertRaises(ValueError):
                load_artifact(replace(cfg, horizon_bars=9), path)


class TestBroker(unittest.TestCase):
    def setUp(self):
        self.api = FakeAPI()
        self.client = MT5Client(CFG, self.api)
        self.client.__enter__()
        self.addCleanup(self.client.shutdown)

    def test_visible_symbol_skips_select_on_start_and_reconnect(self):
        self.api.symbols_get.assert_called_once_with(group="XAUUSD,XAUUSDm,GOLD")
        self.api.symbol_select.return_value = False
        self.client.connect()
        self.api.symbol_select.assert_not_called()

    def test_hidden_symbol_still_selected(self):
        api = FakeAPI()
        api.info.visible = False
        with MT5Client(CFG, api):
            api.symbol_select.assert_called_once_with("XAUUSDm", True)

    def test_allocation_failure_does_not_retry_selection(self):
        api = FakeAPI()
        api.info.visible = False
        api.symbol_select.return_value = False
        api.last_error.return_value = (-3, "Terminal: Out of memory")
        with self.assertRaisesRegex(BrokerError, "insufficient memory"):
            with MT5Client(CFG, api):
                self.fail("Selection failed")
        api.symbol_select.assert_called_once_with("XAUUSDm", True)
        api.initialize.assert_called_once()
        api.shutdown.assert_called_once()

    def test_custom_symbol_exact_match(self):
        api = FakeAPI()
        api.info.name = "XAUUSD.a"
        with MT5Client(replace(CFG, mt5_symbol="XAUUSD.a"), api) as client:
            api.symbols_get.assert_called_once_with(group="XAUUSD.a")
            self.assertEqual(client.symbol, "XAUUSD.a")
            api.symbol_select.assert_not_called()

    def test_history_and_forming_bar(self):
        self.api.max_chunk = 180
        self.api.bars.close[-1] = -999
        history = self.client.history(chunk=300)
        self.assertEqual(len(history), 1249)
        self.assertTrue((history.close > 0).all())
        recent, _ = self.client.recent(1200)
        pd.testing.assert_frame_equal(recent, history.tail(1200))
        self.assertEqual(self.client.symbol, "XAUUSDm")

    def test_rollover_refreshes_snapshot(self):
        old_range = self.api.copy_rates_range

        def rollover(symbol, tf, start, end):
            # Open a new bar during the first block, shifting all positional anchors.
            result = old_range(symbol, tf, start, end)
            self.api.bars.time += 900
            self.api.copy_rates_range = old_range
            return result

        self.api.copy_rates_range = rollover
        history = self.client.history(chunk=500)
        recent, _ = self.client.recent(1249)
        pd.testing.assert_frame_equal(history, recent)

    def test_risk_and_grid(self):
        self.assertEqual(SPEC.lots(1.0, 1.0, CFG), 0)
        spec = replace(SPEC, volume_step=0.25, volume_min=0.25, volume_max=2.0)
        self.assertEqual(spec.lots(10000.0, 1.0, CFG), 0.75)
        self.assertEqual(spec.lots(100000.0, 1.0, CFG), 2.0)
        self.assertEqual(
            replace(SPEC, tick_size=0.05).levels(1, 2000.0, 0.11, CFG), (1999.8, 2000.25)
        )

    def test_bitmask_reconnect_and_send(self):
        client = MT5Client(replace(CFG, dry_run=False, mt5_login=42), self.api)
        with client:
            self.api.info.filling_mode = 2
            self.assertEqual(client.fillings(self.api.info), [1])
            self.api.info.filling_mode = 0
            with self.assertRaises(BrokerError):
                client.fillings(self.api.info)
            self.api.info.trade_exemode = 1
            self.assertEqual(client.fillings(self.api.info), [2])
            self.api.info.filling_mode = 3
            self.api.symbol_info.side_effect = [None, self.api.info, self.api.info]
            self.api.order_check.side_effect = [
                NS(retcode=10030, comment="fill"),
                NS(retcode=0, comment="ok"),
            ]
            self.api.order_send.return_value = None
            with self.assertRaises(UncertainExecution):
                client.submit({}, lambda _: None)
            self.assertGreaterEqual(self.api.initialize.call_count, 3)
            self.api.order_send.assert_called_once_with({"type_filling": 1})
            self.api.symbol_info.side_effect = None
            self.api.order_send.reset_mock()
            self.api.order_check.side_effect = [NS(retcode=10016, comment="bad stops")]
            with self.assertRaisesRegex(BrokerError, "bad stops"):
                client.submit({}, lambda _: None)
            self.api.order_send.assert_not_called()
        with self.assertRaises(BrokerError):
            self.client.submit({}, lambda _: None)

    def test_persistent_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite"
            state = State(path)
            self.assertFalse(state.observe("2025-01-01", 100, 0.03))
            self.assertTrue(state.observe("2025-01-01", 97, 0.03))
            self.assertTrue(state.claim(123))
            state.mark("unconfirmed")
            state.db.close()
            state = State(path)
            self.assertFalse(state.claim(123))
            self.assertEqual(state.pending, "unconfirmed")
            self.assertTrue(state.observe("2025-01-01", 110, 0.03))
            self.assertFalse(state.observe("2025-01-02", 110, 0.03))
            state.db.close()

    def test_poll_once_and_dry_run(self):
        state = State(":memory:")
        self.addCleanup(state.db.close)
        model = Mock(classes_=np.array([-1, 0, 1]))
        model.predict_proba.return_value = np.array([[0.1, 0.1, 0.8]])
        runner = Runner(self.client, {"model": model}, state)
        self.api.bars.close[-1] = np.nan
        with patch("bot.time.time", return_value=self.api.now + 2):
            with self.assertLogs("xau", level="INFO") as logs:
                runner.poll()
                runner.poll()
                Runner(self.client, {"model": model}, state).poll()
        self.assertIn("DRY_RUN", " ".join(logs.output))
        model.predict_proba.assert_called_once()
        self.api.order_send.assert_not_called()

    def test_demo_order_exit_and_reconciliation(self):
        state = State(":memory:")
        self.addCleanup(state.db.close)
        model = Mock(classes_=np.array([-1, 0, 1]))
        model.predict_proba.return_value = np.array([[0.1, 0.1, 0.8]])
        api = self.api

        def fill(request):
            if "position" in request:
                self.assertEqual(request["position"], 55)
                self.assertEqual(request["type"], api.ORDER_TYPE_SELL)
                api.positions_get.return_value = ()
            else:
                self.assertLess(request["sl"], request["price"])
                self.assertGreater(request["tp"], request["price"])
                api.positions_get.return_value = (
                    NS(**request, ticket=55, identifier=55, time=api.now - 16 * 900),
                )
            return NS(retcode=10009, order=55, deal=56)

        api.order_send.side_effect = fill
        with MT5Client(replace(CFG, dry_run=False, mt5_login=42), api) as client:
            runner = Runner(client, {"model": model}, state)
            with patch("bot.time.time", return_value=api.now + 1):
                runner.poll()
                runner.poll()
        self.assertEqual(api.order_check.call_count, 2)
        self.assertEqual(api.order_send.call_count, 2)
        self.assertEqual(state.pending, "")
        self.assertEqual(api.positions_get(), ())

    def test_unknown_submission_remains_blocked(self):
        state = State(":memory:")
        self.addCleanup(state.db.close)
        model = Mock(classes_=np.array([-1, 0, 1]))
        model.predict_proba.return_value = np.array([[0.1, 0.1, 0.8]])
        self.api.order_send.return_value = None
        with MT5Client(replace(CFG, dry_run=False, mt5_login=42), self.api) as client:
            runner = Runner(client, {"model": model}, state)
            with patch("bot.time.time", return_value=self.api.now + 1):
                for _ in range(2):
                    with self.assertRaises(UncertainExecution):
                        runner.poll()
            self.assertTrue(state.pending)
            self.api.order_send.assert_called_once()

    def test_quote_guard(self):
        state = State(":memory:")
        self.addCleanup(state.db.close)
        model = Mock(classes_=np.array([-1, 0, 1]))
        model.predict_proba.return_value = np.array([[0.1, 0.1, 0.8]])
        self.api.symbol_info_tick.return_value.ask = 2001.0
        runner = Runner(self.client, {"model": model}, state)
        with (
            patch("bot.time.time", return_value=self.api.now + 2),
            patch.object(runner, "execute") as send,
        ):
            runner.poll()
            send.assert_not_called()
        with patch("bot.time.time", return_value=self.api.now + 20):
            with self.assertRaises(BrokerError):
                runner.tick()

    def test_magic_and_netting(self):
        self.api.positions_get.return_value = [NS(magic=3, symbol="XAUUSDm")]
        state = State(":memory:")
        self.addCleanup(state.db.close)
        runner = Runner(self.client, {}, state)
        self.assertTrue(runner.eligible(SPEC))
        self.assertFalse(runner.eligible(replace(SPEC, hedging=False)))
        self.api.positions_get.return_value = [NS(magic=CFG.magic_number, symbol="other")]
        self.assertFalse(runner.eligible(SPEC))


if __name__ == "__main__":
    unittest.main()
