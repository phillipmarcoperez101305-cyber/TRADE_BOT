"""Offline tests for demo-only execution, without a Windows terminal."""

import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from bot import Runner
from demo import DemoClient, DemoSafetyError, demo_settings, run_demo
from mt5_client import BrokerError, explain_demo_sell
from test_project import CFG, SPEC, FakeAPI


class TestDemo(unittest.TestCase):
    def setUp(self):
        self.api = FakeAPI()
        self.api.ACCOUNT_TRADE_MODE_DEMO = 0
        self.api.account.trade_mode = 0
        self.model = Mock(classes_=np.array([-1, 0, 1]))
        self.model.predict_proba.return_value = np.array([[0.40, 0.31, 0.29]])
        self.data = dict(
            model=self.model,
            server="demo",
            symbol="XAUUSDm",
            currency="USD",
            contract=asdict(SPEC),
        )
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch("demo.ROOT", Path(folder.name)))
        self.enterContext(patch("demo.time.time", return_value=self.api.now + 2))

    def test_reject_non_demo_even_if_server_name_says_demo(self):
        for mode in (1, 2, None):
            self.api.account.trade_mode = mode
            with self.assertRaises(DemoSafetyError):
                with DemoClient(CFG, self.api):
                    self.fail("Unauthorized account")
        self.api.order_send.assert_not_called()

    def test_no_order_on_check(self):
        with DemoClient(CFG, self.api) as client, patch.object(Runner, "run") as run:
            with self.assertLogs("xau.demo", level="INFO") as logs:
                run_demo(client, self.data)
            self.assertIn("DEMO CHECK PASSED", " ".join(logs.output))
            run.assert_not_called()
            self.assertTrue(client.cfg.dry_run)
        self.api.order_send.assert_not_called()
        self.api.order_check.assert_not_called()

    def test_block_changed_account_at_final_send(self):
        with DemoClient(CFG, self.api) as client:
            client.cfg = demo_settings(CFG, 42, False)
            original = client._raw

            def switch(name, *args, **kwargs):
                if name == "order_send":
                    self.api.account.trade_mode = 2
                return original(name, *args, **kwargs)

            with patch.object(client, "_raw", side_effect=switch):
                with self.assertRaises(DemoSafetyError):
                    client.submit({}, lambda _: None)
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_not_called()

    def test_reconnect_rechecks_demo(self):
        with DemoClient(CFG, self.api) as client:
            self.api.account.trade_mode = 2
            with self.assertRaises(DemoSafetyError):
                client.connect()

    def test_pin_login(self):
        with DemoClient(CFG, self.api) as client:
            self.api.account.login = 43
            with self.assertRaises(DemoSafetyError):
                client.call("account_info")

    def test_no_permission_or_stale_quote(self):
        with DemoClient(CFG, self.api) as client:
            self.api.terminal.tradeapi_disabled = True
            with self.assertRaisesRegex(DemoSafetyError, "Algo Trading"):
                run_demo(client, self.data, start=True)
            self.api.terminal.tradeapi_disabled = False
            self.api.symbol_info_tick.return_value.time -= 120
            with self.assertRaisesRegex(BrokerError, "Stale"):
                run_demo(client, self.data, start=True)
        self.api.order_send.assert_not_called()

    def test_conservative_defaults_and_dry_run(self):
        cfg = demo_settings(CFG, 42, False)
        self.assertEqual(cfg.min_probability, 0.5)
        self.assertEqual(cfg.risk_per_trade, 0.005)
        self.assertEqual(cfg.max_open_trades, 1)
        self.assertTrue(CFG.dry_run)
        self.assertEqual(
            demo_settings(replace(CFG, risk_per_trade=0.002), 42, True).risk_per_trade, 0.002
        )
        with self.assertRaises(DemoSafetyError):
            demo_settings(cfg, 42, True)

    def test_opt_in_submission_and_restore(self):
        def fill(req):
            self.api.positions_get.return_value = (
                NS(**req, ticket=55, identifier=55, time=self.api.now),
            )
            return NS(retcode=10009, order=55, deal=56)

        self.api.order_send.side_effect = fill
        with DemoClient(CFG, self.api) as client, patch.object(Runner, "run", Runner.poll):
            run_demo(client, self.data, start=True, execution_test=True)
            self.assertTrue(client.cfg.dry_run)
        self.api.order_send.assert_called_once()
        self.assertEqual(self.api.order_send.call_args.args[0]["type"], self.api.ORDER_TYPE_SELL)

    def test_exact_budget_and_one_tick_over(self):
        cfg = demo_settings(CFG, 42, False)
        self.assertEqual(SPEC.lots(3000.0, 3650.51 - 3635.54, cfg), 0.01)
        self.assertEqual(SPEC.lots(3000.0, 3650.52 - 3635.54, cfg), 0.0)
        self.assertEqual(SPEC.lots(2999.99, 3650.51 - 3635.54, cfg), 0.0)
        self.assertEqual(SPEC.lots(3000.0, 14.97, replace(cfg, commission_per_lot=1)), 0.0)
        self.assertEqual(SPEC.lots(3000.0, 14.96, replace(cfg, commission_per_lot=1)), 0.01)

    def test_historical_diagnostic_no_order_calls(self):
        # Only the signal candle and earlier completed bars may feed the estimate.
        cfg = replace(CFG, mt5_timestamp_shift_hours=2)
        when = datetime.fromtimestamp(self.api.now - 2 * 900 - cfg.shift, UTC).isoformat()
        self.api.bars.close[-2:] = float("nan")
        log = StringIO()
        with DemoClient(cfg, self.api) as client, redirect_stdout(log):
            explain_demo_sell(client, when, 3000.0)
            with self.assertRaisesRegex(BrokerError, "not closed"):
                explain_demo_sell(
                    client, datetime.fromtimestamp(self.api.now - cfg.shift, UTC).isoformat()
                )
        self.assertIn("budget 15.0000", log.getvalue())
        self.assertIn("No order sent", log.getvalue())
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()

    def test_under_minimum_explains_budget(self):
        self.api.account.equity = 3000.0
        self.api.info.trade_tick_value = 100.0
        with (
            DemoClient(CFG, self.api) as client,
            patch.object(Runner, "run", Runner.poll),
            self.assertLogs("xau", level="WARNING") as logs,
        ):
            run_demo(client, self.data, start=True, execution_test=True)
        output = " ".join(logs.output)
        self.assertIn("budget 15.0000 | minimum 0.01 lot risks", output)
        self.assertNotIn("invalid stops", output)
        self.api.order_send.assert_not_called()

    def test_stop_failure_is_distinct(self):
        self.api.info.trade_stops_level = 10000
        with (
            DemoClient(CFG, self.api) as client,
            patch.object(Runner, "run", Runner.poll),
            self.assertLogs("xau", level="WARNING") as logs,
        ):
            run_demo(client, self.data, start=True, execution_test=True)
        output = " ".join(logs.output)
        self.assertIn("Skipped invalid stops", output)
        self.assertNotIn("Skipped sizing", output)
        self.api.order_send.assert_not_called()

    def test_normal_threshold_blocks_weak_signal(self):
        with DemoClient(CFG, self.api) as client, patch.object(Runner, "run", Runner.poll):
            run_demo(client, self.data, start=True)
        self.model.predict_proba.assert_called_once()
        self.api.order_send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
