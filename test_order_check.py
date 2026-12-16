"""Regression tests for MT5 order request dispatch. No terminal or orders required."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

from demo import DemoClient
from mt5_client import APIError, BrokerError, UncertainExecution, check_demo_order
from test_project import CFG, FakeAPI


class TestOrderCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.api = api = FakeAPI()
        api.ACCOUNT_TRADE_MODE_DEMO = 0
        api.account.trade_mode = 0
        self.client = self.enterContext(DemoClient(CFG, api))
        self.enterContext(patch("mt5_client.time.time", return_value=api.now + 1))
        self.payload = dict(
            action=api.TRADE_ACTION_DEAL,
            symbol=self.client.symbol,
            type=api.ORDER_TYPE_SELL,
            price=2000.0,
            volume=0.01,
            sl=2002.0,
            tp=1997.0,
        )

    def test_check_only(self) -> None:
        with patch("builtins.print") as out:
            check_demo_order(self.client)
            out.assert_called_once_with("ORDER CHECK PASSED. No order sent.")
        self.api.order_check.assert_called_once()
        (payload,) = self.api.order_check.call_args.args
        self.assertEqual(payload["volume"], self.api.info.volume_min)
        self.assertEqual(payload["type"], self.api.ORDER_TYPE_SELL)
        self.assertLess(payload["tp"], payload["price"])
        self.assertGreater(payload["sl"], payload["price"])
        self.api.order_send.assert_not_called()

    def test_non_demo_refused(self) -> None:
        from mt5_client import MT5Client

        self.api.account.trade_mode = 2
        with MT5Client(CFG, self.api) as client, self.assertRaisesRegex(BrokerError, "DEMO"):
            check_demo_order(client)
        self.api.order_check.assert_not_called()
        self.api.order_send.assert_not_called()

    def named_only(self, mismatch: bool = False) -> None:
        def check(*args, **kwargs):
            if args:
                return None
            if mismatch:
                kwargs["volume"] = 1.0
            return NS(retcode=0, comment="Done", request=NS(**kwargs))

        self.api.last_error.return_value = (-2, "Unnamed arguments not allowed")
        self.api.order_check.side_effect = check
        self.client.cfg = replace(CFG, dry_run=False, mt5_login=42)

    def test_exact_error_falls_back_only_on_preflight(self) -> None:
        self.named_only()
        self.client.submit(self.payload, lambda req: None)
        self.assertEqual(self.api.order_check.call_count, 2)
        self.api.initialize.assert_called_once()
        self.api.order_send.assert_called_once_with(**self.payload, type_filling=0)
        self.assertEqual(self.api.order_check.call_args, self.api.order_send.call_args)

    def test_mismatched_echo_blocked(self) -> None:
        self.named_only(mismatch=True)
        with self.assertRaisesRegex(BrokerError, "did not confirm volume"):
            self.client.submit(self.payload, lambda req: None)
        self.api.order_send.assert_not_called()

    def test_other_bad_parameter_does_not_retry(self) -> None:
        self.api.last_error.return_value = (-2, 'Invalid "volume" argument')
        self.api.order_check.return_value = None
        with self.assertRaisesRegex(APIError, "volume"):
            self.client.checked(self.payload)
        self.api.initialize.assert_called_once()
        self.api.order_check.assert_called_once()
        self.api.order_send.assert_not_called()

    def test_unknown_send_never_replayed(self) -> None:
        self.named_only()
        self.api.order_send.return_value = None
        with self.assertRaises(UncertainExecution):
            self.client.submit(self.payload, lambda req: None)
        self.api.order_send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
