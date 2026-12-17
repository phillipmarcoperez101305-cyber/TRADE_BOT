"""Demo-only MT5 launcher. No order transmission unless --start is specified."""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from typing import Any

from backtest import load_artifact
from bot import Runner, State, single_instance
from config import ROOT, Settings, load_settings
from features import WARMUP
from mt5_client import BrokerError, MT5Client, UncertainExecution

log = logging.getLogger("xau.demo")


class DemoSafetyError(RuntimeError):
    """A permanent account mismatch must halt the runner, including during reconnects."""


class DemoClient(MT5Client):
    """Require a demo account at initialization, on reconnect and just before each send."""

    def _raw(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "order_send":
            if self.cfg.dry_run or not self.cfg.mt5_login:
                raise DemoSafetyError("Demo order transmission is disabled.")
            # Recheck even if the account changed after the normal order preflight.
            self._verify()
        result = super()._raw(name, *args, **kwargs)
        if name == "account_info":
            mode = getattr(self.api, "ACCOUNT_TRADE_MODE_DEMO", None)
            if mode is None or getattr(result, "trade_mode", None) != mode:
                raise DemoSafetyError(
                    "Select a DEMO account in MT5. Real, contest and unknown modes are blocked."
                )
            if self.identity and (result.login, result.server) != self.identity:
                raise DemoSafetyError("MT5 account or server changed. Demo stopped.")
            if self.cfg.mt5_login and result.login != self.cfg.mt5_login:
                raise DemoSafetyError("MT5_LOGIN does not match the connected demo account.")
        return result


def demo_settings(cfg: Settings, login: int, execution_test: bool) -> Settings:
    """Build in-memory demo settings only after verifying the connected account."""
    if not cfg.dry_run:
        raise DemoSafetyError("Keep DRY_RUN=True in .env and the shell when using demo.py.")
    if not login or (cfg.mt5_login and cfg.mt5_login != login):
        raise DemoSafetyError("Unexpected demo login.")
    return replace(
        cfg,
        mt5_login=login,
        dry_run=False,
        max_open_trades=1,
        risk_per_trade=min(cfg.risk_per_trade, 0.005),
        min_probability=1 / 3 if execution_test else cfg.min_probability,
    )


def run_demo(
    client: DemoClient,
    data: dict,
    *,
    start: bool = False,
    execution_test: bool = False,
    acknowledge: bool = False,
    runner_type: type[Runner] = Runner,
) -> None:
    """Validate the terminal and model before allowing the existing Runner to poll."""
    if (execution_test and (not start or runner_type is not Runner)) or (acknowledge and start):
        raise DemoSafetyError("Invalid demo action.")
    account = client.call("account_info")
    cfg = client.cfg
    if not cfg.dry_run:
        raise DemoSafetyError("Keep DRY_RUN=True. Only demo.py --start may arm this session.")
    if (client.symbol, account.server, account.currency) != (
        data["symbol"],
        data["server"],
        data["currency"],
    ):
        raise DemoSafetyError(
            "Model and demo symbol, server or currency differ. Check MT5 and the training data."
        )
    log.info(
        "DEMO verified | %s | login ending %s | %s %s",
        account.server,
        str(account.login)[-4:],
        client.symbol,
        cfg.mt5_timeframe,
    )
    # Use bot.py's execution lock and state so the two entry points cannot race
    # or bypass an unresolved order on the same account and magic number.
    key = hashlib.sha256(
        f"{account.server}/{account.login}/{cfg.magic_number}".encode()
    ).hexdigest()[:20]
    base = ROOT / "state" / f"{key}-live"
    base.parent.mkdir(exist_ok=True)
    with single_instance(base.with_suffix(".lock")):
        state = State(base.with_suffix(".sqlite"))
        try:
            if acknowledge:
                if not state.pending:
                    raise DemoSafetyError("No unresolved submission to acknowledge.")
                log.warning("Operator acknowledged reconciliation of %s", state.pending)
                state.mark("")
                return
            if state.pending:
                raise UncertainExecution(
                    "Review MT5 Trade and History and reconcile the pending request "
                    f"before using --acknowledge-reconciled. Request: {state.pending}"
                )
            terminal = client.call("terminal_info")
            if not terminal.trade_allowed or terminal.tradeapi_disabled:
                raise DemoSafetyError(
                    "Enable Algo Trading and clear 'Disable automated trading via external "
                    "Python API' in MT5 Tools > Options > Expert Advisors."
                )
            if not (account.trade_allowed and account.trade_expert):
                raise DemoSafetyError("This demo login does not allow automated trading.")
            spec = client.contract()
            if (spec.point, spec.tick_size) != (
                data["contract"]["point"],
                data["contract"]["tick_size"],
            ):
                raise DemoSafetyError(
                    "Model and demo price grids differ. Check contract settings."
                )
            client.fillings(client.call("symbol_info", client.symbol))
            _, current = client.recent(WARMUP)
            tick = Runner(client, data, state).tick()
            if not -2 <= time.time() - current.timestamp() < cfg.seconds:
                raise DemoSafetyError(
                    "Candle clock mismatch. Check MT5_TIMESTAMP_SHIFT_HOURS and the current chart."
                )
            log.info(
                "Quote age %.1fs | spread %.1f points | limit %d",
                time.time() - (tick.time - cfg.shift),
                (tick.ask - tick.bid) / spec.point,
                cfg.max_spread_points,
            )
            if not start:
                log.info("DEMO CHECK PASSED. Order transmission is off.")
                if runner_type is Runner:
                    log.info("Use --start to run the original demo.")
                else:
                    log.info("Use v2.py paper to log the strategy without sending orders.")
                return
            client.cfg = demo_settings(cfg, account.login, execution_test)
            try:
                runner = runner_type(client, data, state)
                if runner_type is Runner:
                    log.warning(
                        "DEMO ORDERS ENABLED | risk %.2f%% | max positions 1 | minimum probability %.4f | %s",
                        client.cfg.risk_per_trade * 100,
                        client.cfg.min_probability,
                        "execution test" if execution_test else "configured threshold",
                    )
                runner.run()
            finally:
                client.cfg = cfg
        finally:
            state.db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--start", action="store_true", help="Enable MT5 demo orders for this process."
    )
    action.add_argument(
        "--acknowledge-reconciled",
        action="store_true",
        help="Clear a pending marker only after manual account reconciliation, then exit.",
    )
    parser.add_argument(
        "--execution-test",
        action="store_true",
        help="With --start only, allow any winning directional class at 1/3 probability.",
    )
    args = parser.parse_args()
    if args.execution_test and not args.start:
        parser.error("--execution-test requires --start")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "bot.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = load_settings()
    if not cfg.dry_run:
        raise DemoSafetyError(
            "Set DRY_RUN=True in .env and the shell before using the demo launcher."
        )
    data = load_artifact(cfg)
    client = DemoClient(cfg)
    try:
        with client:
            run_demo(
                client,
                data,
                start=args.start,
                execution_test=args.execution_test,
                acknowledge=args.acknowledge_reconciled,
            )
    except DemoSafetyError:
        if client.identity is None:
            client.shutdown()
        raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Existing demo positions remain open. Check MT5 Trade.")
    except (BrokerError, DemoSafetyError, OSError, ValueError) as exc:
        log.error("Demo stopped. %s", exc)
        raise SystemExit(1) from None
    except Exception:
        log.exception("Demo stopped")
        raise SystemExit(1) from None
