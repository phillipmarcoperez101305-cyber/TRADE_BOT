"""Train, evaluate, inspect history and run the M15 strategy on MT5 demo accounts."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pandas as pd

from bot import Runner, State, single_instance
from config import ROOT, Settings, load_settings
from demo import DemoClient, DemoSafetyError, run_demo
from mt5_client import BrokerError, Contract
from train import save
from v2_model import MODEL, Policy, design, probabilities, signals
from v2_review import (
    OUTPUT,
    describe,
    evaluate_v2,
    export,
    fit_v2,
    load_v2,
    trade_table,
)
from v2_risk import history, report_sides, restriction

log = logging.getLogger("xau.v2")


def settings(version: str = "V2") -> Settings:
    cfg = load_settings()
    if not cfg.dry_run or cfg.mt5_timeframe != "M15":
        raise DemoSafetyError(
            f"{version} requires DRY_RUN=True and MT5_TIMEFRAME=M15. Check the shell and .env."
        )
    return replace(cfg, risk_per_trade=min(cfg.risk_per_trade, 0.005), max_open_trades=1)


def train(cfg: Settings, policy: Policy) -> None:
    """Capture one immutable historical snapshot, then disconnect before fitting."""
    with DemoClient(cfg) as client:
        account = client.call("account_info")
        symbol = client.symbol
        spec = client.contract()
        bars = client.history()
        equity = float(os.getenv("V2_START_EQUITY") or account.balance)
    print(f"{len(bars):,} closed candles | {bars.index[0]} to {bars.index[-1]}")
    cfg = replace(cfg, initial_equity=equity)
    data = fit_v2(bars, cfg, policy, spec, symbol, account.server, account.currency)
    evaluate_v2(data, cfg, policy)
    save(data, MODEL)
    print(f"Saved {MODEL}. No trading process was started.")


def verify_model(client: DemoClient, data: dict) -> None:
    account = client.call("account_info")
    spec = client.contract()
    if (client.symbol, account.server, account.currency, spec.point, spec.tick_size) != (
        data["symbol"],
        data["server"],
        data["currency"],
        data["contract"]["point"],
        data["contract"]["tick_size"],
    ):
        raise DemoSafetyError(
            "Check symbol, server, currency and price grid against the selected model."
        )


class V2Runner(Runner):
    """Share the V1 transport, exposure lock, order journal and broker-side exits."""

    version = "V2"
    logger = log
    order_comment = "xau-v2"

    def __init__(self, client: DemoClient, data: dict, state: State):
        if not isinstance(client, DemoClient):
            raise DemoSafetyError(f"{self.version} requires a demo-only client.")
        super().__init__(client, data, state)
        self.policy = Policy(**data["policy"])
        with state.db:
            state.db.execute("CREATE TABLE IF NOT EXISTS v2_open (position INTEGER PRIMARY KEY)")

    def on_reconciled(self, request: dict, result: Any) -> None:
        super().on_reconciled(request, result)
        if "position" not in request:
            with self.state.db:
                self.state.db.execute(
                    "INSERT OR IGNORE INTO v2_open VALUES (?)", (int(result.order),)
                )

    def protection(self) -> str:
        """Require final account history before a subsequent entry, even after restart."""
        account = self.account()
        if self.state.locked:
            return "daily stop latched"
        trades = history(self.client)
        waiting = {row[0] for row in self.state.db.execute("SELECT position FROM v2_open")}
        if waiting:
            confirmed = waiting.intersection(t.position for t in trades)
            with self.state.db:
                self.state.db.executemany(
                    "DELETE FROM v2_open WHERE position=?", [(p,) for p in confirmed]
                )
            if waiting - confirmed:
                return "waiting for a completed MT5 position and final deal history"
        reason = restriction(
            trades, pd.Timestamp.now(tz="UTC"), account.balance, self.cfg, self.policy
        )
        if reason.startswith("daily net loss"):
            self.state.latch()
        return reason

    def eligible(self, spec: Contract) -> bool:
        if not super().eligible(spec):
            return False
        reason = self.protection()
        if reason:
            self.logger.warning("No entry | %s", reason)
            return False
        return True

    def expire(self, positions: list, closed: pd.DataFrame) -> None:
        # A previous version may have placed a trade under the same magic number.
        # Never take over or close such a trade.
        current = [p for p in positions if p.symbol == self.client.symbol]
        if any(p.comment != self.order_comment for p in current):
            raise DemoSafetyError(
                "An earlier or unrelated position shares the magic number. Review MT5 Trade."
            )
        super().expire(current, closed)

    def forecast(self) -> tuple[int, float]:
        self.signal = 0
        bar = self.closed.index[-1]
        if bar <= self.data["cutoff"]:
            self.logger.info(
                "Waiting for a candle after the training snapshot ending %s", self.data["cutoff"]
            )
            return 0, 0.0
        frame = design(self.closed, self.cfg).tail(1)
        row = frame.iloc[0]
        if not row.ready:
            self.logger.info(
                "Hold | missing complete H1/H4 candle or indicator history at %s", bar
            )
            return 0, 0.0
        scored = probabilities(frame, self.data["models"])
        side = int(signals(scored, self.data["thresholds"], self.policy)[0])
        self.logger.info(
            f"{self.version} bar %s | M15 %+d H1 %+d H4 %+d | Buy %.4f Sell %.4f | spread_ok=%s | side=%+d",
            bar,
            row.m15,
            row.h1,
            row.h4,
            scored.p_buy.iat[0],
            scored.p_sell.iat[0],
            bool(row.spread_ok),
            side,
        )
        if not side:
            if not row.direction:
                self.logger.info(
                    "Hold | M15 momentum and confirmed H1/H4 trends disagree or are neutral"
                )
            elif self.data["thresholds"][int(row.direction)] is None:
                self.logger.info("Hold | direction disabled in validation")
            else:
                self.logger.info("Hold | probability, edge or spread filter")
        self.signal = side
        return side, float(row.atr_14)

    def guard(self, request: dict) -> None:
        if "position" not in request:
            side = 1 if request["type"] == self.client.api.ORDER_TYPE_BUY else -1
            if side != getattr(self, "signal", 0):
                raise BrokerError(f"Entry does not match the confirmed {self.version} signal.")
        super().guard(request)

    @classmethod
    def execution_thresholds(cls, data: dict) -> dict:
        """Return thresholds for this runner without changing the saved test decision."""
        return data["thresholds"]

    def run(self) -> None:
        self.logger.warning(
            f"{self.version} %s | risk %.2f%% | one position | %s",
            "PAPER ONLY" if self.cfg.dry_run else "DEMO ORDERS ENABLED",
            self.cfg.risk_per_trade * 100,
            describe(self.execution_thresholds(self.data)),
        )
        super().run()


def status(
    client: DemoClient, policy: Policy, version: str = "V2", folder: Path = OUTPUT
) -> None:
    """Report realized results for the configured magic including earlier versions."""
    account = client.call("account_info")
    trades = history(client)
    print(
        f"{client.symbol} | {account.currency} | last 90 days | magic {client.cfg.magic_number} | all versions"
    )
    report_sides(trades)
    print(f"{version} only | opening deal tagged xau-{version.lower()}")
    report_sides([t for t in trades if t.strategy == version])
    print(
        "Loss controls:",
        restriction(trades, pd.Timestamp.now(tz="UTC"), account.balance, client.cfg, policy)
        or "no active loss cooldown or realized loss limit",
    )
    print("The account equity stop and position checks also apply at entry.")
    export(trade_table(trades), folder / "demo_closed.csv")


def launch(command: str, cfg: Settings, policy: Policy) -> None:
    data = load_v2(cfg, policy)
    if command == "report":
        evaluate_v2(data, cfg, policy)
        return
    launch_model(command, cfg, policy, data, V2Runner, OUTPUT)


def launch_model(
    command: str,
    cfg: Settings,
    policy: Policy,
    data: dict,
    runner_type: type[V2Runner],
    folder: Path,
) -> None:
    """Keep the account lock and outstanding execution state shared by demo versions."""
    version = runner_type.version
    with DemoClient(cfg) as client:
        verify_model(client, data)
        floors = runner_type.execution_thresholds(data)
        print(f"{version} | " + describe(floors))
        if command == "acknowledge-reconciled":
            run_demo(client, data, acknowledge=True)
            return
        if command == "paper":
            # Shares the existing paper marker, entirely separate from order execution.
            account = client.call("account_info")
            key = hashlib.sha256(
                f"{account.server}/{account.login}/{cfg.magic_number}".encode()
            ).hexdigest()[:20]
            base = ROOT / "state" / f"{key}-paper"
            with single_instance(base.with_suffix(".lock")):
                state = State(base.with_suffix(".sqlite"))
                try:
                    runner_type(client, data, state).run()
                finally:
                    state.db.close()
            return
        own, orders, _ = client.exposure()
        if orders or any(
            p.symbol != client.symbol or p.comment != runner_type.order_comment for p in own
        ):
            raise DemoSafetyError(
                "Prior positions or orders still use this magic. Check MT5 Trade before switching."
            )
        if not own:
            status(client, policy, version, folder)
        if all(t is None for t in floors.values()):
            print("No new entries allowed. Validation did not qualify either side.")
            if command == "start" and not own:
                raise DemoSafetyError(
                    f"Use {version.lower()}.py paper to observe signals. Neither direction qualified."
                )
        run_demo(client, data, start=command == "start", runner_type=runner_type)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action",
        nargs="?",
        default="check",
        choices=["train", "report", "deals", "check", "paper", "start", "acknowledge-reconciled"],
    )
    args = parser.parse_args()
    for folder in ("logs", "state"):
        (ROOT / folder).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "v2.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = settings()
    policy = Policy.load()
    if args.action == "train":
        train(cfg, policy)
    elif args.action == "deals":
        with DemoClient(cfg) as client:
            status(client, policy)
    else:
        launch(args.action, cfg, policy)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Check MT5 Trade. Open positions remain open.")
    except (BrokerError, DemoSafetyError, ValueError, OSError) as exc:
        log.error("V2 stopped. %s", exc)
        raise SystemExit(1) from None
    except Exception:
        log.exception("V2 stopped")
        raise SystemExit(1) from None
