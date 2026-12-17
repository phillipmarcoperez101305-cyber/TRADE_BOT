"""XAU/USD M15 V4. Only run and start can enable orders on a verified MT5 demo."""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
from collections.abc import Callable
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pandas as pd

from bot import State, single_instance
from config import ROOT, Settings
from demo import DemoClient, DemoSafetyError
from features import build_features
from mt5_client import BrokerError, UncertainExecution
from train import save
from v2 import V2Runner, launch_model, settings, status
from v2_model import BAR, Policy, probabilities
from v2_review import export
from v2_risk import history
from v4_research import (
    MODEL,
    OUTPUT,
    fit,
    load_v4,
    months,
    validate,
    validation_summary,
)
from v4_strategy import decisions, entries, tighten

log = logging.getLogger("xau.v4")


def verify_account(client: DemoClient, data: dict) -> None:
    """Require the same demo login, server and contract used for this run."""
    account = client.call("account_info")
    if (account.login, account.server, account.currency, client.symbol) != (
        data["login"],
        data["server"],
        data["currency"],
        data["symbol"],
    ):
        raise DemoSafetyError("The demo account or instrument differs from training.")
    spec = client.contract()
    for key in (
        "point",
        "tick_size",
        "volume_min",
        "volume_max",
        "volume_step",
        "digits",
        "hedging",
    ):
        if getattr(spec, key) != data["contract"][key]:
            raise DemoSafetyError(f"Broker contract changed ({key}). Retrain first.")


class V4Runner(V2Runner):
    """Manage only xau-v4 positions and refuse any entry following a failed replay."""

    validate_model = staticmethod(validate)
    require_qualification = True
    version = "V4"
    order_comment = "xau-v4"
    logger = log

    def __init__(self, client: DemoClient, data: dict, state: State):
        super().__init__(client, data, state)
        verify_account(client, data)
        self.rejection_reasons = self.validate_model(data, self.cfg, self.policy)
        self.blocked = bool(self.rejection_reasons) and self.require_qualification
        self.managed = None
        self.signal = 0
        if self.blocked and not self.cfg.dry_run:
            raise DemoSafetyError(f"{self.version} did not pass the final broker checks.")

    def forecast(self) -> tuple[int, float]:
        self.signal = 0
        stamp = self.closed.index[-1]
        if stamp <= self.data["cutoff"]:
            log.info("Waiting for a new candle after %s", self.data["cutoff"])
            return 0, 0.0
        frame = entries(self.closed, self.cfg).tail(1)
        if not frame.ready.iat[0]:
            log.info("Hold | incomplete M15, H1 or H4 history")
            return 0, 0.0
        scored = probabilities(frame, self.data["models"])
        self.signal = int(
            decisions(scored, [] if self.blocked else self.data["selected"], self.policy)[0]
        )
        log.info(
            "V4 %s | %s | setup %s | Buy %.4f Sell %.4f | spread %.1f | side %+d%s",
            stamp,
            frame.regime.iat[0],
            frame.setup.iat[0],
            scored.p_buy.iat[0],
            scored.p_sell.iat[0],
            frame.spread.iat[0],
            self.signal,
            " | rejected in testing" if self.blocked else "",
        )
        return self.signal, float(frame.atr_14.iat[0])

    def guard(self, request: dict) -> None:
        if "position" not in request:
            if self.blocked or self.signal == 0:
                raise BrokerError(f"No qualified {self.version} setup")
        else:
            if not any(
                p.ticket == request["position"] and p.comment == self.order_comment
                for p in self.client.exposure()[0]
            ):
                raise BrokerError(f"{self.version} exit ownership changed.")
        super().guard(request)

    def adjust(self, p: Any, prior: float, atr: float) -> None:
        """Submit an SLTP change only after checking identity, direction, SL and TP again."""
        api = self.client.api
        spec = self.client.contract()
        side = 1 if p.type == api.POSITION_TYPE_BUY else -1
        tick = self.tick()
        quote = tick.bid if side == 1 else tick.ask
        if (
            p.comment != self.order_comment
            or p.symbol != self.client.symbol
            or p.magic != self.cfg.magic_number
        ):
            raise DemoSafetyError("Stop update ownership mismatch.")
        if not (p.sl > 0 and p.tp > 0 and math.isfinite(atr) and atr > 0):
            raise DemoSafetyError("Review missing protection or invalid ATR in MT5.")
        new = tighten(side, p.price_open, p.sl, prior, atr, quote, spec, self.cfg)
        if side * (new - p.sl) <= 0:
            return
        request = dict(
            action=api.TRADE_ACTION_SLTP,
            symbol=p.symbol,
            position=int(p.ticket),
            magic=self.cfg.magic_number,
            sl=float(new),
            tp=float(p.tp),
            comment=self.order_comment,
        )
        if self.cfg.dry_run:
            log.info("PAPER | would change SL %s to %s", p.sl, new)
            return

        def recheck(payload: dict) -> None:
            if payload != request or not self.fresh_bar():
                raise BrokerError("Changed or stale stop update")
            current = next((q for q in self.client.exposure()[0] if q.ticket == p.ticket), None)
            if current is None or any(
                getattr(current, k) != getattr(p, k)
                for k in (
                    "identifier",
                    "symbol",
                    "comment",
                    "magic",
                    "type",
                    "volume",
                    "price_open",
                    "sl",
                    "tp",
                )
            ):
                raise BrokerError("Position changed before stop update")
            info = self.client.call("symbol_info", p.symbol)
            live = self.tick()
            px = live.bid if side == 1 else live.ask
            freeze = getattr(info, "trade_freeze_level", 0) * spec.point
            if (
                not self.client.contract().valid_stops(side, live.bid, live.ask, new, p.tp)
                or min(abs(px - p.sl), abs(px - new), abs(px - p.tp)) <= freeze
            ):
                raise BrokerError("Stops inside broker restrictions")

        self.state.mark(str(request))
        try:
            self.client.submit(request, recheck)
        except UncertainExecution:
            raise
        except BrokerError:
            self.state.mark("")
            raise
        current = next(
            (q for q in self.client.exposure()[0] if q.identifier == p.identifier), None
        )
        if (
            current is None
            or current.ticket != p.ticket
            or current.comment != self.order_comment
            or not (
                math.isclose(current.sl, new, rel_tol=0, abs_tol=1e-8)
                and math.isclose(current.tp, p.tp, rel_tol=0, abs_tol=1e-8)
            )
        ):
            raise UncertainExecution("Stop update unconfirmed. Reconcile MT5 Trade and History.")
        self.state.mark("")
        log.info(
            f"Verified {self.version} stop | ticket %s | %s to %s | TP preserved %s",
            p.ticket,
            p.sl,
            new,
            p.tp,
        )

    def expire(self, positions: list, closed: pd.DataFrame) -> None:
        """Timeout first, then one stop decision per new continuous M15 candle."""
        current = [p for p in positions if p.symbol == self.client.symbol]
        if not current:
            return
        if len(current) != 1 or current[0].comment != self.order_comment:
            raise DemoSafetyError(f"Unexpected {self.version} exposure. Review Trade.")
        p = current[0]
        opened = pd.Timestamp(p.time - self.cfg.shift, unit="s", tz="UTC")
        if opened < closed.index[-self.cfg.horizon_bars] + BAR:
            super().expire(positions, closed)
            return
        key = (p.identifier, self.rollover)
        if (
            key == self.managed
            or not self.fresh_bar()
            or self.rollover != closed.index[-1] + BAR
            or opened >= self.rollover
        ):
            return
        self.managed = key
        atr = float(build_features(closed, self.cfg).atr_14.iat[-1])
        prior = float(closed.close.iat[-1])
        if p.type != self.client.api.POSITION_TYPE_BUY:
            prior += float(closed.spread.iat[-1]) * self.client.contract().point
        self.adjust(p, prior, atr)


def train(
    cfg: Settings,
    policy: Policy,
    *,
    version: str = "V4",
    trainer: Callable | None = None,
    destination: Path | None = None,
) -> dict:
    """Refuse to replace the deployed artifact during a running or unresolved session."""
    with DemoClient(cfg) as client:
        account = client.call("account_info")
        symbol = client.symbol
        if not any(tag in symbol.upper() for tag in ("XAUUSD", "GOLD")):
            raise DemoSafetyError("Select the broker's gold against USD contract.")
        key = hashlib.sha256(
            f"{account.server}/{account.login}/{cfg.magic_number}".encode()
        ).hexdigest()[:20]
        base = ROOT / "state" / f"{key}-live"
        with single_instance(base.with_suffix(".lock")):
            state = State(base.with_suffix(".sqlite"))
            try:
                own, orders, _ = client.exposure()
                if state.pending or own or orders:
                    raise DemoSafetyError(
                        "Pending request, order or strategy position. Review MT5 before training."
                    )
            finally:
                state.db.close()
            spec = client.contract()
            bars = client.history()
            cfg = replace(
                cfg, initial_equity=float(os.getenv(f"{version}_START_EQUITY") or account.balance)
            )
            print(
                f"{version} | {symbol} | {len(bars):,} closed M15 bars | {cfg.initial_equity:.2f} {account.currency}"
            )
            data = (trainer or fit)(
                bars, cfg, policy, spec, symbol, account.server, account.currency, account.login
            )
            verify_account(client, data)
            save(data, destination or MODEL)
            return data


def explain(data: dict) -> None:
    for line in validation_summary(data):
        print(line)
    if data["selected"]:
        print(f"Latest final test | {data['test_start']} to {data['cutoff']}")
        for row in data["evidence"]:
            if row["candidate"] != "portfolio":
                continue
            if not row["trades"]:
                print(
                    f"{row['cost']} | no completed trades. Win rate and profit factor undefined."
                )
                continue
            print(
                f"{row['cost']} | trades {row['trades']} | net {row['net_return']:.2%} | "
                f"PF {row['profit_factor']:.3f} | drawdown {row['max_drawdown']:.2%}"
            )
    else:
        print("No setups advanced to the last test. No portfolio performance to measure.")
    if data["reasons"]:
        print("V4 BLOCKED | " + " | ".join(data["reasons"]))
    else:
        print("V4 PASSED | " + ", ".join(data["selected"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action",
        choices=[
            "train",
            "report",
            "paper",
            "deals",
            "check",
            "start",
            "run",
            "acknowledge-reconciled",
        ],
    )
    action = parser.parse_args().action
    for name in ("logs", "state"):
        (ROOT / name).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "v4.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = settings("V4")
    policy = Policy.load()
    if action == "deals":
        with DemoClient(cfg) as client:
            status(client, policy, "V4", OUTPUT)
            closed = [t for t in history(client) if t.strategy == "V4"]
            export(months(closed, cfg.broker_timezone), OUTPUT / "demo_monthly.csv")
        return
    data = train(cfg, policy) if action in ("train", "run") else load_v4(cfg, policy)
    reasons = validate(data, cfg, policy)
    explain(data)
    if action in ("train", "report"):
        return
    if action == "run":
        action = "start"
    if action in ("start", "check") and reasons:
        raise DemoSafetyError("No orders sent. Final checks failed. Use v4.py paper to monitor.")
    if cfg.mt5_login and cfg.mt5_login != data["login"]:
        raise DemoSafetyError("Configured login differs from the V4 demo account.")
    pinned = replace(cfg, mt5_login=data["login"])
    launch_model(action, pinned, policy, data, V4Runner, OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Open positions remain in MT5. Check Trade.")
        raise SystemExit(130) from None
    except (BrokerError, DemoSafetyError, ValueError, OSError) as exc:
        raise SystemExit(f"V4 stopped. {exc}") from None
    except Exception:
        log.exception("V4 stopped")
        raise SystemExit(1) from None
