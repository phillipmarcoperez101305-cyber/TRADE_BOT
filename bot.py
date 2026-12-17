"""One-second MT5 runner. Run one instance per strategy/account."""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from backtest import load_artifact
from config import ROOT, load_settings
from features import FEATURES, WARMUP, build_features, decisions
from mt5_client import BrokerError, Contract, MT5Client, UncertainExecution

log = logging.getLogger("xau")


@contextmanager
def single_instance(path: Path) -> Iterator[None]:
    """Hold an OS file lock. The OS releases it even after abnormal termination."""
    with path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class State:
    """Durable candle watermark, broker-day equity peak and in-flight submission marker."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS strategy(
           id INTEGER PRIMARY KEY CHECK(id=1), day TEXT, peak REAL, locked INTEGER,
           candle INTEGER, pending TEXT)""")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO strategy VALUES (1,'',0,0,0,'')")
        self.day, self.peak, self.locked, self.candle, self.pending = self.db.execute(
            "SELECT day,peak,locked,candle,pending FROM strategy"
        ).fetchone()

    def observe(self, day: str, equity: float, limit: float) -> bool:
        if not math.isfinite(equity):
            raise BrokerError("Invalid account equity")
        if day < self.day:
            raise BrokerError("Broker day moved backwards. Verify system time.")
        peak = max(self.peak, equity) if day == self.day else equity
        locked = bool(
            (self.locked and day == self.day) or equity <= 0 or equity <= peak * (1 - limit)
        )
        if (day, peak, locked) != (self.day, self.peak, self.locked):
            with self.db:
                self.db.execute("UPDATE strategy SET day=?,peak=?,locked=?", (day, peak, locked))
            if locked and (day != self.day or not self.locked):
                log.critical(
                    "Daily equity stop latched day=%s peak=%.2f equity=%.2f", day, peak, equity
                )
            self.day, self.peak, self.locked = day, peak, locked
        return locked

    def latch(self) -> None:
        """Keep new entries disabled for the remainder of the observed broker day."""
        if not self.day:
            raise BrokerError("Observe equity before latching the daily stop")
        with self.db:
            self.db.execute("UPDATE strategy SET locked=1")
        self.locked = True

    def claim(self, stamp: int) -> bool:
        """Persist before inference. On crashes a skipped trade is safer than a duplicate."""
        if stamp <= self.candle:
            return False
        with self.db:
            self.db.execute("UPDATE strategy SET candle=?", (stamp,))
        self.candle = stamp
        return True

    def mark(self, pending: str) -> None:
        with self.db:
            self.db.execute("UPDATE strategy SET pending=?", (pending,))
        self.pending = pending


class Runner:
    order_comment = "xau-ml"

    def __init__(self, client: MT5Client, data: dict, state: State):
        self.client, self.cfg, self.data, self.state = client, client.cfg, data, state
        self.zone = ZoneInfo(self.cfg.broker_timezone)
        self.last_exposure = None
        self.paper_expired: set[int] = set()
        self.rollover: pd.Timestamp | None = None

    def account(self) -> Any:
        account = self.client.call("account_info")
        self.state.observe(
            datetime.now(self.zone).date().isoformat(),
            account.equity,
            self.cfg.daily_max_drawdown,
        )
        return account

    def tick(self) -> Any:
        tick = self.client.call("symbol_info_tick", self.client.symbol)
        age = time.time() - (tick.time - self.cfg.shift)
        if not -2 <= age <= self.cfg.max_quote_age_seconds or not (
            0 < tick.bid <= tick.ask < math.inf
        ):
            raise BrokerError(f"Stale or invalid bid/ask, quote age {age:.1f}s")
        return tick

    def eligible(self, spec: Contract) -> bool:
        own, orders, foreign = self.client.exposure()
        if orders or len(own) >= self.cfg.max_open_trades:
            return False
        return spec.hedging or not (foreign or any(p.symbol == self.client.symbol for p in own))

    def fresh_bar(self) -> bool:
        if self.rollover is None:
            return False
        age = time.time() - self.rollover.timestamp()
        return 0 <= age <= min(self.cfg.max_entry_delay_seconds, self.cfg.seconds - 1)

    def guard(self, request: dict) -> None:
        """Recheck after order_check, including any reconnect during validation."""
        api = self.client.api
        tick = self.tick()
        spec = self.client.contract()
        if "position" in request:
            positions = self.client.exposure()[0]
            if not any(
                p.ticket == request["position"]
                and p.symbol == self.client.symbol
                and p.volume == request["volume"]
                and p.type != request["type"]
                for p in positions
            ):
                raise BrokerError("Position changed before exit")
            return
        account = self.account()
        side = 1 if request["type"] == api.ORDER_TYPE_BUY else -1
        price = tick.ask if side == 1 else tick.bid
        if (
            not self.eligible(spec)
            or self.state.locked
            or not self.fresh_bar()
            or not self.cfg.in_session(datetime.now(self.zone).hour)
            or tick.ask - tick.bid > self.cfg.max_spread_points * spec.point + 1e-10
            or abs(price - request["price"]) > self.cfg.deviation_points * spec.point + 1e-10
            or not spec.valid_stops(side, tick.bid, tick.ask, request["sl"], request["tp"])
            or request["volume"] > spec.lots(account.equity, abs(price - request["sl"]), self.cfg)
        ):
            raise BrokerError("Entry conditions changed during preflight")

    def execute(self, side: int, price: float, volume: float, **extra: Any) -> None:
        api = self.client.api
        request = dict(
            action=api.TRADE_ACTION_DEAL,
            symbol=self.client.symbol,
            volume=float(volume),
            type=api.ORDER_TYPE_BUY if side == 1 else api.ORDER_TYPE_SELL,
            price=float(price),
            deviation=self.cfg.deviation_points,
            magic=self.cfg.magic_number,
            comment=self.order_comment,
            type_time=api.ORDER_TIME_GTC,
            **extra,
        )
        if self.cfg.dry_run:
            log.info("DRY_RUN would submit %s", request)
            return
        self.state.mark(str(request))
        try:
            result = self.client.submit(request, self.guard)
        except UncertainExecution:
            raise
        except BrokerError:
            # Preflight failed before order_send was called.
            self.state.mark("")
            raise
        own, orders, _ = self.client.exposure()
        if "position" in request:
            confirmed = not any(p.ticket == request["position"] for p in own)
        else:
            confirmed = any(
                p.symbol == self.client.symbol
                and p.type == request["type"]
                and math.isclose(p.volume, request["volume"])
                and math.isclose(p.sl, request["sl"], abs_tol=1e-8)
                and math.isclose(p.tp, request["tp"], abs_tol=1e-8)
                and p.identifier == result.order
                for p in own
            )
        if not confirmed or orders:
            raise UncertainExecution(
                "Unexpected post-trade exposure. Review positions and deals."
            )
        self.on_reconciled(request, result)
        self.state.mark("")
        log.info("Reconciled order=%s deal=%s", result.order, result.deal)

    def on_reconciled(self, request: dict, result: Any) -> None:
        """Record proof of execution before clearing the pending submission marker."""
        log.info(
            "Verified %s order=%s", "exit" if "position" in request else "entry", result.order
        )

    def expire(self, positions: list, closed: pd.DataFrame) -> None:
        """Close only the strategy's exact tickets after H observed trading bars."""
        boundary = closed.index[-self.cfg.horizon_bars] + pd.Timedelta(seconds=self.cfg.seconds)
        for p in positions:
            if p.symbol != self.client.symbol or p.ticket in self.paper_expired:
                continue
            if p.time - self.cfg.shift >= boundary.timestamp():
                continue
            side = -1 if p.type == self.client.api.POSITION_TYPE_BUY else 1
            tick = self.tick()
            self.execute(
                side, tick.bid if side == -1 else tick.ask, p.volume, position=int(p.ticket)
            )
            if self.cfg.dry_run:
                self.paper_expired.add(p.ticket)

    def forecast(self) -> tuple[int, float]:
        """Return the side and ATR for the completed, already claimed signal bar."""
        cfg = self.cfg
        x = build_features(self.closed, cfg).tail(1)
        if x[FEATURES].isna().any().any():
            raise BrokerError("Insufficient feature warm-up")
        signals, probs = decisions(self.data["model"], x, cfg)
        side = int(signals[0])
        log.info(
            "Signal bar=%s side=%+d confidence=%.5f spread_ok=%s",
            x.index[0],
            side,
            probs[0],
            bool(x.spread_ok.iat[0]),
        )
        return side, float(x.atr_14.iat[0])

    def poll(self) -> None:
        if self.state.pending:
            raise UncertainExecution("Unresolved submission in state database")
        self.account()
        own, orders, foreign = self.client.exposure()
        summary = (
            [(p.ticket, p.volume, p.sl, p.tp) for p in own],
            [o.ticket for o in orders],
            [p.ticket for p in foreign],
        )
        if summary != self.last_exposure:
            log.info("Reconciled positions, orders, foreign tickets %s", summary)
            self.last_exposure = summary
        _, current = self.client.recent(1)
        new_bar = current != self.rollover
        if not new_bar and not any(p.symbol == self.client.symbol for p in own):
            return
        if new_bar:
            closed, current = self.client.recent(WARMUP)
            self.rollover = current
            self.closed = closed
        if not orders and own:
            self.expire(own, self.closed)
        stamp = int(self.closed.index[-1].timestamp())
        if not self.state.claim(stamp):
            return
        cfg = self.cfg
        if (
            current - self.closed.index[-1] != pd.Timedelta(seconds=cfg.seconds)
            or not self.fresh_bar()
        ):
            log.info("Skipped stale or non-contiguous candle %s", self.closed.index[-1])
            return
        side, atr = self.forecast()
        if (
            not side
            or self.state.locked
            or not cfg.in_session(current.tz_convert(self.zone).hour)
        ):
            return
        spec = self.client.contract()
        if not self.eligible(spec):
            log.info("Entry blocked by exposure or risk checks")
            return
        tick = self.tick()
        if tick.ask - tick.bid > cfg.max_spread_points * spec.point + 1e-10:
            log.info("Spread exceeds limit")
            return
        price = tick.ask if side == 1 else tick.bid
        if not math.isfinite(atr) or atr <= 0:
            log.warning("Skipped invalid ATR %.6f", atr)
            return
        sl, tp = spec.levels(side, price, atr, cfg)
        account = self.account()
        distance = abs(price - sl)
        volume = spec.lots(account.equity, distance, cfg)
        valid = spec.valid_stops(side, tick.bid, tick.ask, sl, tp)
        if not volume:
            log.warning(
                "Skipped sizing | equity %.2f %s | budget %.4f | minimum %.8g lot risks %.4f | "
                "ATR %.6f | stop distance %.6f | entry %s | SL %s",
                account.equity,
                account.currency,
                account.equity * cfg.risk_per_trade,
                spec.volume_min,
                float(spec.loss_per_lot(distance, cfg)) * spec.volume_min,
                atr,
                distance,
                price,
                sl,
            )
        if not valid:
            log.warning(
                "Skipped invalid stops | bid %s | ask %s | SL %s | TP %s | required distance %.8f",
                tick.bid,
                tick.ask,
                sl,
                tp,
                max(spec.tick_size, spec.stops_points * spec.point),
            )
        if not volume or not valid:
            return
        if not self.state.locked and self.fresh_bar():
            self.execute(side, price, volume, sl=sl, tp=tp)

    def run(self) -> None:
        while True:
            start = time.monotonic()
            try:
                self.poll()
            except UncertainExecution:
                raise
            except BrokerError:
                if self.state.pending:
                    raise
                log.exception("Poll failed")
            time.sleep(max(0, 1 - (time.monotonic() - start)))


def main() -> None:
    for folder in ("logs", "state"):
        (ROOT / folder).mkdir(exist_ok=True)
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
    data = load_artifact(cfg)
    with MT5Client(cfg) as client:
        account = client.call("account_info")
        if (
            client.symbol != data["symbol"]
            or account.server != data["server"]
            or account.currency != data["currency"]
        ):
            raise BrokerError("Model symbol, server or account currency differs. Retrain.")
        spec = client.contract()
        if (
            spec.point != data["contract"]["point"]
            or spec.tick_size != data["contract"]["tick_size"]
        ):
            raise BrokerError("Point or tick size changed. Retrain.")
        mode = "paper" if cfg.dry_run else "live"
        key = hashlib.sha256(
            f"{account.server}/{account.login}/{cfg.magic_number}".encode()
        ).hexdigest()[:20]
        base = ROOT / "state" / f"{key}-{mode}"
        with single_instance(base.with_suffix(".lock")):
            state = State(base.with_suffix(".sqlite"))
            try:
                log.info(
                    "Mode=%s state=%s.sqlite broker time=%s",
                    mode,
                    base,
                    datetime.now(ZoneInfo(cfg.broker_timezone)),
                )
                if state.pending:
                    if sys.argv[1:] == ["--acknowledge-reconciled"]:
                        log.warning("Operator acknowledged reconciliation of %s", state.pending)
                        state.mark("")
                        return
                    raise UncertainExecution(f"Reconcile previous submission: {state.pending}")
                if sys.argv[1:]:
                    raise SystemExit("No pending submission to acknowledge or invalid argument")
                Runner(client, data, state).run()
            finally:
                state.db.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped by operator")
    except Exception:
        log.exception("Bot stopped")
        raise SystemExit(1) from None
