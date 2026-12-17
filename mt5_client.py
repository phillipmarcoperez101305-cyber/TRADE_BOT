"""MT5 transport and broker-aware order construction. No terminal needed for simulation."""

from __future__ import annotations

import importlib
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Self

import pandas as pd

from config import Settings

log = logging.getLogger(__name__)


class BrokerError(RuntimeError):
    """Terminal, account or trade validation failure."""


class APIError(BrokerError):
    def __init__(self, method: str, code: int, reason: str = ""):
        self.method, self.code, self.reason = method, code, reason
        detail = f"{method} failed ({code})"
        if reason:
            detail += f" {reason}"
        if code == -3:
            detail += (
                " MT5 reported insufficient memory. Close unused charts, set Max bars in "
                "chart to 50000, restart MT5, and show your exact MT5_SYMBOL in Market Watch."
            )
        super().__init__(detail)


class UncertainExecution(BrokerError):
    """Submission may have reached the server. Never automatically replay it."""


@dataclass(frozen=True)
class Contract:
    point: float
    tick_size: float
    tick_loss: float
    tick_profit: float
    volume_min: float
    volume_max: float
    volume_step: float
    digits: int
    stops_points: int
    hedging: bool

    @classmethod
    def read(cls, info: Any, hedging: bool) -> Contract:
        """Read the current tick values in account currency per lot."""
        result = cls(
            info.point,
            info.trade_tick_size,
            getattr(info, "trade_tick_value_loss", 0) or info.trade_tick_value,
            getattr(info, "trade_tick_value_profit", 0) or info.trade_tick_value,
            info.volume_min,
            info.volume_max,
            info.volume_step,
            info.digits,
            info.trade_stops_level,
            hedging,
        )
        if (
            any(
                not math.isfinite(x) or x <= 0
                for x in (
                    result.point,
                    result.tick_size,
                    result.tick_loss,
                    result.tick_profit,
                    result.volume_min,
                    result.volume_max,
                    result.volume_step,
                )
            )
            or result.volume_min > result.volume_max
        ):
            raise BrokerError(
                "Invalid contract or tick value. Check Market Watch and currency conversion quotes."
            )
        return result

    def loss_per_lot(self, distance: float, cfg: Settings) -> Decimal:
        """Stop loss in account currency per lot including slippage and commission."""
        # Subtracting two quoted floats can turn e.g. 14.97 into 14.970000000000255.
        # Remove representational noise only near a valid quoted price increment.
        quoted = round(distance, self.digits)
        if quoted > 0 and abs(distance - quoted) <= min(1e-10, self.tick_size * 1e-6):
            distance = quoted
        slip = Decimal(str(self.point)) * cfg.slippage_points
        ticks = (Decimal(str(distance)) + slip) / Decimal(str(self.tick_size))
        return ticks * Decimal(str(self.tick_loss)) + Decimal(str(cfg.commission_per_lot))

    def lots(self, equity: float, distance: float, cfg: Settings) -> float:
        """Round risk down. Reject a trade if its minimum lot would exceed the budget."""
        if (
            not math.isfinite(equity)
            or not math.isfinite(distance)
            or equity <= 0
            or distance <= 0
        ):
            return 0.0
        loss = self.loss_per_lot(distance, cfg)
        budget = Decimal(str(equity)) * Decimal(str(cfg.risk_per_trade))
        minimum = Decimal(str(self.volume_min))
        step = Decimal(str(self.volume_step))
        maximum = Decimal(str(self.volume_max))
        remaining = budget - minimum * loss
        if remaining < 0:
            return 0.0
        steps = min((maximum - minimum) // step, remaining // (step * loss))
        return float(minimum + steps * step)

    def levels(self, side: int, price: float, atr: float, cfg: Settings) -> tuple[float, float]:
        """Round barriers outwards to the tradable tick grid."""
        unit = Decimal(str(self.tick_size))

        def snap(offset: float) -> float:
            ticks = Decimal(str(price + offset)) / unit
            mode = ROUND_CEILING if offset > 0 else ROUND_FLOOR
            return round(float(ticks.to_integral_value(rounding=mode) * unit), self.digits)

        return snap(-side * atr * cfg.sl_atr), snap(side * atr * cfg.tp_atr)

    def valid_stops(self, side: int, bid: float, ask: float, sl: float, tp: float) -> bool:
        reference = bid if side == 1 else ask
        return (
            min(sl, tp) > 0
            and min(side * (reference - sl), side * (tp - reference))
            >= max(self.tick_size, self.stops_points * self.point) - 1e-10
        )

    def pnl(self, change: float, lots: float) -> float:
        return (
            change / self.tick_size * (self.tick_profit if change >= 0 else self.tick_loss) * lots
        )


def rates_frame(rates: Any, cfg: Settings) -> pd.DataFrame:
    """Normalize MT5 seconds to an ascending, unique UTC opening-time index."""
    df = pd.DataFrame(rates)
    if df.empty:
        raise BrokerError("No rates returned")
    df.index = pd.to_datetime(df.pop("time") - cfg.shift, unit="s", utc=True)
    df = df.loc[~df.index.duplicated(keep="last")].sort_index()
    return df[["open", "high", "low", "close", "spread"]].astype(float)


class MT5Client:
    """Pin one terminal account and symbol across bounded reconnect attempts."""

    def __init__(self, cfg: Settings, api: Any = None):
        self.cfg = cfg
        self.api = api if api is not None else importlib.import_module("MetaTrader5")
        self.symbol = ""
        self.identity: tuple[int, str] | None = None
        self.tf = cfg.timeframe(self.api)

    def _error(self, action: str) -> tuple[int, str]:
        try:
            code, message = self.api.last_error()
        except Exception as exc:  # noqa: BLE001 - preserve the original transport failure
            code, message = -1, str(exc)
        log.error("%s last_error=(%s, %s)", action, code, message)
        return code, str(message)

    def _raw(self, name: str, *args: Any, **kwargs: Any) -> Any:
        try:
            method = getattr(self.api, name)
            # Native extensions can distinguish a null keyword pointer from an
            # empty kwargs dict. A positional TradeRequest must travel alone.
            result = method(*args, **kwargs) if kwargs else method(*args)
        except Exception as exc:
            self._error(name)
            raise BrokerError(f"{name}: {exc}") from exc
        if result is False or (result is None and name != "shutdown"):
            code, reason = self._error(name)
            raise APIError(name, code, reason)
        return result

    def shutdown(self) -> None:
        try:
            self._raw("shutdown")
        except BrokerError:
            log.exception("Terminal shutdown failed")

    def __enter__(self) -> Self:
        self.connect()
        try:
            candidates = [self.cfg.mt5_symbol]
            if self.cfg.mt5_symbol.upper() in ("XAUUSD", "XAUUSDM", "GOLD"):
                candidates += ["XAUUSD", "XAUUSDm", "GOLD"]
            # Request only relevant symbols. A full broker catalog can be very large.
            group = ",".join(dict.fromkeys(candidates))
            names = {x.name.casefold(): x for x in self.call("symbols_get", group=group)}
            for name in dict.fromkeys(candidates):
                info = names.get(name.casefold())
                if info is not None:
                    if not info.visible:
                        log.info("Adding %s to Market Watch", info.name)
                        self.call("symbol_select", info.name, True)
                    self.symbol = info.name
                    log.info("Using %s on %s", self.symbol, self.identity)
                    return self
            raise BrokerError(
                f"No matching gold symbol among {candidates}. Set MT5_SYMBOL explicitly."
            )
        except Exception:
            self.shutdown()
            raise

    def __exit__(self, *args: object) -> None:
        self.shutdown()

    def _verify(self) -> Any:
        if not self._raw("terminal_info").connected:
            self._error("terminal offline")
            raise BrokerError("Terminal offline")
        account = self._raw("account_info")
        key = (account.login, account.server)
        if (self.identity and key != self.identity) or (
            self.cfg.mt5_login and account.login != self.cfg.mt5_login
        ):
            raise BrokerError("Unexpected account or server")
        self.identity = key
        return account

    def connect(self) -> None:
        for attempt in range(4):
            try:
                args = (self.cfg.mt5_path,) if self.cfg.mt5_path else ()
                self._raw("initialize", *args, timeout=15000)
                self._verify()
                if self.symbol and not self._raw("symbol_info", self.symbol).visible:
                    self._raw("symbol_select", self.symbol, True)
                return
            except BrokerError as exc:
                if isinstance(exc, APIError) and exc.code == -3:
                    self.shutdown()
                    raise
                log.exception("Connection attempt %d failed", attempt + 1)
                self.shutdown()
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Retry reads and preflights. An ambiguous send always requires reconciliation."""
        if name == "order_send":
            raise ValueError("Use submit for non-idempotent calls")
        for attempt in range(3):
            try:
                account = self._verify()
                if name == "account_info":
                    return account
                return self._raw(name, *args, **kwargs)
            except BrokerError as exc:
                # Reconnecting cannot fix invalid arguments or allocation failures.
                if isinstance(exc, APIError) and exc.code in (-2, -3):
                    raise
                if attempt == 2:
                    raise
                self.connect()
        raise AssertionError("unreachable")

    def contract(self) -> Contract:
        account = self.call("account_info")
        return Contract.read(
            self.call("symbol_info", self.symbol),
            account.margin_mode == self.api.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        )

    def recent(self, count: int) -> tuple[pd.DataFrame, pd.Timestamp]:
        """Discard the changing candle. Its opening timestamp alone identifies rollover."""
        raw = self.call("copy_rates_from_pos", self.symbol, self.tf, 0, count + 1)
        frame = rates_frame(raw, self.cfg)
        if len(frame) < count + 1:
            raise BrokerError(f"Load at least {count + 1} unique bars in the terminal")
        return frame.iloc[:-1].copy(), frame.index[-1]

    def _anchor(self, pos: int) -> int | None:
        """Probe history depth. MT5 can report no history or an invalid index at its edge."""
        for attempt in range(3):
            try:
                self._verify()
                bars = self._raw("copy_rates_from_pos", self.symbol, self.tf, pos, 1)
                return int(bars[0]["time"]) if len(bars) else None
            except BrokerError as exc:
                if isinstance(exc, APIError) and exc.code == -3:
                    raise
                if (
                    pos
                    and isinstance(exc, APIError)
                    and exc.method == "copy_rates_from_pos"
                    and exc.code in (-4, -2)
                ):
                    return None
                if attempt == 2:
                    raise
                self.connect()
        raise AssertionError("unreachable")

    def _range(self, start: int, end: int) -> pd.DataFrame:
        """Require both endpoints so silent truncation cannot pass unnoticed."""
        raw = self.call(
            "copy_rates_range",
            self.symbol,
            self.tf,
            datetime.fromtimestamp(start, UTC),
            datetime.fromtimestamp(end, UTC),
        )
        if not len(raw) or raw[0]["time"] != start or raw[-1]["time"] != end:
            raise BrokerError("Truncated history chunk")
        return rates_frame(raw, self.cfg)

    def history(self, chunk: int = 8192) -> pd.DataFrame:
        """Download the full terminal-visible series. Verify contiguous positions per chunk."""
        for attempt in range(3):
            newest = self._anchor(0)
            if newest is None:
                raise BrokerError("Open a chart and synchronize history first")
            try:
                return self._snapshot(newest, chunk)
            except BrokerError:
                if attempt == 2 or newest == self._anchor(0):
                    raise
                log.warning("A candle opened during the download. Refreshing the snapshot.")
        raise AssertionError("unreachable")

    def _snapshot(self, newest: int, chunk: int) -> pd.DataFrame:
        """Read one consistent set of relative positions across overlapping chunks."""
        if chunk < 2:
            raise ValueError("Chunk size must be >= 2")
        limit = int(self.call("terminal_info").maxbars)
        upper = limit if limit > 0 else 2**31 - 1
        lo, hi = 0, min(chunk, upper)
        while hi < upper and self._anchor(hi) is not None:
            lo, hi = hi, min(upper, hi * 2)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._anchor(mid) is None:
                hi = mid
            else:
                lo = mid
        log.info("Found %d visible bars including forming bar", lo + 1)
        frames = []
        end_pos = 0
        while end_pos < lo:
            size = min(chunk, lo - end_pos)
            while True:
                start, end = self._anchor(end_pos + size), self._anchor(end_pos)
                if start is None or end is None:
                    raise BrokerError("History changed. Synchronize chart and retry.")
                try:
                    part = self._range(start, end)
                    if len(part) != size + 1:
                        raise BrokerError("Unexpected number of bars in range")
                    frames.append(part)
                    break
                except BrokerError:
                    if size <= 1:
                        raise
                    size //= 2
                    log.warning("Retrying smaller chunk of %d intervals", size)
            end_pos += size
        if not frames:
            raise BrokerError("Insufficient history")
        bars = pd.concat(frames).sort_index()
        bars = bars[~bars.index.duplicated(keep="first")]
        cutoff = pd.Timestamp(newest - self.cfg.shift, unit="s", tz="UTC")
        bars = bars.loc[:cutoff]
        if bars.index[-1] != cutoff or len(bars) < lo + 1:
            raise BrokerError("Bar rollover or missing history during download. Retry training.")
        return bars.iloc[:-1].copy()

    def exposure(self) -> tuple[list[Any], list[Any], list[Any]]:
        """Return all strategy positions, active orders, and foreign positions on this symbol."""
        positions = self.call("positions_get")
        orders = self.call("orders_get")
        magic = self.cfg.magic_number
        return (
            [p for p in positions if p.magic == magic],
            [o for o in orders if o.magic == magic],
            [p for p in positions if p.symbol == self.symbol and p.magic != magic],
        )

    def fillings(self, info: Any) -> list[int]:
        """SYMBOL_FILLING flags are 1/2, unlike ORDER_FILLING enumeration values."""
        a = self.api
        choices = []
        for name, flag in (("FOK", 1), ("IOC", 2)):
            if info.filling_mode & getattr(a, "SYMBOL_FILLING_" + name, flag):
                choices.append(getattr(a, "ORDER_FILLING_" + name))
        if info.trade_exemode != a.SYMBOL_TRADE_EXECUTION_MARKET:
            choices.append(a.ORDER_FILLING_RETURN)
        if not choices:
            raise BrokerError("No supported deal filling policy")
        return choices

    def _check_payload(self, payload: dict) -> tuple[Any, bool]:
        """Probe only order_check. Never discover argument conventions by sending."""
        try:
            return self.call("order_check", payload), False
        except APIError as exc:
            if (
                exc.method != "order_check"
                or exc.code != -2
                or "unnamed arguments not allowed" not in exc.reason.lower()
            ):
                raise
        log.warning("MT5 rejected positional order_check. Checking named trade fields.")
        result = self.call("order_check", **payload)
        if result.retcode == 0:
            # In named mode, require the terminal to echo each checked parameter.
            # A successful check of defaults cannot authorize an unrelated order.
            echo = getattr(result, "request", None)
            for field, expected in payload.items():
                if getattr(echo, field, None) != expected:
                    raise BrokerError(
                        f"Named order_check did not confirm {field}. No order sent."
                    )
        return result, True

    def _preflight(self, request: dict) -> tuple[dict, bool]:
        """Bind a validated payload to its exact calling convention."""
        if "action" in request and request["action"] == getattr(
            self.api, "TRADE_ACTION_SLTP", None
        ):
            result, named = self._check_payload(request)
            log.info(
                "Stop check %s retcode=%s comment=%s", request, result.retcode, result.comment
            )
            if result.retcode != 0:
                self._error("SLTP check rejected")
                raise BrokerError(f"Stop check failed {result.retcode} {result.comment}")
            return request.copy(), named
        for mode in self.fillings(self.call("symbol_info", self.symbol)):
            payload = dict(request, type_filling=mode)
            result, named = self._check_payload(payload)
            log.info(
                "order_check request=%s retcode=%s comment=%s",
                payload,
                result.retcode,
                result.comment,
            )
            if result.retcode == 0:
                return payload, named
            self._error("order_check rejected")
            if result.retcode != self.api.TRADE_RETCODE_INVALID_FILL:
                raise BrokerError(f"Order check failed: {result.retcode} {result.comment}")
        raise BrokerError("All supported filling policies rejected")

    def checked(self, request: dict) -> dict:
        """Validate a trade request without sending it."""
        payload, _ = self._preflight(request)
        return payload

    def submit(self, request: dict, guard: Callable[[dict], None]) -> Any:
        """Perform the last preflight and submit exactly once, never on dry runs."""
        if self.cfg.dry_run:
            raise BrokerError("Sending disabled in dry run")
        checked, named = self._preflight(request)
        guard(checked.copy())
        account = self._verify()
        terminal = self._raw("terminal_info")
        if not (
            terminal.trade_allowed
            and not terminal.tradeapi_disabled
            and account.trade_allowed
            and account.trade_expert
        ):
            raise BrokerError("Terminal or account disallows algorithmic trading")
        try:
            if named:
                result = self._raw("order_send", **checked)
            else:
                result = self._raw("order_send", checked)
        except BrokerError as exc:
            raise UncertainExecution("Unknown order outcome. Inspect terminal history.") from exc
        log.info("order_send result=%s", result)
        if result.retcode != self.api.TRADE_RETCODE_DONE:
            self._error(f"order_send retcode={result.retcode}")
            raise UncertainExecution(
                f"Reconcile order before resuming: {result.retcode} {result.comment}"
            )
        return result


def check_demo_order(client: MT5Client) -> None:
    """Validate one minimum-volume demo Sell request. Never call submit or order_send."""
    from features import WARMUP, build_features

    api, cfg = client.api, client.cfg
    account = client.call("account_info")
    demo = getattr(api, "ACCOUNT_TRADE_MODE_DEMO", None)
    if not cfg.dry_run or demo is None or getattr(account, "trade_mode", None) != demo:
        raise BrokerError("Use a DEMO account and DRY_RUN=True for this check.")
    spec = client.contract()
    closed, _ = client.recent(WARMUP)
    atr = float(build_features(closed, cfg).atr_14.iat[-1])
    tick = client.call("symbol_info_tick", client.symbol)
    age = time.time() - (tick.time - cfg.shift)
    if not (-2 <= age <= cfg.max_quote_age_seconds and 0 < tick.bid <= tick.ask < math.inf):
        raise BrokerError("Quote stale or invalid. Run the check during market hours.")
    if not math.isfinite(atr) or atr <= 0:
        raise BrokerError("Missing closed-candle ATR.")
    sl, tp = spec.levels(-1, tick.bid, atr, cfg)
    if not spec.valid_stops(-1, tick.bid, tick.ask, sl, tp):
        raise BrokerError("Stop distances are invalid for this quote.")
    client.checked(
        {
            "action": api.TRADE_ACTION_DEAL,
            "symbol": client.symbol,
            "type": api.ORDER_TYPE_SELL,
            "price": float(tick.bid),
            "volume": float(spec.volume_min),
            "deviation": cfg.deviation_points,
            "sl": sl,
            "tp": tp,
            "type_time": api.ORDER_TIME_GTC,
            "magic": cfg.magic_number,
            "comment": "xau-ml",
        }
    )
    print("ORDER CHECK PASSED. No order sent.")


def explain_demo_sell(client: MT5Client, bar: str, equity: float | None = None) -> None:
    """Reconstruct the stop budget from a logged UTC candle, without order APIs."""
    from features import WARMUP, build_features

    cfg = replace(client.cfg, risk_per_trade=min(client.cfg.risk_per_trade, 0.005))
    account = client.call("account_info")
    mode = getattr(client.api, "ACCOUNT_TRADE_MODE_DEMO", None)
    if not cfg.dry_run or mode is None or getattr(account, "trade_mode", None) != mode:
        raise BrokerError("Use the demo account with DRY_RUN=True for this check.")
    when = pd.Timestamp(bar)
    if when.tz is None:
        raise BrokerError("Use the logged candle opening time including Z or +00:00.")
    when = when.tz_convert("UTC")
    _, current = client.recent(1)
    if when >= current:
        raise BrokerError("This candle is not closed.")
    end = int(when.timestamp()) + cfg.shift
    raw = client.call(
        "copy_rates_range",
        client.symbol,
        client.tf,
        datetime.fromtimestamp(end - 3 * WARMUP * cfg.seconds, UTC),
        datetime.fromtimestamp(end, UTC),
    )
    closed = rates_frame(raw, cfg).loc[:when].tail(WARMUP)
    if len(closed) < WARMUP or closed.index[-1] != when:
        raise BrokerError(
            "Signal candle or warm-up history unavailable. Check chart history and timezone."
        )
    atr = float(build_features(closed, cfg).atr_14.iat[-1])
    if not math.isfinite(atr) or atr <= 0:
        raise BrokerError("Invalid ATR on the signal candle.")
    spec = client.contract()
    # For on-grid prices the ATR stop distance is independent of entry price,
    # apart from rounding. Use the last closed bid as an estimate.
    bid = float(closed.close.iat[-1])
    sl, tp = spec.levels(-1, bid, atr, cfg)
    distance = abs(sl - bid)
    balance = account.equity if equity is None else equity
    if not math.isfinite(balance) or balance <= 0:
        raise BrokerError("Provide a positive equity amount.")
    volume = spec.lots(balance, distance, cfg)
    risk = spec.loss_per_lot(distance, cfg) * Decimal(str(spec.volume_min))
    print(
        f"Demo Sell estimate | {client.symbol} | {when} | ATR {atr:.6f} | stop distance {distance:.6f}"
    )
    print(
        f"Equity {balance:.2f} {account.currency} | budget {balance * cfg.risk_per_trade:.4f} | "
        f"estimated risk at {spec.volume_min:g} lot {risk:.4f}"
    )
    print("Sizing:", f"{volume:g} lot allowed" if volume else "below minimum volume")
    max_ask = bid + cfg.max_spread_points * spec.point
    zero_ok = spec.valid_stops(-1, bid, bid, sl, tp)
    max_ok = spec.valid_stops(-1, bid, max_ask, sl, tp)
    if zero_ok and max_ok:
        print("Stops: valid throughout the configured spread range.")
    elif not zero_ok and sl - bid < max(spec.tick_size, spec.stops_points * spec.point) - 1e-10:
        print("Stops: stop-loss too close even at zero spread.")
    else:
        print("Stops: need the original bid/ask to evaluate the broker limits.")
    print(
        "Uses the candle close and current contract. Original tick and equity were not logged. No order sent."
    )


def diagnostics(
    *, check_order: bool = False, sell_bar: str | None = None, equity: float | None = None
) -> None:
    """Print read-only account, time and contract checks without creating orders."""
    from zoneinfo import ZoneInfo

    from config import load_settings

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_settings()
    with MT5Client(cfg) as client:
        if sell_bar is not None:
            explain_demo_sell(client, sell_bar, equity)
            return
        if check_order:
            check_demo_order(client)
            return
        info = client.call("symbol_info", client.symbol)
        tick = client.call("symbol_info_tick", client.symbol)
        terminal = client.call("terminal_info")
        bars, rollover = client.recent(1)
        zone = ZoneInfo(cfg.broker_timezone)
        account = client.call("account_info")
        print(
            f"Symbol {client.symbol} | Account {account.login} {account.server} {account.currency}"
        )
        print(
            f"Max bars {terminal.maxbars} | Terminal trading {terminal.trade_allowed} | Python API blocked {terminal.tradeapi_disabled}"
        )
        print(f"Server clock from settings {datetime.now(zone)}")
        print(
            f"Forming open {rollover.tz_convert(zone)} | Closed open {bars.index[0].tz_convert(zone)}"
        )
        print(
            f"Quote age {time.time() - (tick.time - cfg.shift):.1f}s | Spread {(tick.ask - tick.bid) / info.point:.1f} points"
        )
        print(client.contract())
        print("Available deal policies", client.fillings(info))
        if not cfg.dry_run:
            print("WARNING DRY_RUN=False. bot.py can send orders.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Read-only MT5 checks.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--explain-sell",
        metavar="UTC_BAR",
        help="Estimate a closed demo Sell signal's stop risk without order APIs.",
    )
    parser.add_argument(
        "--equity",
        type=float,
        help="Use the approximate equity at signal time rather than current equity.",
    )
    actions.add_argument(
        "--check-order",
        action="store_true",
        help="Run order_check on a demo account. Does not send any order.",
    )
    args = parser.parse_args()
    if args.equity is not None and args.explain_sell is None:
        parser.error("--equity requires --explain-sell")
    try:
        diagnostics(check_order=args.check_order, sell_bar=args.explain_sell, equity=args.equity)
    except (BrokerError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
