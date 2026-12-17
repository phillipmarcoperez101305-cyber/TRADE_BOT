"""Reproduce a held-out backtest offline from a trusted training artifact."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from config import MODEL, Settings, load_settings
from features import FEATURES, ask_prices, decisions
from mt5_client import Contract

FORMAT = 1


@dataclass
class Position:
    side: int
    price: float
    sl: float
    tp: float
    lots: float
    opened: int


@dataclass
class Report:
    trades: int
    win_rate: float
    profit_factor: float
    max_drawdown: float
    net_return: float
    sharpe: float
    final_equity: float

    def __str__(self) -> str:
        return (
            f"Trades {self.trades:,} | Win rate {self.win_rate:.2%} | "
            f"Profit factor {self.profit_factor:.3f} | Max drawdown {self.max_drawdown:.2%}\n"
            f"Net return {self.net_return:.2%} | Annualized daily Sharpe {self.sharpe:.3f} | "
            f"Ending equity {self.final_equity:,.2f}"
        )


def load_artifact(cfg: Settings, path: Path = MODEL) -> dict[str, Any]:
    """Joblib unpickles executable data. Use only a locally trained model."""
    if not path.exists():
        raise FileNotFoundError(f"Run train.py first. Missing {path}")
    data = joblib.load(path)
    if (
        data["format"] != FORMAT
        or data["features"] != FEATURES
        or data["signature"] != cfg.signature()
    ):
        raise ValueError("Feature schema or target settings changed. Retrain the model.")
    if not data["test"].index[0] > data["calibration_label_end"]:
        raise ValueError("Invalid calibration/test boundary")
    return data


class SimulationEvents(Protocol):
    """Optional observer and entry guard. It never sees future prices."""

    def closed(
        self, position: Position, price: float, when: pd.Timestamp, net: float, reason: str
    ) -> None: ...
    def allow(self, when: pd.Timestamp, equity: float) -> bool: ...
    def mark(self, when: pd.Timestamp, equity: float) -> None: ...


def simulate(
    test: pd.DataFrame,
    signals: np.ndarray,
    cfg: Settings,
    spec: Contract,
    *,
    events: SimulationEvents | None = None,
    adjust: Callable | None = None,
    open_positions: list[Position] | None = None,
) -> Report:
    """Act on the prior close. Supply an output list to mark open paper trades without liquidation."""
    if (
        len(test) < 2
        or len(test) != len(signals)
        or not test.index.is_unique
        or not test.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid test alignment")
    local = test.index.tz_convert(cfg.broker_timezone)
    times = test.index
    op, high, low, close, spreads, atr = (
        test[k].to_numpy() for k in ("open", "high", "low", "close", "spread", "atr_14")
    )
    ask_open, ask_high, ask_low, ask_close = ask_prices(test, spec)
    slip = cfg.slippage_points * spec.point
    balance = peak = day_peak = cfg.initial_equity
    drawdown = 0.0
    locked = False
    day = None
    daily = {}
    realized: list[float] = []
    positions: list[Position] = []

    def mark(bid: float, ask: float) -> float:
        return balance + sum(
            spec.pnl(p.side * ((bid if p.side == 1 else ask) - p.price), p.lots)
            - cfg.commission_per_lot * p.lots
            for p in positions
        )

    bar = pd.Timedelta(seconds=cfg.seconds)

    def settle(p: Position, price: float, when: pd.Timestamp, reason: str) -> None:
        nonlocal balance
        change = p.side * (price - p.price)
        net = spec.pnl(change, p.lots) - p.lots * cfg.commission_per_lot
        realized.append(net)
        balance += net
        positions.remove(p)
        if events is not None:
            events.closed(p, price, when, net, reason)

    def observe(equity: float) -> None:
        nonlocal peak, drawdown, day_peak, locked
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        day_peak = max(day_peak, equity)
        locked |= equity <= 0 or equity <= day_peak * (1 - cfg.daily_max_drawdown)

    for i in range(1, len(test)):
        bid, ask = op[i], ask_open[i]
        if local[i].date() != day:
            day, day_peak, locked = local[i].date(), mark(bid, ask), False
        for p in positions.copy():
            quote = bid if p.side == 1 else ask
            if p.side * (quote - p.sl) <= 0:
                settle(p, quote - p.side * slip, times[i], "gap stop")
            elif p.side * (quote - p.tp) >= 0:
                settle(p, p.tp, times[i], "gap target")
            elif i - p.opened >= cfg.horizon_bars:
                settle(p, quote - p.side * slip, times[i], "timeout")
            elif adjust is not None and times[i] - times[i - 1] == bar:
                # The old stop handles the opening gap. Only then can a change take effect.
                prior = close[i - 1] if p.side == 1 else ask_close[i - 1]
                p.sl = float(adjust(p.side, p.price, p.sl, prior, atr[i - 1], quote, spec, cfg))
        equity = mark(bid, ask)
        observe(equity)
        side = int(signals[i - 1])
        contiguous = times[i] - times[i - 1] == bar
        if (
            side
            and not locked
            and contiguous
            and cfg.in_session(local[i].hour)
            and spreads[i - 1] <= cfg.max_spread_points
            and ask - bid <= cfg.max_spread_points * spec.point + 1e-10
            and atr[i - 1] > 0
            and len(positions) < (cfg.max_open_trades if spec.hedging else 1)
            and (events is None or events.allow(times[i], equity))
        ):
            price = (ask if side == 1 else bid) + side * slip
            sl, tp = spec.levels(side, price, atr[i - 1], cfg)
            lots = spec.lots(equity, abs(price - sl), cfg)
            if lots and spec.valid_stops(side, bid, ask, sl, tp):
                positions.append(Position(side, price, sl, tp, lots, i))
        for p in positions.copy():
            worst = low[i] if p.side == 1 else ask_high[i]
            best = high[i] if p.side == 1 else ask_low[i]
            if p.side * (worst - p.sl) <= 0:
                settle(p, p.sl - p.side * slip, times[i] + bar, "stop")
            elif p.side * (best - p.tp) >= 0:
                settle(p, p.tp, times[i] + bar, "target")
            elif i == len(test) - 1 and open_positions is None:
                settle(
                    p,
                    (close[i] if p.side == 1 else ask_close[i]) - p.side * slip,
                    times[i] + bar,
                    "end",
                )
        ending = mark(close[i], ask_close[i])
        observe(ending)
        daily[day] = ending
        if events is not None:
            events.mark(times[i] + bar, ending)
        if ending <= 0:
            break
    if open_positions is not None:
        open_positions[:] = positions
    series = pd.Series([cfg.initial_equity, *daily.values()], dtype=float).pct_change().dropna()
    sd = series.std()
    sharpe = float(math.sqrt(252) * series.mean() / sd) if sd > 0 else math.nan
    gains = sum(x for x in realized if x > 0)
    losses = -sum(x for x in realized if x < 0)
    factor = gains / losses if losses else (math.inf if gains else math.nan)
    return Report(
        len(realized),
        sum(x > 0 for x in realized) / len(realized) if realized else 0.0,
        factor,
        drawdown,
        ending / cfg.initial_equity - 1,
        sharpe,
        ending,
    )


def evaluate(data: dict, cfg: Settings) -> Report:
    test = data["test"]
    print(
        f"{data['symbol']} {cfg.mt5_timeframe} | {test.index[0]} through {test.index[-1]} | {data['currency']}"
    )
    signals, _ = decisions(data["model"], test, cfg)
    return simulate(test, signals, cfg, Contract(**data["contract"]))


def main() -> None:
    cfg = load_settings()
    print(evaluate(load_artifact(cfg), cfg))


if __name__ == "__main__":
    main()
