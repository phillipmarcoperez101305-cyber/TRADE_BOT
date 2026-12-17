"""Closed-candle V4 setups and execution rules shared by replay and MT5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Settings
from mt5_client import Contract
from v2_model import BAR, SIDE, Policy, design, signals

SETUPS = ("trend", "pullback")
KEYS = {f"{name} {kind}": (side, kind) for side, name in SIDE.items() for kind in SETUPS}


def entries(bars: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """H1 and H4 must agree. An M15 recovery after touching its mean is a pullback."""
    x = design(bars, cfg)
    up = x.ready & (x.h1 == 1) & (x.h4 == 1)
    down = x.ready & (x.h1 == -1) & (x.h4 == -1)
    x["regime"] = np.select([up, down], ["bullish", "bearish"], default="sideways")
    mean = x.close.rolling(20).mean()
    # Include only touches made before the signal candle.
    touch_low = (x.low <= mean).shift(1).rolling(3).max().eq(1)
    touch_high = (x.high >= mean).shift(1).rolling(3).max().eq(1)
    consecutive = x.index.to_series().diff(3) == 3 * BAR
    buy = up & (x.ret_1 > 0) & (x.close > mean) & consecutive
    sell = down & (x.ret_1 < 0) & (x.close < mean) & consecutive
    recovery = (buy & touch_low & (x.close > x.high.shift(1))) | (
        sell & touch_high & (x.close < x.low.shift(1))
    )
    continuation = (buy & (x.ret_4 > 0)) | (sell & (x.ret_4 < 0))
    x["setup"] = np.select([recovery, continuation], ["pullback", "trend"], default="none")
    x["direction"] = np.where((x.setup != "none"), x.h1, 0)
    return x


def broker_quotes(
    x: pd.DataFrame, cfg: Settings, spec: Contract, stress: bool = False
) -> pd.DataFrame:
    """Use the last spread or the prior same-hour 75th percentile, whichever is larger."""
    out = x.copy()
    hour = out.index.tz_convert(cfg.broker_timezone).hour
    typical = out.spread.groupby(hour).transform(
        lambda s: s.shift(1).rolling(80, min_periods=12).quantile(0.75)
    )
    previous = out.spread.shift(1)
    points = np.maximum(previous, typical.fillna(previous)).clip(lower=1)
    out["cost_points"] = np.ceil(points * (1.25 if stress else 1.0))
    for key in ("open", "high", "low"):
        out["ask_" + key] = out[key] + out.cost_points * spec.point
    out["ask_close"] = out.close + out.spread * spec.point * (1.25 if stress else 1.0)
    out["ask_high"] = np.maximum(out.ask_high,out.ask_close)
    out["ask_low"] = np.minimum(out.ask_low,out.ask_close)
    return out


def decisions(x: pd.DataFrame, enabled: list[str], policy: Policy) -> np.ndarray:
    """Apply the same calibrated win probability and directional edge rules as V3."""
    out = np.zeros(len(x), dtype=int)
    candidates = signals(x, {s: policy.floor for s in SIDE}, policy)
    for key in enabled:
        side, kind = KEYS[key]
        out[(candidates == side) & (x.setup.to_numpy() == kind)] = side
    return out


def tighten(
    side: int,
    entry: float | np.ndarray,
    old: float | np.ndarray,
    prior: float | np.ndarray,
    atr: float | np.ndarray,
    quote: float | np.ndarray,
    spec: Contract,
    cfg: Settings,
) -> float | np.ndarray:
    """Use the completed liquidation quote. Never move an existing stop away from price."""
    step = spec.tick_size
    gain = side * (prior - entry)
    cost = cfg.commission_per_lot * step / spec.tick_profit + cfg.slippage_points * spec.point
    flat = entry + side * cost
    # Round the break-even level toward profit, and the trail away from current price.
    be = side * np.ceil(side * flat / step - 1e-9) * step
    trail = side * np.floor(side * (prior - side * 1.25 * atr) / step + 1e-9) * step
    proposed = np.where(gain >= 1.5 * atr, side * np.maximum(side * be, side * trail), be)
    proposed = np.round(proposed, spec.digits)
    valid = (
        (atr > 0)
        & (gain >= atr)
        & (old > 0)
        & (proposed > 0)
        & (side * (proposed - old) >= step - 1e-9)
        & (side * (quote - proposed) >= max(step, spec.stops_points * spec.point) - 1e-9)
    )
    revised = np.where(valid, proposed, old)
    return float(revised) if revised.ndim == 0 else revised
