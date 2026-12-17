"""Causal XAU/USD M15 breakouts and retests. Scores are independent by direction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Settings
from features import _weighted
from v2_model import BAR, NAMES, SIDE, Policy, design, probabilities

SETUPS = ("breakout", "retest")
KEYS = {f"{name} {kind}": (side, kind) for side, name in SIDE.items() for kind in SETUPS}
SESSIONS = ("London", "New York", "Overlap", "Other")
FEATURES = NAMES + [
    "adx14",
    "atr_ratio",
    "to_support",
    "to_resistance",
    "london",
    "new_york",
    "break_side",
    "retest_side",
]


def session_flags(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Map entry instants to weekday 08:00-17:00 local windows, including DST."""

    def active(zone: str) -> np.ndarray:
        wall = index.tz_convert(zone)
        return (wall.dayofweek < 5) & (wall.hour >= 8) & (wall.hour < 17)

    london, ny = active("Europe/London"), active("America/New_York")
    session = np.select([london & ny, london, ny], ["Overlap", "London", "New York"], "Other")
    return pd.DataFrame(
        dict(london=london.astype(int), new_york=ny.astype(int), session=session), index=index
    )


def adx14(x: pd.DataFrame) -> pd.Series:
    """Wilder smoothing with 420-observation finite tails for training/live parity."""
    up, down = x.high.diff(), -x.low.diff()
    plus = _weighted(up.where((up > down) & (up > 0), 0), 1 / 14, 420)
    minus = _weighted(down.where((down > up) & (down > 0), 0), 1 / 14, 420)
    # The common true-range divisor cancels in the ratio.
    denom = plus + minus
    dx = (100 * (plus - minus).abs() / denom.where(denom > 1e-12)).where(denom > 1e-12, 0)
    return _weighted(dx, 1 / 14, 420).clip(0, 100).where(denom.shift(420).notna())


def levels(x: pd.DataFrame) -> pd.DataFrame:
    """Freeze each breakout's prior 20-bar level and ATR for up to eight more closes."""
    x = x.copy()
    atr = x.atr_14.shift(1)
    x["resistance"] = x.high.shift(1).rolling(20).max()
    x["support"] = x.low.shift(1).rolling(20).min()
    x["to_support"] = (x.close - x.support) / atr
    x["to_resistance"] = (x.resistance - x.close) / atr
    continuous = x.index.to_series().diff(20) == BAR * 20
    up = continuous & (x.close > x.resistance + 0.1 * atr)
    down = continuous & (x.close < x.support - 0.1 * atr)
    x["break_side"] = np.select([up, down], [1, -1], 0)
    event = up | down
    level = x.resistance.where(up, x.support).where(event)
    # An opposite breakout or gap cancels the prior level. One retest per event.
    group = (event | (x.index.to_series().diff() != BAR)).cumsum()
    anchor = level.groupby(group).ffill(limit=8)
    width = atr.where(event).groupby(group).ffill(limit=8)
    side = x.break_side.where(event).groupby(group).ffill(limit=8)
    distance = side * (x.close - anchor)
    invalid = (distance < -0.15 * width).groupby(group).cummax()
    touch = side * (x.low.where(side == 1, x.high) - anchor)
    bounce = (
        ~event
        & ~invalid
        & (distance > 0.1 * width)
        & touch.between(-0.25 * width, 0.15 * width)
        & (side * (x.close - x.open) > 0)
    )
    first = bounce & (bounce.groupby(group).cumsum() == 1)
    x["retest_side"] = side.where(first, 0).astype(int)
    x["level"] = anchor.where(event | first)
    x["setup"] = np.select([event, first], SETUPS, "none")
    return x


def entries(bars: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Compute decisions at M15 close for the following open, with no future prices."""
    x = levels(design(bars, cfg))
    sessions = session_flags(x.index + BAR)
    sessions.index = x.index
    x = x.join(sessions)
    x["adx14"] = adx14(x)
    x["atr_ratio"] = x.atr_relative / x.atr_relative.shift(1).rolling(96).median()
    x["ready"] &= np.isfinite(x[FEATURES]).all(axis=1)
    x["trend"] = np.where(x.ready & (x.h1 == x.h4), x.h1, 0)
    x["regime"] = np.select([x.trend == 1, x.trend == -1], ["bullish", "bearish"], "sideways")
    x["pattern"] = x.break_side + x.retest_side
    x["direction"] = np.where(
        (x.pattern == x.trend) & (x.adx14 >= 20) & x.atr_ratio.between(0.5, 2), x.pattern, 0
    )
    return x


def score(x: pd.DataFrame, models: dict) -> pd.DataFrame:
    return probabilities(x, models, features=FEATURES)


def decisions(x: pd.DataFrame, enabled: list[str], policy: Policy) -> np.ndarray:
    """Only the model for the observed pattern's own side can qualify that entry."""
    out = np.zeros(len(x), dtype=int)
    for name in enabled:
        side, kind = KEYS[name]
        prob = x["p_" + SIDE[side].lower()]
        use = (
            x.ready
            & (x.direction == side)
            & (x.setup == kind)
            & (x.spread_ok > 0)
            & prob.between(policy.floor, 1)
        )
        out[use.to_numpy()] = side
    return out


def technical(x: pd.DataFrame) -> np.ndarray:
    """Price-rule benchmark. This path never qualifies an MT5 order."""
    return np.where(x.ready & (x.spread_ok > 0), x.direction, 0)
