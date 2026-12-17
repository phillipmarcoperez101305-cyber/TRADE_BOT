"""Independent win classifiers, closed higher-timeframe features and entry policy."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from config import ROOT, Settings
from features import FEATURES, WARMUP, ask_prices, build_features
from mt5_client import Contract

MODEL: Path = ROOT / "models" / "xau_v2.joblib"
SIDE = {1: "Buy", -1: "Sell"}
BAR = pd.Timedelta(minutes=15)
NAMES = FEATURES + ["h1_gap", "h1_slope", "h4_gap", "h4_slope", "m15_gap", "atr_relative"]
FORMAT = "xau-m15-dual-2.0"


@dataclass(frozen=True)
class Policy:
    """V2 safety and research settings, independent of V1's three-way threshold."""

    floor: float = 0.46
    edge: float = 0.01
    min_trades: int = 30
    losses: int = 2
    pause_hours: int = 4
    daily_loss: float = 0.015

    def __post_init__(self) -> None:
        if not 0.4 <= self.floor < 1 or not 0 <= self.edge < 1:
            raise ValueError("V2_MIN_PROBABILITY must be in [0.40,1) and V2_MIN_EDGE in [0,1).")
        if not 1 <= self.losses <= 20 or not 1 <= self.pause_hours <= 168 or self.min_trades < 10:
            raise ValueError("Bad V2 loss streak, cooldown or minimum validation trade count.")
        if not 0 < self.daily_loss < 1:
            raise ValueError("V2_DAILY_LOSS must be a positive fraction below 1.")

    @classmethod
    def load(cls) -> Policy:
        return cls(
            float(os.getenv("V2_MIN_PROBABILITY", "0.46")),
            float(os.getenv("V2_MIN_EDGE", "0.01")),
            int(os.getenv("V2_MIN_TRADES", "30")),
            int(os.getenv("V2_LOSS_STREAK", "2")),
            int(os.getenv("V2_COOLDOWN_HOURS", "4")),
            float(os.getenv("V2_DAILY_LOSS", "0.015")),
        )


def higher(close: pd.Series, hours: int, zone: str) -> pd.DataFrame:
    """Construct closing prices only for complete broker-clock buckets.

    A value stamped 12:00 is available to the 11:45 M15 bar at its close.
    A missing or short bucket invalidates that period instead of carrying old data.
    """
    stamps = close.index + BAR
    wall = stamps.tz_convert(zone).tz_localize(None)
    start = close.index.tz_convert(zone).tz_localize(None)
    n = hours * 4
    boundary = (wall.minute == 0) & (wall.second == 0) & (wall.hour % hours == 0)
    span = pd.Timedelta(hours=hours)
    # Reject holes, repeated local hours and DST jumps, using only rows up to this close.
    steps = pd.Series(wall - start == BAR, index=stamps)
    consecutive = pd.Series(start, index=stamps).diff() == BAR
    valid = (steps.rolling(n).sum() == n) & (consecutive.rolling(n - 1).sum() == n - 1)
    utc_span = pd.Series(close.index, index=stamps)
    valid &= utc_span - utc_span.shift(n - 1) == span - BAR
    series = pd.Series(close.to_numpy(), index=stamps)
    completed = series[boundary & valid.to_numpy()]
    mean = completed.rolling(20).mean()
    info = pd.DataFrame({"gap": completed / mean - 1, "slope": mean / mean.shift(3) - 1})
    info = info.reindex(stamps, method="ffill", tolerance=span - BAR)
    info.index = close.index
    return info.add_prefix(f"h{hours}_")


def design(bars: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """One pipeline for validation, training and newly closed M15 candles."""
    if cfg.mt5_timeframe != "M15":
        raise ValueError("V2 uses M15 bars. Set MT5_TIMEFRAME=M15.")
    x = build_features(bars, cfg)
    if not ((bars.index.as_unit("ns").asi8 % BAR.value) == 0).all():
        raise ValueError("Candle times must align with 15-minute boundaries.")
    for hours in (1, 4):
        x = x.join(higher(bars.close, hours, cfg.broker_timezone))
    x["m15_gap"] = bars.close / bars.close.rolling(20).mean() - 1
    x["atr_relative"] = x.atr_14 / bars.close
    for name in ("h1", "h4"):
        a, b = x[name + "_gap"], x[name + "_slope"]
        x[name] = np.select([(a > 0) & (b > 0), (a < 0) & (b < 0)], [1, -1], default=0)
    # Do not enter a declining higher-timeframe trend during an M15 rebound.
    x["m15"] = np.select(
        [
            (x.ret_1 > 0) & (x.ret_4 > 0) & (x.m15_gap > 0),
            (x.ret_1 < 0) & (x.ret_4 < 0) & (x.m15_gap < 0),
        ],
        [1, -1],
        default=0,
    )
    x["ready"] = np.isfinite(x[NAMES]).all(axis=1) & (x.atr_14 > 0)
    x["direction"] = np.where(x.ready & (x.h1 == x.h4) & (x.h1 == x.m15), x.h1, 0)
    return bars.join(x)


def outcomes(
    frame: pd.DataFrame,
    side: int,
    cfg: Settings,
    spec: Contract,
    *,
    adjust: Callable | None = None,
) -> pd.Series:
    """Net profitable Buy or Sell? Start next open and allow H bars plus the timeout open.

    Predictors never access this function. A gap through a stop exits at the quote.
    Within a bar with ambiguous ordering, the stop wins. The final H+1 labels are unknown.
    """
    n = len(frame)
    h = cfg.horizon_bars
    if side not in SIDE or n <= h + 1:
        raise ValueError("Need a direction and at least H+2 bars.")
    m = n - h - 1
    op, hi, lo, atr = (frame[k].to_numpy(dtype=float) for k in ("open", "high", "low", "atr_14"))
    ask, ask_hi, ask_lo, ask_close = ask_prices(frame, spec)
    slip = cfg.slippage_points * spec.point
    entry = (ask if side == 1 else op)[1 : m + 1] + side * slip
    quote = op if side == 1 else ask
    # Match the same rounded stop distances and limit prices used in simulation.
    sl, tp = np.full(m, np.nan), np.full(m, np.nan)
    for j in np.flatnonzero(np.isfinite(atr[:m]) & (atr[:m] > 0)):
        sl[j], tp[j] = spec.levels(side, float(entry[j]), float(atr[j]), cfg)
    valid = np.isfinite(sl) & (sl > 0) & (tp > 0)
    valid &= np.diff(frame.index.as_unit("ns").asi8)[:m] == BAR.value
    valid &= (
        np.minimum(side * (quote[1 : m + 1] - sl), side * (tp - quote[1 : m + 1]))
        >= max(spec.tick_size, spec.stops_points * spec.point) - 1e-10
    )
    if adjust is not None:
        contiguous = np.diff(frame.index.as_unit("ns").asi8) == BAR.value
        valid &= ask[1 : m + 1] - op[1 : m + 1] <= cfg.max_spread_points * spec.point + 1e-10
        prior = frame.close.to_numpy() if side == 1 else ask_close
    active = valid.copy()
    exit_px = np.full(m, np.nan)
    for k in range(1, h + 2):
        window = slice(k, k + m)
        q = quote[window]
        stopped = active & (side * (q - sl) <= 0)
        taken = active & (side * (q - tp) >= 0)
        exit_px[stopped] = q[stopped] - side * slip
        exit_px[taken] = tp[taken]
        active &= ~(stopped | taken)
        if k == h + 1:
            exit_px[active] = q[active] - side * slip
            break
        if adjust is not None and k > 1:
            past = slice(k - 1, k - 1 + m)
            proposed = adjust(side, entry, sl, prior[past], atr[past], q, spec, cfg)
            sl = np.where(active & contiguous[past], proposed, sl)
        worst = (lo if side == 1 else ask_hi)[window]
        best = (hi if side == 1 else ask_lo)[window]
        stopped = active & (side * (worst - sl) <= 0)
        taken = active & ~stopped & (side * (best - tp) >= 0)
        exit_px[stopped] = sl[stopped] - side * slip
        exit_px[taken] = tp[taken]
        active &= ~(stopped | taken)
    change = side * (exit_px - entry)
    net = (
        change / spec.tick_size * np.where(change >= 0, spec.tick_profit, spec.tick_loss)
        - cfg.commission_per_lot
    )
    y = np.full(n, np.nan)
    y[:m][valid] = (net[valid] > 0).astype(float)
    return pd.Series(y, index=frame.index)


def fit_pair(
    frame: pd.DataFrame,
    labels: dict[int, pd.Series],
    train: slice,
    calibration: slice,
    *,
    features: list[str] = NAMES,
) -> dict[int, Any]:
    """Calibrate frozen binary models on a later, disjoint time interval."""
    models = {}
    for side, name in SIDE.items():

        def block(
            period: slice, side: int = side, name: str = name
        ) -> tuple[pd.DataFrame, pd.Series]:
            rows = frame.iloc[period]
            rows = rows.loc[rows.ready]
            y = labels[side].loc[rows.index].dropna().astype(int)
            if len(y) < 200 or y.nunique() != 2 or y.value_counts().min() < 15:
                raise ValueError(f"Insufficient {name} observations. Load more M15 history.")
            return rows.loc[y.index, features], y

        xt, yt = block(train)
        xc, yc = block(calibration)
        clf = LGBMClassifier(
            objective="binary",
            learning_rate=0.04,
            n_estimators=150,
            num_leaves=15,
            min_child_samples=80,
            reg_lambda=4.0,
            n_jobs=4,
            random_state=202601,
            force_col_wise=True,
            deterministic=True,
            verbosity=-1,
        )
        clf.fit(xt, yt)
        model = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid", ensemble=False)
        models[side] = model.fit(xc, yc)
    return models


def probabilities(
    frame: pd.DataFrame, models: dict[int, Any], *, features: list[str] = NAMES
) -> pd.DataFrame:
    result = frame.copy()
    rows = result.loc[result.ready, features]
    for side, name in SIDE.items():
        key = "p_" + name.lower()
        result[key] = np.nan
        if not rows.empty:
            model = models[side]
            prob = model.predict_proba(rows)[:, list(model.classes_).index(1)]
            if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
                raise ValueError("Invalid predicted probability")
            result.loc[rows.index, key] = prob
    return result


def signals(
    frame: pd.DataFrame, thresholds: dict[int, float | None], policy: Policy
) -> np.ndarray:
    """A disabled direction cannot fire. Trend disagreement is always Hold."""
    out = np.zeros(len(frame), dtype=int)
    for side in SIDE:
        floor = thresholds.get(side)
        if floor is None:
            continue
        if not math.isfinite(floor) or not policy.floor <= floor <= 1:
            raise ValueError("Invalid probability threshold")
        prob, other = (frame.p_buy, frame.p_sell) if side == 1 else (frame.p_sell, frame.p_buy)
        use = (
            (frame.direction == side)
            & frame.ready
            & (frame.spread_ok > 0)
            & (prob >= floor)
            & (prob > other)
            & ((prob - other) >= policy.edge)
        )
        out[use.to_numpy()] = side
    return out


def windows(size: int, horizon: int) -> list[tuple[slice, slice, slice, slice]]:
    """Four expanding tests plus a final refit for later demo quotes only."""
    begin = WARMUP - 1
    avail = size - begin
    gap = horizon + 1
    width = avail // 10
    if width - gap < 350:
        raise ValueError(
            "Need more closed history for four walk-forward tests. Load 10,000+ M15 bars."
        )
    result = []
    for fold in range(5):
        end = size - (4 - fold) * width
        result.append(
            (
                slice(begin, end - 2 * width - gap),
                slice(end - 2 * width, end - width - gap),
                slice(end - width, end - gap),
                slice(end, min(size, end + width)),
            )
        )
    return result
