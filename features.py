"""Causal features and strictly separate forward-looking training targets."""

from typing import Any

import numpy as np
import pandas as pd
from ta.others import daily_log_return

from config import Settings
from mt5_client import Contract

WARMUP = 1200
FEATURES = [
    "ret_1",
    "ret_4",
    "ret_16",
    "vol_20",
    "vol_60",
    "atr_14",
    "rsi_14",
    "ema20_50",
    "ema50_200",
    "close_ema200",
    "body",
    "upper_wick",
    "lower_wick",
    "spread_points",
    "spread_ok",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]


def _weighted(values: pd.Series, alpha: float, length: int) -> pd.Series:
    """Finite exponential average so inference has the same memory as training."""
    avg = values.ewm(alpha=alpha, adjust=False).mean()
    tail = (1 - alpha) ** length
    return (avg - tail * avg.shift(length)) / (1 - tail)


def build_features(bars: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Accept unique, completed bid bars only. Retain the index through warm-up."""
    idx = bars.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.tz is None
        or not idx.is_monotonic_increasing
        or not idx.is_unique
        or idx.hasnans
    ):
        raise ValueError("Expected strictly ascending, timezone-aware candle times")
    opening, high, low, close, spread = (
        bars[k].astype(float) for k in ("open", "high", "low", "close", "spread")
    )
    if (
        not np.isfinite([opening, high, low, close, spread]).all()
        or (low <= 0).any()
        or (spread < 0).any()
        or (high < np.maximum(opening, close)).any()
        or (low > np.minimum(opening, close)).any()
    ):
        raise ValueError("Invalid OHLC or spread")
    x = pd.DataFrame(index=idx)
    x["ret_1"] = daily_log_return(close) / 100
    for n in (4, 16):
        x[f"ret_{n}"] = np.log(close / close.shift(n))
    for n in (20, 60):
        x[f"vol_{n}"] = x.ret_1.rolling(n).std()
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1
    ).max(axis=1)
    x["atr_14"] = _weighted(tr, 1 / 14, 420)
    gain = _weighted(close.diff().clip(lower=0), 1 / 14, 420)
    loss = _weighted(-close.diff().clip(upper=0), 1 / 14, 420)
    x["rsi_14"] = (100 * gain / (gain + loss)).fillna(50).clip(0, 100)
    fast, mid, slow = (_weighted(close, 2 / (span + 1), WARMUP - 1) for span in (20, 50, 200))
    x["ema20_50"] = (fast - mid) / close
    x["ema50_200"] = (mid - slow) / close
    x["close_ema200"] = (close - slow) / close
    width = (high - low).replace(0, np.nan)
    x["body"] = ((close - opening) / width).fillna(0)
    x["upper_wick"] = ((high - np.maximum(close, opening)) / width).fillna(0)
    x["lower_wick"] = ((np.minimum(close, opening) - low) / width).fillna(0)
    x["spread_points"] = spread
    x["spread_ok"] = (spread <= cfg.max_spread_points).astype(float)
    local = idx.tz_convert(cfg.broker_timezone)
    for name, phase in (
        ("hour", (local.hour + local.minute / 60) / 24),
        ("weekday", local.dayofweek / 7),
    ):
        x[f"{name}_sin"] = np.sin(2 * np.pi * phase)
        x[f"{name}_cos"] = np.cos(2 * np.pi * phase)
    return x[FEATURES]


def targets(bars: pd.DataFrame, x: pd.DataFrame, cfg: Settings, spec: Contract) -> pd.Series:
    """Two hypothetical entries at next open. Earliest profitable first passage wins.

    Entry and intrabar ask prices use the last known spread. On an ambiguous bar
    the stop wins. A timeout or simultaneous directional win labels Hold.
    """
    n, horizon = len(bars), cfg.horizon_bars
    if not x.index.equals(bars.index) or n <= horizon:
        raise ValueError("Need aligned data longer than the horizon")
    spread = bars.spread.shift(1).to_numpy() * spec.point
    slip = cfg.slippage_points * spec.point
    atr = x.atr_14.to_numpy()
    op, hi, lo = (bars[k].to_numpy() for k in ("open", "high", "low"))
    times = []
    for side in (1, -1):
        entry = np.roll(op + (spread if side == 1 else 0), -1) + side * slip
        offset = spread if side == -1 else np.zeros(n)
        sl = entry - side * cfg.sl_atr * atr
        tp = entry + side * cfg.tp_atr * atr
        round_sl, round_tp = (np.floor, np.ceil) if side == 1 else (np.ceil, np.floor)
        sl = round_sl(sl / spec.tick_size) * spec.tick_size
        tp = round_tp(tp / spec.tick_size) * spec.tick_size
        first = np.full(n, horizon + 1, dtype=np.int32)
        active = np.isfinite(atr) & (atr > 0)
        for step in range(1, horizon + 1):
            if not active.any():
                break
            high, low = hi[step:] + offset[step:], lo[step:] + offset[step:]
            stop = low <= sl[:-step] if side == 1 else high >= sl[:-step]
            take = high >= tp[:-step] if side == 1 else low <= tp[:-step]
            win = active[:-step] & take & ~stop
            first[:-step][win] = step
            active[:-step] &= ~(stop | take)
        times.append(first)
    result = pd.Series(np.sign(times[1] - times[0]), index=bars.index, dtype=float, name="label")
    result.iloc[-horizon:] = np.nan
    return result.where(x.atr_14 > 0)


def decisions(model: Any, x: pd.DataFrame, cfg: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Hold unless a directional class wins with sufficient calibrated probability."""
    probabilities = model.predict_proba(x[FEATURES])
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability")
    best = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    labels = np.asarray(model.classes_)[best]
    return np.where(
        (confidence >= cfg.min_probability) & (x.spread_ok > 0), labels, 0
    ), confidence


def ask_prices(frame: pd.DataFrame, spec: Contract) -> tuple[np.ndarray, ...]:
    """Use paired Ask bars where available. MT5 bid-only bars use prior reported spread."""
    fields = ("open", "high", "low", "close")
    paired = ["ask_" + col in frame for col in fields]
    if any(paired):
        if not all(paired):
            raise ValueError("Incomplete Ask OHLC series")
        return tuple(frame["ask_" + col].to_numpy(dtype=float) for col in fields)
    shift = frame.spread.shift(1).to_numpy() * spec.point
    return tuple(frame[col].to_numpy(dtype=float) + shift for col in fields)
