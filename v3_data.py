"""Read unshifted UTC XAU/USD M15 Bid and Ask exports from dukascopy-node."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from v2_model import BAR

PRICES = ["open", "high", "low", "close"]


def discover(directory: Path, side: str) -> list[Path]:
    """Find full or chunked exports without importing unrelated symbols or periods."""
    files = sorted(directory.glob(f"xauusd-m15-{side}*.csv"))
    if not files:
        raise ValueError(f"No XAUUSD M15 {side} CSV in {directory}. See V3.md or pass --{side}.")
    return files


def timestamps(column: pd.Series) -> pd.DatetimeIndex:
    """Accept integer Unix milliseconds, seconds or ISO 8601 with naive times in UTC."""
    raw = column.astype(str).str.strip()
    if raw.str.fullmatch(r"\d+").all():
        values = pd.to_numeric(raw, errors="raise")
        if values.between(100_000_000_000, 9_999_999_999_999).all():
            unit = "ms"
        elif values.between(100_000_000, 9_999_999_999).all():
            unit = "s"
        else:
            raise ValueError("Mixed or unsupported timestamp units")
        result = pd.to_datetime(values, utc=True, unit=unit)
    else:
        result = pd.to_datetime(raw, utc=True, format="ISO8601")
    idx = pd.DatetimeIndex(result, name="time").as_unit("ns")
    if idx.hasnans or (idx.asi8 % BAR.value != 0).any():
        raise ValueError("Timestamps must be UTC M15 bar opens on quarter-hour boundaries")
    return idx


def read_side(paths: list[Path], side: str, now: pd.Timestamp) -> pd.DataFrame:
    """Only identical duplicate prices may be coalesced. Volume is optional and unused."""
    chunks = []
    for path in paths:
        table = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        table.columns = table.columns.str.strip().str.lower()
        if not {"timestamp", *PRICES}.issubset(table.columns):
            raise ValueError(f"{path.name}: expected timestamp,open,high,low,close[,volume]")
        table.index = timestamps(table["timestamp"])
        table = table.loc[table.index + BAR <= now, PRICES].astype(float)
        if not np.isfinite(table.to_numpy()).all() or (table <= 0).any().any():
            raise ValueError(f"{path.name}: invalid {side} price")
        if (
            (table.high < table[["open", "close"]].max(axis=1))
            | (table.low > table[["open", "close"]].min(axis=1))
        ).any():
            raise ValueError(f"{path.name}: invalid {side} OHLC")
        chunks.append(table)
    if not chunks:
        raise ValueError(f"No {side} files supplied")
    frame = pd.concat(chunks).sort_index()
    dup = frame.index.duplicated(keep=False)
    if dup.any():
        inconsistent = frame.loc[dup].groupby(level=0).nunique().gt(1).any(axis=1)
        if inconsistent.any():
            raise ValueError(f"Conflicting {side} prices at {inconsistent.idxmax()}")
        print(f"{side} | deduplicated {frame.index.duplicated().sum():,} identical rows")
        frame = frame[~frame.index.duplicated()]
    if frame.empty:
        raise ValueError(f"No completed {side} bars")
    return frame


def read_pair(
    bids: list[Path],
    asks: list[Path],
    *,
    now: pd.Timestamp | None = None,
    allow_unpaired: bool = False,
) -> pd.DataFrame:
    """Align the two sources exactly by opening timestamp, never by row number."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    bid = read_side(bids, "bid", now)
    ask = read_side(asks, "ask", now)
    nb = len(bid.index.difference(ask.index))
    na = len(ask.index.difference(bid.index))
    print(f"Unpaired | bid only {nb:,} | ask only {na:,}")
    if nb + na and not allow_unpaired:
        raise ValueError(
            "Mismatched Bid/Ask timestamps. Repair the exports or review --allow-unpaired in V3.md."
        )
    bars = bid.join(ask.add_prefix("ask_"), how="inner")
    if bars.empty:
        raise ValueError("Bid and Ask exports have no overlap")
    for field in ("open", "close"):
        crossed = bars["ask_" + field] < bars[field]
        if crossed.any():
            raise ValueError(
                f"Ask below Bid at {crossed.idxmax()} ({field}). Verify files and UTC times."
            )
    gaps = bars.index.to_series().diff().dropna()
    if gaps.empty or gaps.eq(BAR).mean() < 0.8:
        raise ValueError("Sparse history or incorrect timeframe. Export matching M15 data.")
    print(f"{len(bars):,} paired closed candles | {bars.index[0]} to {bars.index[-1]}")
    print(
        f"Gaps over 15 minutes including weekends: {gaps.gt(BAR).sum():,} | longest {gaps.max()}"
    )
    if gaps.max() > pd.Timedelta(days=7):
        raise ValueError("Gap longer than a week. Repair the missing history before training.")
    spread = bars.ask_close - bars.close
    print(
        f"Closing spread in price units | median {spread.median():.4f} | p95 {spread.quantile(0.95):.4f}"
    )
    if not spread.gt(0).any():
        raise ValueError(
            "All closing spreads are zero. Check that you selected different Bid and Ask files."
        )
    return bars


def spreads(bars: pd.DataFrame, point: float) -> pd.DataFrame:
    """Use the actual MT5 contract point and retain fractional points."""
    if not math.isfinite(point) or point <= 0:
        raise ValueError("Invalid MT5 point size")
    return bars.assign(spread=((bars.ask_close - bars.close) / point).round(8))
