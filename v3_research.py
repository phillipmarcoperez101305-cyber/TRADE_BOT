"""Rolling Dukascopy training and a chronologically disjoint frozen MT5 replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import ROOT, Settings
from features import WARMUP
from mt5_client import Contract
from v2_model import BAR, NAMES, Policy, design, probabilities, signals
from v2_review import evaluate_v2, export, fit_v2, settings_key
from v3_data import PRICES, spreads

FORMAT = "xau-m15-paired-3.0"
MODEL = ROOT / "models" / "xau_v3.joblib"
OUTPUT = ROOT / "reports" / "v3"


def rolling(size: int, horizon: int) -> list[tuple[slice, slice, slice, slice]]:
    """Advance the same width training window four times, then freeze the last refit."""
    gap = horizon + 1
    usable = size - (WARMUP - 1)
    unit = usable // 100
    if 4 * unit - gap < 350:
        raise ValueError(
            "Need more paired history before the MT5 holdout. Supply 12,000+ M15 rows."
        )
    result = []
    for step in range(5):
        end = size - (4 - step) * 3 * unit
        start = WARMUP - 1 + step * 3 * unit
        result.append(
            (
                slice(start, end - 8 * unit - gap),
                slice(end - 8 * unit, end - 4 * unit - gap),
                slice(end - 4 * unit, end - gap),
                slice(end, min(size, end + 3 * unit)),
            )
        )
    return result


def regimes(bars: pd.DataFrame) -> pd.Series:
    """Describe the last 96 trading bars using only the signal close and earlier prices."""
    displacement = bars.close.diff(96)
    band = 2 * (bars.high - bars.low).rolling(20).mean()
    return pd.Series(
        np.select(
            [displacement > band, displacement < -band],
            ["bullish", "bearish"],
            default="sideways",
        ),
        index=bars.index,
    )


def partition(
    paired: pd.DataFrame,
    broker: pd.DataFrame,
    cfg: Settings,
    holdout_from: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Reserve recent broker dates before feature calculation, labels or tuning."""
    for frame in (paired, broker):
        idx = frame.index
        if (
            frame.empty
            or idx.tz is None
            or idx.hasnans
            or not idx.is_monotonic_increasing
            or not idx.is_unique
        ):
            raise ValueError("Expect sorted, unique, timezone-aware candle times")
    if len(broker) < WARMUP + 1000:
        raise ValueError(
            "Need more visible MT5 M15 history to warm up and test. Increase Max bars in chart."
        )
    if holdout_from is None:
        start = min(paired.index[-1] + BAR, broker.index[-1] - pd.DateOffset(months=6))
        start = max(start, broker.index[WARMUP - 1])
    else:
        start = holdout_from
        if start.tzinfo is None:
            raise ValueError("Holdout date must be timezone aware")
    pos = int(broker.index.searchsorted(start))
    if pos < WARMUP - 1 or len(broker) - pos < 1000:
        raise ValueError(
            "MT5 needs 1,199 warm-up bars before the split and 1,000 test bars. Check --holdout-from."
        )
    history = paired.loc[paired.index + BAR <= start]
    # Also purge a full label horizon in trading bars at the cross-feed boundary.
    history = history.iloc[: -(cfg.horizon_bars + 1)].copy()
    rolling(len(history), cfg.horizon_bars)
    raw = broker.iloc[pos - WARMUP + 1 :][[*PRICES, "spread"]].copy()
    return history, raw, WARMUP - 1


def fit_v3(
    paired: pd.DataFrame,
    broker: pd.DataFrame,
    cfg: Settings,
    policy: Policy,
    spec: Contract,
    symbol: str,
    server: str,
    currency: str,
    holdout_from: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Keep model fitting and selection exclusively on the older paired feed."""
    research, raw, pos = partition(paired, broker, cfg, holdout_from)
    research = spreads(research, spec.point)
    research["regime"] = regimes(research)
    print(
        f"Dukascopy | {len(research):,} closed pairs | {research.index[0]} to {research.index[-1]}"
    )
    print(
        f"Reserved MT5 | {len(raw) - pos:,} bars | {raw.index[pos]} to {raw.index[-1]}",
        flush=True,
    )
    splits = rolling(len(research), cfg.horizon_bars)
    data = fit_v2(research, cfg, policy, spec, symbol, server, currency, splits=splits)
    data["format"] = FORMAT
    data["research_end"] = data["cutoff"]
    data["coverage"] = (
        research.groupby(research.index.year.rename("UTC_year"))
        .agg(
            pairs=("close", "size"),
            median_spread_points=("spread", "median"),
            max_spread_points=("spread", "max"),
        )
        .reset_index()
    )
    data["refit"] = {
        key: (research.index[part.start], research.index[part.stop - 1])
        for key, part in zip(("fit", "calibration", "validation"), splits[-1][:3], strict=True)
    }
    # Do not fit, calibrate, rank thresholds or update the model from broker outcomes.
    features = design(raw, cfg)
    features["regime"] = regimes(raw)
    check = probabilities(features.iloc[pos:], data["models"])
    check["signal"] = signals(check, data["thresholds"], policy)
    check["fold"] = "MT5"
    data["broker"] = check
    data["cutoff"] = check.index[-1]
    validate(data, cfg, policy)
    return data


def validate(data: dict, cfg: Settings, policy: Policy) -> None:
    """Reject incompatible artifacts, overlapping dates and inconsistent policies."""
    if (
        data.get("format") != FORMAT
        or data.get("features") != NAMES
        or data.get("signature") != settings_key(cfg, policy)
    ):
        raise ValueError("V3 model or configuration changed. Run v3.py train.")
    walk, broker = data["walk"], data["broker"]
    if not (
        walk.index[-1]
        == data["research_end"]
        < broker.index[0]
        <= broker.index[-1]
        == data["cutoff"]
    ):
        raise ValueError("Invalid or overlapping Dukascopy and broker dates.")
    for frame in (walk, broker):
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError("Invalid V3 replay order")
    if set(data["thresholds"]) != {1, -1} or not np.array_equal(
        signals(broker, data["thresholds"], policy), broker.signal.to_numpy()
    ):
        raise ValueError("Inconsistent frozen policy")


def load_v3(cfg: Settings, policy: Policy, path: Path = MODEL) -> dict[str, Any]:
    """Only open a locally trained joblib file."""
    if not path.is_file():
        raise FileNotFoundError("Train a local model with v3.py train first.")
    data = joblib.load(path)
    validate(data, cfg, policy)
    return data


def report(data: dict, cfg: Settings, policy: Policy, folder: Path = OUTPUT) -> None:
    """Replay research and broker windows separately, each from the same starting equity."""
    validate(data, cfg, policy)
    export(data["coverage"], folder / "coverage.csv")
    export(
        pd.DataFrame(
            [{"period": k, "start": a, "end": b} for k, (a, b) in data["refit"].items()]
        ),
        folder / "refit.csv",
    )
    print("\nDUKASCOPY | Rolling out-of-sample tests | paired Bid and Ask")
    evaluate_v2(data, cfg, policy, folder / "dukascopy", strategy="V3")
    check = data["broker"]
    meta = dict(
        fold="MT5",
        test_start=check.index[0],
        test_end=check.index[-1],
        buy_threshold=data["thresholds"][1],
        sell_threshold=data["thresholds"][-1],
    )
    frozen = dict(data, walk=check, folds=[meta], selection=[])
    print("\nMT5 | Frozen broker test | prior reported spread proxy")
    evaluate_v2(frozen, cfg, policy, folder / "mt5", strategy="V3")
    for name in ("Buy", "Sell"):
        candidates = [
            r for r in data["selection"] if r["fold"] == "future" and r["direction"] == name
        ]
        selected = next((row for row in candidates if row["selected"]), None)
        if selected is None:
            reasons = ", ".join(sorted({row["reason"] for row in candidates}))
            print(f"{name} disabled by Dukascopy validation | {reasons}")
        else:
            print(
                f"{name} validation selection | cutoff {selected['cutoff']:.3f} | {int(selected['trades'])} trades"
            )
    print("Each regime is assigned at signal time. Reports are historical simulations.")
