"""Chronological walk-forward training, validation-only thresholds and costed reports."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backtest import Position, Report, simulate
from config import ROOT, Settings
from mt5_client import Contract
from v2_model import (
    BAR,
    FORMAT,
    MODEL,
    NAMES,
    SIDE,
    Policy,
    design,
    fit_pair,
    outcomes,
    probabilities,
    signals,
    windows,
)
from v2_risk import Closed, report_sides, restriction, stats

OUTPUT = ROOT / "reports" / "v2"


class Journal:
    """Pass the same closed-position risk policy to the existing event simulator."""

    def __init__(self, frame: pd.DataFrame, cfg: Settings, policy: Policy):
        self.times = frame.index
        self.cfg = cfg
        self.policy = policy
        self.closed_trades: list[Closed] = []
        self.equity: list[tuple[pd.Timestamp, float]] = []
        self.blocked = 0

    def closed(
        self, position: Position, price: float, when: pd.Timestamp, net: float, reason: str
    ) -> None:
        self.closed_trades.append(
            Closed(
                len(self.closed_trades) + 1,
                position.side,
                self.times[position.opened],
                when,
                position.lots,
                net,
                reason,
            )
        )

    def allow(self, when: pd.Timestamp, equity: float) -> bool:
        # At most one open position. When eligible, balance equals equity.
        if restriction(self.closed_trades, when, equity, self.cfg, self.policy):
            self.blocked += 1
            return False
        return True

    def mark(self, when: pd.Timestamp, equity: float) -> None:
        self.equity.append((when, equity))


def run(
    frame: pd.DataFrame, side: np.ndarray, cfg: Settings, spec: Contract, policy: Policy
) -> tuple[Report, Journal]:
    if cfg.max_open_trades != 1:
        raise ValueError("V2 simulates one open trade.")
    journal = Journal(frame, cfg, policy)
    result = simulate(frame, side, cfg, spec, events=journal)
    return result, journal


def stressed(cfg: Settings) -> Settings:
    return replace(cfg, slippage_points=max(1, 2 * cfg.slippage_points))


def choose(
    validation: pd.DataFrame, cfg: Settings, spec: Contract, policy: Policy
) -> tuple[dict, list]:
    """Rank only on validation. The test window cannot influence these choices."""
    thresholds = {1: None, -1: None}
    rows = []
    grid = sorted(
        {policy.floor, *(p for p in (0.46, 0.48, 0.50, 0.52, 0.55, 0.60) if p >= policy.floor)}
    )
    for side, name in SIDE.items():
        best = -math.inf
        for cutoff in grid:
            signal = signals(validation, {side: cutoff}, policy)
            # A signal is necessary but does not guarantee a fill.
            n = int(np.count_nonzero(signal[:-1]))
            row = {"direction": name, "cutoff": cutoff, "signals": n, "eligible": False}
            rows.append(row)
            if n < policy.min_trades:
                row["reason"] = "too few signals"
                continue
            base, _ = run(validation, signal, cfg, spec, policy)
            row.update(
                trades=base.trades,
                net_return=base.net_return,
                max_drawdown=base.max_drawdown,
                profit_factor=base.profit_factor,
                win_rate=base.win_rate,
            )
            if base.trades < policy.min_trades:
                row["reason"] = "too few fills"
                continue
            if base.net_return <= 0 or not base.profit_factor > 1:
                row["reason"] = "failed base profitability"
                continue
            stress, _ = run(validation, signal, stressed(cfg), spec, policy)
            row.update(stress_return=stress.net_return, stress_trades=stress.trades)
            if stress.trades < policy.min_trades or stress.net_return <= 0:
                row["reason"] = "failed higher slippage"
                continue
            # Conservative net return relative to drawdown, with a fixed denominator floor.
            score = min(base.net_return, stress.net_return) / max(
                0.01, base.max_drawdown, stress.max_drawdown
            )
            row.update(eligible=True, score=score, reason="qualified")
            if score > best:
                thresholds[side] = cutoff
                best = score
    for row in rows:
        row["selected"] = thresholds[1 if row["direction"] == "Buy" else -1] == row["cutoff"]
    return thresholds, rows


def describe(floors: dict) -> str:
    return " | ".join(
        f"{name} " + ("disabled" if floors[side] is None else f">= {floors[side]:.3f}")
        for side, name in SIDE.items()
    )


def settings_key(cfg: Settings, policy: Policy) -> dict:
    return {
        **cfg.signature(),
        **asdict(policy),
        **{
            k: getattr(cfg, k)
            for k in (
                "risk_per_trade",
                "session_start_hour",
                "session_end_hour",
                "daily_max_drawdown",
                "commission_per_lot",
            )
        },
    }


def fit_v2(
    bars: pd.DataFrame,
    cfg: Settings,
    policy: Policy,
    spec: Contract,
    symbol: str,
    server: str,
    currency: str,
    *,
    splits: list[tuple[slice, slice, slice, slice]] | None = None,
) -> dict[str, Any]:
    """Four true forward simulations plus a deployment refit never scored retroactively."""
    if splits is None:
        splits = windows(len(bars), cfg.horizon_bars)
    frame = design(bars, cfg)
    labels = {s: outcomes(frame, s, cfg, spec) for s in SIDE}
    frames, fold_rows, grid_rows = [], [], []
    for i, (fit, cal, val, test) in enumerate(splits, 1):
        name = str(i) if i <= 4 else "future"
        print(
            f"Fitting {name} | training through {bars.index[fit.stop - 1]} | validation starts {bars.index[val.start]}",
            flush=True,
        )
        models = fit_pair(frame, labels, fit, cal)
        valid = probabilities(frame.iloc[val], models)
        cutoffs, grid = choose(valid, cfg, spec, policy)
        grid_rows.extend(dict(row, fold=name) for row in grid)
        print(f"  Validation selection | {describe(cutoffs)}", flush=True)
        if test.start == test.stop:
            break
        oos = probabilities(frame.iloc[test], models)
        oos["signal"] = signals(oos, cutoffs, policy)
        oos["fold"] = i
        frames.append(oos)
        row = {
            "fold": i,
            "fit_start": bars.index[fit.start],
            "fit_end": bars.index[fit.stop - 1],
            "cal_start": bars.index[cal.start],
            "cal_end": bars.index[cal.stop - 1],
            "validation_start": bars.index[val.start],
            "validation_end": bars.index[val.stop - 1],
            "test_start": bars.index[test.start],
            "test_end": bars.index[test.stop - 1],
            "buy_threshold": cutoffs[1],
            "sell_threshold": cutoffs[-1],
        }
        # Unknown labels at the right edge are excluded even within each fold.
        for s, d in SIDE.items():
            y = labels[s].iloc[test.start : test.stop - cfg.horizon_bars - 1].dropna()
            y = y[oos.ready.reindex(y.index)]
            pred = oos.signal.reindex(y.index) == s
            truth = y == 1
            hits = int((truth & pred).sum())
            row[d + "_precision"] = hits / int(pred.sum()) if pred.any() else math.nan
            row[d + "_recall"] = hits / int(truth.sum()) if truth.any() else math.nan
        fold_rows.append(row)
    return dict(
        format=FORMAT,
        features=NAMES.copy(),
        signature=settings_key(cfg, policy),
        symbol=symbol,
        server=server,
        currency=currency,
        contract=asdict(spec),
        initial_equity=cfg.initial_equity,
        policy=asdict(policy),
        cutoff=bars.index[-1],
        models=models,
        thresholds=cutoffs,
        walk=pd.concat(frames),
        folds=fold_rows,
        selection=grid_rows,
    )


def load_v2(cfg: Settings, policy: Policy, path: Path = MODEL) -> dict[str, Any]:
    """Load trusted local artifacts only. Reject V1 and stale configuration."""
    if not path.exists():
        raise FileNotFoundError("Run python v2.py train first.")
    data = joblib.load(path)
    if (
        data.get("format") != FORMAT
        or data.get("features") != NAMES
        or data.get("signature") != settings_key(cfg, policy)
    ):
        raise ValueError("V2 model or settings changed. Run v2.py train.")
    if data["walk"].index[-1] != data["cutoff"] or not data["walk"].index.is_unique:
        raise ValueError("Inconsistent V2 evaluation dates.")
    return data


def export(table: pd.DataFrame, path: Path) -> None:
    """Avoid leaving partially-written reports on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        tmp = Path(target.name)
    try:
        table.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def trade_table(trades: list[Closed]) -> pd.DataFrame:
    table = pd.DataFrame([asdict(t) for t in trades], columns=list(Closed.__annotations__))
    table["side"] = table.side.map(SIDE)
    return table


def evaluate_v2(
    data: dict, cfg: Settings, policy: Policy, folder: Path = OUTPUT, *, strategy: str = "V2"
) -> dict[str, Report]:
    """Replay non-overlapping prediction windows as one account."""
    frame = data["walk"]
    cfg = replace(cfg, initial_equity=data["initial_equity"])
    spec = Contract(**data["contract"])
    side = frame.signal.to_numpy()
    print(
        f"\nForward folds | {frame.index[0]} through {frame.index[-1]} | initial {cfg.initial_equity:,.2f} {data['currency']}"
    )
    print(
        f"Risk {cfg.risk_per_trade:.2%} | slippage {cfg.slippage_points} points | commission per lot {cfg.commission_per_lot:g}"
    )
    summaries = {}
    records = []
    breakdown = []
    for label, orders, settings in (
        (strategy, side, cfg),
        ("Higher slippage", side, stressed(cfg)),
        ("Trend only", frame.direction.to_numpy(), cfg),
        ("Always Sell", np.full(len(frame), -1), cfg),
        ("Always Buy", np.ones(len(frame)), cfg),
    ):
        result, journal = run(frame, orders, settings, spec, policy)
        summaries[label] = result
        if "regime" in frame:
            groups = {name: [] for name in ("bullish", "bearish", "sideways")}
            for trade in journal.closed_trades:
                groups[frame.at[trade.opened - BAR, "regime"]].append(trade)
            for name, group in groups.items():
                row = stats(group)
                breakdown.append(
                    dict(
                        strategy=label, regime=name, bars=int((frame.regime == name).sum()), **row
                    )
                )
        if label == strategy:
            primary = journal
        print(
            f"{label} | {result}" if result.trades else f"{label} | no trades, win rate undefined"
        )
        records.append(
            {
                "strategy": label,
                **asdict(result),
                **stats(journal.closed_trades),
                "blocked_by_cooldown_or_loss_limit": journal.blocked,
            }
        )
    print(f"\n{strategy} results by entry direction")
    report_sides(primary.closed_trades)
    trades = trade_table(primary.closed_trades)
    extra = []
    if breakdown:
        extra = ["regime", "spread"]
        trades["signal_regime"] = [
            frame.at[t.opened - BAR, "regime"] for t in primary.closed_trades
        ]
        export(pd.DataFrame(breakdown), folder / "regimes.csv")
        for row in breakdown:
            if row["strategy"] == strategy:
                print(f"{row['regime']} | {row['trades']} trades | net {row['net']:+.2f}")
    fold_rows = []
    for meta in data["folds"]:
        by_fold = [
            t
            for t in primary.closed_trades
            if meta["test_start"] <= t.opened - BAR <= meta["test_end"]
        ]
        fold_rows.append({**meta, **stats(by_fold)})
        print(
            f"Fold {meta['fold']} | {len(by_fold)} trades | net {sum(t.net for t in by_fold):+.2f}"
        )
    export(pd.DataFrame(fold_rows), folder / "folds.csv")
    if data.get("selection"):
        export(pd.DataFrame(data["selection"]), folder / "thresholds.csv")
    export(pd.DataFrame(records), folder / "comparison.csv")
    export(trades, folder / "trades.csv")
    export(pd.DataFrame(primary.equity, columns=["time", "equity"]), folder / "equity.csv")
    export(
        frame[["fold", "m15", "h1", "h4", "ready", "p_buy", "p_sell", "signal", *extra]]
        .rename_axis("time")
        .reset_index(),
        folder / "signals.csv",
    )
    print(f"Reports | {folder}")
    print(
        ("Refit for future candles only" if strategy == "V2" else "Frozen V3 policy")
        + " | "
        + describe(data["thresholds"])
    )
    if summaries[strategy].trades < 100:
        print("Few trades. Treat the evidence as inconclusive.")
    if summaries[strategy].net_return <= 0 or summaries["Higher slippage"].net_return <= 0:
        print("No positive result under both cost scenarios.")
    if all(v is None for v in data["thresholds"].values()):
        print("Both directions are disabled by validation. No demo entries will be sent.")
    return summaries
