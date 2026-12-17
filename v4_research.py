"""Broker-only walk-forward training, strategy selection and independent rejection gate."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backtest import Report, simulate
from config import ROOT, Settings
from features import WARMUP
from mt5_client import Contract
from v2_model import BAR, NAMES, SIDE, Policy, fit_pair, outcomes, probabilities
from v2_review import Journal, export, settings_key, stressed, trade_table
from v2_risk import Closed, stats
from v4_strategy import KEYS, broker_quotes, decisions, entries, tighten

MODEL = ROOT / "models" / "xau_v4.joblib"
OUTPUT = ROOT / "reports" / "v4"
FORMAT = "broker-v4.0"
COSTS = ("standard", "stress")


def windows(size: int, horizon: int) -> list[tuple[slice, slice, slice, slice]]:
    """Three chronological tests. The last 20% is never used for selecting models."""
    begin = WARMUP - 1
    span = size - begin
    gap = horizon + 1
    if span // 10 - gap < 500:
        raise ValueError("Load more closed M15 history in MT5. Use 50,000 bars if available.")
    blocks = []
    for a, b in ((50, 65), (65, 80), (80, 100)):
        end = begin + span * a // 100
        validation = end - span // 5
        calibration = validation - span // 10
        blocks.append(
            (
                slice(begin, calibration - gap),
                slice(calibration, validation - gap),
                slice(validation, end - gap),
                slice(end, begin + span * b // 100),
            )
        )
    return blocks


def failed_checks(r: Report, minimum: int) -> list[str]:
    """Return the qualification failures shared by decisions and diagnostics."""
    if not r.trades:
        return ["no completed trades"]
    reasons = []
    if r.trades < minimum:
        reasons.append(f"need {minimum} trades")
    if not (math.isfinite(r.net_return) and r.net_return > 0):
        reasons.append("return must be positive")
    if not r.profit_factor > 1:
        reasons.append("PF must exceed 1")
    if not (math.isfinite(r.final_equity) and r.final_equity > 0):
        reasons.append("invalid ending equity")
    if not (math.isfinite(r.max_drawdown) and 0 <= r.max_drawdown < 1):
        reasons.append("invalid drawdown")
    return reasons


def passes(r: Report, minimum: int) -> bool:
    """Keep eligibility independent of the format used to print or export results."""
    return not failed_checks(r, minimum)


def report_rows(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Skip empty folds without losing column headers when all folds are empty."""
    nonempty = [x for x in parts if not x.empty]
    if not nonempty:
        return parts[0].iloc[:0].copy()
    return pd.concat(nonempty, ignore_index=True)


def validation_summary(data: dict, folder: Path = OUTPUT) -> list[str]:
    """Explain saved final validation without refitting, fetching prices or placing orders."""
    minimum = data["policy"]["min_trades"]
    rows = [r for r in data["evidence"] if r["candidate"] != "portfolio"]
    counts = {}
    # Older artifacts store the number of signals only in results.csv.
    # Only use that optional detail if all final validation results match.
    if any("signals" not in r for r in rows):
        try:
            table = pd.read_csv(folder / "results.csv")
            last = table.loc[(table.fold == 3) & (table.stage == "validation")].set_index(
                ["candidate", "cost"]
            )
            if (
                len(last) == len(rows)
                and last.index.is_unique
                and all(
                    np.allclose(
                        [
                            last.at[(r["candidate"], r["cost"]), field]
                            for field in Report.__annotations__
                        ],
                        [r[field] for field in Report.__annotations__],
                        rtol=1e-10,
                        atol=1e-12,
                        equal_nan=True,
                    )
                    for r in rows
                )
            ):
                counts = {
                    key: int(n) for key, n in last.signals.items() if np.isfinite(n) and n >= 0
                }
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            counts = {}
    lines = [f"Last validation | minimum {minimum} trades and profitable at both costs"]
    for row in rows:
        name, cost = row["candidate"], row["cost"]
        r = Report(**{f: row[f] for f in Report.__annotations__})
        n = row.get("signals", counts.get((name, cost)))
        reason = ", ".join(failed_checks(r, minimum)) or "passed"
        if r.trades == 0 and n is not None:
            reason = "no signals" if n == 0 else "signals but no fills"
        count = f"{n} signals | " if n is not None else ""
        metrics = f" | net {r.net_return:+.2%} | PF {r.profit_factor:.3f}" if r.trades else ""
        lines.append(f"{name:13} {cost:8} | {count}{r.trades} trades{metrics} | {reason}")
    return lines


def run(
    frame: pd.DataFrame, side: np.ndarray, cfg: Settings, policy: Policy, spec: Contract
) -> tuple[Report, Journal]:
    if cfg.max_open_trades != 1 or cfg.risk_per_trade > 0.005:
        raise ValueError("V4 requires one position and at most 0.5% entry risk.")
    events = Journal(frame, cfg, policy)
    return simulate(frame, side, cfg, spec, events=events, adjust=tighten), events


def tagged(frame: pd.DataFrame, closed: list[Closed]) -> pd.DataFrame:
    """Attach only the regime and setup known when each order was decided."""
    trades = trade_table(closed)
    for name in ("regime", "setup"):
        trades[name] = [frame.at[t.opened - BAR, name] for t in closed]
    return trades


def months(closed: list[Closed], zone: str) -> pd.DataFrame:
    """Closed P/L grouped by broker exit month. Flat months with no exits are omitted."""
    periods: dict[str, list[Closed]] = {}
    for item in closed:
        month = item.time.tz_convert(zone).strftime("%Y-%m")
        periods.setdefault(month, []).append(item)
    rows = []
    for month, group in sorted(periods.items()):
        for side, name in [(0, "All"), *SIDE.items()]:
            rows.append(
                dict(
                    month=month,
                    side=name,
                    **stats([t for t in group if not side or t.side == side]),
                )
            )
    return pd.DataFrame(rows, columns=["month", "side", *stats([])])


def rejection(
    selected: list[str], evidence: list[dict], policy: Policy, *, keys: dict = KEYS
) -> list[str]:
    """The last replay may veto the entire frozen strategy. It cannot tune a replacement."""
    if not selected:
        return ["No setup passed validation under both costs."]
    if not set(selected) <= set(keys) or len(set(selected)) != len(selected):
        raise ValueError("Unknown or duplicated setup")
    reasons = []
    for cost in COSTS:
        for key in [*selected, "portfolio"]:
            rows = [r for r in evidence if r["cost"] == cost and r["candidate"] == key]
            if len(rows) != 1:
                raise ValueError("Profitability evidence is missing or duplicated")
            row = rows[0]
            r = Report(**{f: row[f] for f in Report.__annotations__})
            if not passes(r, policy.min_trades):
                reasons.append(
                    f"{key} {cost} | {r.trades} trades | return {r.net_return:.2%} | PF {r.profit_factor:.3f}"
                )
            if key == "portfolio":
                detail = row["by_setup"]
                if (
                    set(detail) != set(selected)
                    or sum(v["trades"] for v in detail.values()) != r.trades
                ):
                    raise ValueError("Inconsistent final setup results")
                for label, t in detail.items():
                    if not (t["trades"] > 0 and t["net"] > 0 and t["profit_factor"] > 1):
                        reasons.append(f"{label} failed in the {cost} portfolio")
    return reasons


def signature(cfg: Settings, policy: Policy) -> dict:
    return dict(settings_key(cfg, policy), magic_number=cfg.magic_number)


def validate(data: dict, cfg: Settings, policy: Policy) -> list[str]:
    if (
        data.get("format") != FORMAT
        or data.get("signature") != signature(cfg, policy)
        or data.get("features") != NAMES
        or data.get("policy") != asdict(policy)
    ):
        raise ValueError("V4 settings or feature mismatch. Retrain with v4.py train.")
    if not data["validation_end"] < data["test_start"] <= data["cutoff"]:
        raise ValueError("Overlapping V4 validation and test dates")
    reasons = rejection(data["selected"], data["evidence"], policy)
    if reasons != data["reasons"] or data["thresholds"] != thresholds(
        data["selected"], reasons, policy
    ):
        raise ValueError("V4 rejection status inconsistent. Retrain.")
    return reasons


def thresholds(selected: list[str], reasons: list[str], policy: Policy) -> dict:
    return {
        s: policy.floor if not reasons and any(KEYS[k][0] == s for k in selected) else None
        for s in SIDE
    }


def load_v4(cfg: Settings, policy: Policy, path: Path = MODEL) -> dict:
    if not path.exists():
        raise FileNotFoundError("Run v4.py train or v4.py run first.")
    data = joblib.load(path)
    validate(data, cfg, policy)
    return data


def fit(
    bars: pd.DataFrame,
    cfg: Settings,
    policy: Policy,
    spec: Contract,
    symbol: str,
    server: str,
    currency: str,
    login: int,
    folder: Path = OUTPUT,
) -> dict[str, Any]:
    """Fit on broker bars only. The third pre-test estimator is also the deployment estimator."""
    splits = windows(len(bars), cfg.horizon_bars)
    x = entries(bars, cfg)
    if not (x.spread > 0).any():
        raise ValueError("Missing historical broker spreads. Check MT5 history.")
    quotes = [broker_quotes(x, cfg, spec), broker_quotes(x, cfg, spec, True)]
    labels = {s: outcomes(quotes[0], s, cfg, spec, adjust=tighten) for s in SIDE}
    logs, breakdown, trades, equity, monthly, signals_log = [], [], [], [], [], []
    for fold, (train, cal, val, test) in enumerate(splits, 1):
        print(
            f"Fold {fold} | fit through {x.index[train.stop - 1]} | test {x.index[test.start]} to {x.index[test.stop - 1]}",
            flush=True,
        )
        models = fit_pair(x, labels, train, cal)
        validation = probabilities(x.iloc[val], models)
        evidence = []
        selected = []
        scenarios = list(zip(COSTS, quotes, (cfg, stressed(cfg)), strict=True))
        for key in KEYS:
            orders = decisions(validation, [key], policy)
            successful = True
            for name, feed, params in scenarios:
                result, journal = run(feed.iloc[val], orders, params, policy, spec)
                passed = passes(result, policy.min_trades)
                successful &= passed
                evidence.append(
                    dict(
                        candidate=key,
                        cost=name,
                        signals=int(np.count_nonzero(orders[:-1])),
                        **asdict(result),
                    )
                )
                logs.append(
                    dict(
                        fold=fold,
                        stage="validation",
                        candidate=key,
                        cost=name,
                        passed=passed,
                        signals=int(np.count_nonzero(orders[:-1])),
                        **asdict(result),
                    )
                )
            if successful:
                selected.append(key)
        print("Validation selection | " + (", ".join(selected) or "none"))
        # Freeze selected entries before reading test predictions or returns.
        held = probabilities(x.iloc[test], models)
        orders = decisions(held, selected, policy)
        output = held[["p_buy", "p_sell", "setup", "regime", "spread", "ready"]].copy()
        output["fold"] = fold
        output["side"] = orders
        output["modeled_open_spread"] = quotes[0].cost_points.iloc[test]
        signals_log.append(output.rename_axis("time").reset_index())
        for name, feed, params in scenarios:
            frame = feed.iloc[test]
            result, journal = run(frame, orders, params, policy, spec)
            print(f"{name} | {result}" if result.trades else f"{name} | no trades")
            closed = journal.closed_trades
            by_setup = {}
            for key in selected:
                side, kind = KEYS[key]
                by_setup[key] = stats(
                    [
                        t
                        for t in closed
                        if t.side == side and frame.at[t.opened - BAR, "setup"] == kind
                    ]
                )
            row = dict(candidate="portfolio", cost=name, **asdict(result), by_setup=by_setup)
            evidence.append(row)
            logs.append(
                dict(
                    fold=fold,
                    stage="test",
                    candidate="portfolio",
                    cost=name,
                    passed=passes(result, policy.min_trades),
                    signals=int(np.count_nonzero(orders[:-1])),
                    **asdict(result),
                )
            )
            for category, names in [
                ("side", list(SIDE)),
                ("regime", ["bullish", "bearish", "sideways"]),
                ("setup", ["trend", "pullback"]),
            ]:
                for value in names:
                    group = [
                        t
                        for t in closed
                        if (t.side if category == "side" else frame.at[t.opened - BAR, category])
                        == value
                    ]
                    breakdown.append(
                        dict(
                            fold=fold,
                            cost=name,
                            category=category,
                            value=SIDE.get(value, value),
                            **stats(group),
                        )
                    )
            trades.append(tagged(frame, closed).assign(fold=fold, cost=name))
            monthly.append(months(closed, cfg.broker_timezone).assign(fold=fold, cost=name))
            equity.append(
                pd.DataFrame(journal.equity, columns=["time", "equity"]).assign(
                    fold=fold, cost=name
                )
            )
        reasons = rejection(selected, evidence, policy)
        print(f"Fold {fold} | " + ("REJECTED | " + " | ".join(reasons) if reasons else "PASSED"))
    data = dict(
        format=FORMAT,
        features=NAMES.copy(),
        models=models,
        policy=asdict(policy),
        signature=signature(cfg, policy),
        symbol=symbol,
        server=server,
        currency=currency,
        login=int(login),
        contract=asdict(spec),
        selected=selected,
        thresholds=thresholds(selected, reasons, policy),
        reasons=reasons,
        evidence=evidence,
        validation_end=x.index[val.stop - 1],
        test_start=x.index[test.start],
        cutoff=x.index[-1],
        initial_equity=cfg.initial_equity,
    )
    validate(data, cfg, policy)
    export(pd.DataFrame(logs), folder / "results.csv")
    export(pd.DataFrame(breakdown), folder / "breakdown.csv")
    for name, parts in [
        ("monthly", monthly),
        ("trades", trades),
        ("signals", signals_log),
        ("equity", equity),
    ]:
        export(report_rows(parts), folder / f"{name}.csv")
    print(f"Reports | {folder}")
    return data
