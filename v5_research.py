"""Walk-forward V5 research. Benchmarks and paper results never select a model."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from backtest import Report
from config import ROOT, Settings
from mt5_client import Contract
from v2_model import BAR, SIDE, Policy, fit_pair, outcomes
from v2_review import export, stressed, trade_table
from v2_risk import Closed, stats
from v4_research import (
    COSTS,
    months,
    passes,
    rejection,
    report_rows,
    run,
    signature,
    windows,
)
from v4_strategy import broker_quotes, tighten
from v5_strategy import (
    FEATURES,
    KEYS,
    SESSIONS,
    SETUPS,
    decisions,
    entries,
    score,
    technical,
)

MODEL = ROOT / "models" / "xau_v5.joblib"
OUTPUT = ROOT / "reports" / "v5"
FORMAT = "broker-v5.0"


def selection(evidence: list[dict], policy: Policy) -> list[str]:
    """Use only validation replays, requiring exactly one result for every setup and cost."""
    table = {(r["candidate"], r["cost"]): r for r in evidence if r["candidate"] != "portfolio"}
    if len(evidence) != len(table) + sum(r["candidate"] == "portfolio" for r in evidence) or set(
        table
    ) != {(k, c) for k in KEYS for c in COSTS}:
        raise ValueError("Incomplete or duplicate V5 validation results")

    def passed(row: dict) -> bool:
        report = Report(**{k: row[k] for k in Report.__annotations__})
        if not 0 <= report.trades <= row["signals"]:
            raise ValueError("Inconsistent signal and trade counts")
        return passes(report, policy.min_trades)

    return [k for k in KEYS if all(passed(table[k, c]) for c in COSTS)]


def verdict(selected: list[str], evidence: list[dict], policy: Policy) -> tuple[list[str], dict]:
    """An unseen test can only veto the frozen selection, never substitute a benchmark."""
    portfolio = [r for r in evidence if r["candidate"] == "portfolio"]
    if len(portfolio) != 2 or {r["cost"] for r in portfolio} != set(COSTS):
        raise ValueError("Missing V5 test scenarios")
    reasons = rejection(selected, evidence, policy, keys=KEYS)
    thresholds = {
        s: policy.floor if not reasons and any(KEYS[k][0] == s for k in selected) else None
        for s in SIDE
    }
    return reasons, thresholds


def validate(data: dict, cfg: Settings, policy: Policy) -> list[str]:
    """Rebuild deployment authority from saved, local broker test evidence."""
    if (
        data.get("format") != FORMAT
        or data.get("features") != FEATURES
        or data.get("signature") != signature(cfg, policy)
        or data.get("policy") != asdict(policy)
        or cfg.max_open_trades != 1
        or cfg.risk_per_trade > 0.005
        or cfg.mt5_timeframe != "M15"
        or policy.min_trades < 30
        or set(data["models"]) != set(SIDE)
    ):
        raise ValueError("Incompatible V5 artifact, settings or risk policy. Run v5.py train.")
    if not (
        data["validation_end"] + BAR * (cfg.horizon_bars + 1)
        < data["test_start"]
        <= data["cutoff"]
    ):
        raise ValueError("Invalid V5 validation purge or test dates")
    selected = selection(data["evidence"], policy)
    reasons, thresholds = verdict(selected, data["evidence"], policy)
    if (
        selected != data["selected"]
        or reasons != data["reasons"]
        or thresholds != data["thresholds"]
    ):
        raise ValueError("Inconsistent V5 qualification. Retrain.")
    return reasons


def load_v5(cfg: Settings, policy: Policy, path: Path = MODEL) -> dict:
    if not path.exists():
        raise FileNotFoundError("Train V5 locally first with v5.py train or v5.py run.")
    data = joblib.load(path)
    validate(data, cfg, policy)
    return data


def funnel(x: pd.DataFrame, policy: Policy) -> list[dict]:
    """Count each filter on decision bars that have a following bar within this window."""
    x = x.iloc[:-1]
    rows = []
    for key, (side, kind) in KEYS.items():
        pattern = x.ready & (x.pattern == side) & (x.setup == kind)
        trend = pattern & (x.trend == side)
        strong = trend & (x.adx14 >= 20)
        vol = strong & x.atr_ratio.between(0.5, 2)
        spread = vol & (x.spread_ok > 0)
        p = x.loc[spread, "p_" + SIDE[side].lower()]
        rows.append(
            dict(
                candidate=key,
                pattern=int(pattern.sum()),
                trend=int(trend.sum()),
                adx=int(strong.sum()),
                volatility=int(vol.sum()),
                spread=int(spread.sum()),
                score=int(p.between(policy.floor, 1).sum()),
                max_score=p.max(),
            )
        )
    return rows


def tagged(frame: pd.DataFrame, trades: list[Closed]) -> pd.DataFrame:
    table = trade_table(trades)
    for name in ("setup", "session", "regime"):
        table[name] = pd.Series([frame.at[t.opened - BAR, name] for t in trades], dtype=object)
    return table


def breakdown(frame: pd.DataFrame, trades: list[Closed]) -> list[dict]:
    """Use entry session for attribution even when a position closes in another session."""
    rows = []
    for category, values in (("session", SESSIONS), ("setup", SETUPS), ("side", list(SIDE))):
        for value in values:
            group = [
                t
                for t in trades
                if (t.side if category == "side" else frame.at[t.opened - BAR, category]) == value
            ]
            rows.append(dict(category=category, value=SIDE.get(value, value), **stats(group)))
    return rows


def benchmarks(x: pd.DataFrame, policy: Policy) -> dict[str, np.ndarray]:
    """All use the same calendar, price feed, position sizing, stops and cooldowns."""
    eligible = x.ready & (x.spread_ok > 0)
    return {
        "all ML setups": decisions(x, list(KEYS), policy),
        "rules only": technical(x),
        "trend only": np.where(eligible, x.trend, 0),
        "always Buy": np.where(eligible, 1, 0),
        "always Sell": np.where(eligible, -1, 0),
    }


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
) -> dict:
    """Freeze models and rule selection before each test. Deploy only the third tested pair."""
    splits = windows(len(bars), cfg.horizon_bars)
    x = entries(bars, cfg)
    if not (x.spread > 0).any():
        raise ValueError("Missing broker spreads. Check MT5 history.")
    normal = broker_quotes(x, cfg, spec)
    scenarios = [
        (COSTS[0], normal, cfg),
        (COSTS[1], broker_quotes(x, cfg, spec, True), stressed(cfg)),
    ]
    labels = {side: outcomes(normal, side, cfg, spec, adjust=tighten) for side in SIDE}
    results, filters, comparisons, groups = [], [], [], []
    tables = {name: [] for name in ("trades", "signals", "monthly", "equity")}
    for fold, (train, cal, val, test) in enumerate(splits, 1):
        print(
            f"V5 fold {fold} | fit through {x.index[train.stop - 1]} | test {x.index[test.start]} to {x.index[test.stop - 1]}",
            flush=True,
        )
        models = fit_pair(x, labels, train, cal, features=FEATURES)
        validation = score(x.iloc[val], models)
        filters.extend(
            dict(fold=fold, stage="validation", **r) for r in funnel(validation, policy)
        )
        evidence = []
        for key in KEYS:
            orders = decisions(validation, [key], policy)
            for cost, feed, params in scenarios:
                report, _ = run(feed.iloc[val], orders, params, policy, spec)
                row = dict(
                    candidate=key,
                    cost=cost,
                    signals=int(np.count_nonzero(orders[:-1])),
                    **asdict(report),
                )
                evidence.append(row)
                results.append(dict(fold=fold, stage="validation", **row))
        selected = selection(evidence, policy)
        print("Validation selection | " + (", ".join(selected) or "none"), flush=True)
        held = score(x.iloc[test], models)
        filters.extend(dict(fold=fold, stage="test", **r) for r in funnel(held, policy))
        orders = decisions(held, selected, policy)
        refs = benchmarks(held, policy)
        columns = [
            "p_buy",
            "p_sell",
            "ready",
            "setup",
            "session",
            "level",
            "support",
            "resistance",
            "regime",
            "adx14",
            "atr_ratio",
            "spread",
            "pattern",
            "direction",
        ]
        signals = held[columns].assign(
            fold=fold,
            side=orders,
            all_ml=refs["all ML setups"],
            rules=refs["rules only"],
            estimated_spread=normal.cost_points.iloc[test],
        )
        tables["signals"].append(signals.rename_axis("time").reset_index())
        for cost, feed, params in scenarios:
            frame = feed.iloc[test]
            for name, actions in {"portfolio": orders, **refs}.items():
                report, journal = run(frame, actions, params, policy, spec)
                closed = journal.closed_trades
                row = dict(
                    candidate=name,
                    cost=cost,
                    signals=int(np.count_nonzero(actions[:-1])),
                    **asdict(report),
                )
                comparisons.append(dict(fold=fold, **row))
                if name in ("portfolio", "all ML setups", "rules only"):
                    groups.extend(
                        dict(fold=fold, cost=cost, candidate=name, **r)
                        for r in breakdown(frame, closed)
                    )
                    tables["trades"].append(
                        tagged(frame, closed).assign(fold=fold, cost=cost, candidate=name)
                    )
                if name != "portfolio":
                    continue
                print(f"{cost} | {report}" if report.trades else f"{cost} | no qualified trades")
                detail = {}
                for key in selected:
                    s, kind = KEYS[key]
                    detail[key] = stats(
                        [
                            t
                            for t in closed
                            if t.side == s and frame.at[t.opened - BAR, "setup"] == kind
                        ]
                    )
                evidence.append(dict(**row, by_setup=detail))
                results.append(dict(fold=fold, stage="test", **row))
                tables["monthly"].append(
                    months(closed, cfg.broker_timezone).assign(fold=fold, cost=cost)
                )
                tables["equity"].append(
                    pd.DataFrame(journal.equity, columns=["time", "equity"]).assign(
                        fold=fold, cost=cost
                    )
                )
        reasons, thresholds = verdict(selected, evidence, policy)
        print(
            f"Fold {fold} | " + ("BLOCKED | " + " | ".join(reasons) if reasons else "PASSED"),
            flush=True,
        )
    data = dict(
        format=FORMAT,
        features=FEATURES.copy(),
        models=models,
        policy=asdict(policy),
        signature=signature(cfg, policy),
        symbol=symbol,
        server=server,
        currency=currency,
        login=int(login),
        contract=asdict(spec),
        selected=selected,
        thresholds=thresholds,
        reasons=reasons,
        evidence=evidence,
        validation_end=x.index[val.stop - 1],
        test_start=x.index[test.start],
        cutoff=x.index[-1],
        initial_equity=cfg.initial_equity,
        book_id=uuid4().hex,
        comparison=[r for r in comparisons if r["fold"] == 3],
        sessions=[r for r in groups if r["fold"] == 3 and r["category"] == "session"],
        filters=[r for r in filters if r["fold"] == 3 and r["stage"] == "validation"],
    )
    validate(data, cfg, policy)
    for name, rows in (
        ("results", results),
        ("filters", filters),
        ("comparisons", comparisons),
        ("breakdown", groups),
    ):
        export(pd.DataFrame(rows), folder / f"{name}.csv")
    for name, parts in tables.items():
        export(report_rows(parts), folder / f"{name}.csv")
    print(f"Reports | {folder}")
    return data
