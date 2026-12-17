"""Optional V3 broker calibration. Only the explicit start command can send demo orders."""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from config import ROOT, Settings
from demo import DemoClient, DemoSafetyError
from features import WARMUP
from mt5_client import BrokerError, Contract
from train import save
from v2 import launch_model, settings, verify_model
from v2_model import NAMES, SIDE, Policy, design, outcomes, probabilities, signals
from v2_review import choose, describe, export, run, stressed
from v3 import V3Runner
from v3_research import MODEL, load_v3

OUTPUT = ROOT / "reports" / "v3_broker"
ARTIFACT = ROOT / "models" / "xau_v3_broker.joblib"
log = logging.getLogger("xau.v3.broker")


def funnel(frame: pd.DataFrame, policy: Policy, source: str) -> list[dict]:
    """Count cumulative gates at the configured floor, before fill and position rules."""
    x = frame.iloc[:-1]  # the last signal cannot be filled inside this period
    rows = []
    for side, name in SIDE.items():
        prob, other = (x.p_buy, x.p_sell) if side == 1 else (x.p_sell, x.p_buy)
        trend = x.ready & (x.direction == side)
        spread = trend & (x.spread_ok > 0)
        score = spread & (prob >= policy.floor)
        edge = score & (prob > other) & ((prob - other) >= policy.edge)
        counts = [int(m.sum()) for m in (x.ready, trend, spread, score, edge)]
        peak = prob[spread].max()
        print(
            f"{source} {name} | ready {counts[0]} | trend {counts[1]} | "
            f"spread {counts[2]} | score >= {policy.floor:.3f} {counts[3]} | "
            f"edge {counts[4]} | max score after spread {peak:.5f}"
        )
        rows.append(
            dict(
                source=source,
                direction=name,
                ready=counts[0],
                trend=counts[1],
                spread=counts[2],
                score=counts[3],
                edge=counts[4],
                max_score=peak,
            )
        )
    return rows


def diagnose(data: dict, policy: Policy) -> list[dict]:
    """The walk table contains older fold scores. Re-score with the true final estimator."""
    a, b = data["refit"]["validation"]
    frame = data["walk"].loc[a:b]
    if frame.empty or frame.index[0] != a or frame.index[-1] != b:
        raise ValueError("Final validation history missing. Check the V3 artifact.")
    rows = funnel(probabilities(frame, data["models"]), policy, "Dukascopy")
    for row in rows:
        expected = next(
            r
            for r in data["selection"]
            if r["fold"] == "future"
            and r["direction"] == row["direction"]
            and r["cutoff"] == policy.floor
        )
        if row["edge"] != expected["signals"]:
            raise ValueError("Signal reconstruction disagrees with saved V3 validation.")
    print(
        f"Need at least {policy.min_trades} completed validation trades per direction at both costs."
    )
    print("Original V3 | " + describe(data["thresholds"]))
    return rows


def periods(data: dict, bars: pd.DataFrame, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exclude both the original estimator's training labels and the saved MT5 test."""
    earliest = data["refit"]["calibration"][0]
    end = data["broker"].index[0]
    if not data["refit"]["fit"][1] < earliest < end:
        raise ValueError("Invalid source dates")
    if (
        bars.index.tz is None
        or not bars.index.is_unique
        or not bars.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid MT5 time index")
    past = bars.loc[bars.index < end]
    first = max(WARMUP - 1, int(past.index.searchsorted(earliest)))
    gap = cfg.horizon_bars + 1
    middle = first + (len(past) - first) // 2
    if middle - first - gap < 1000:
        raise ValueError(
            "Too little older MT5 history. Load more XAUUSD M15 bars in MT5 and rerun retest."
        )
    frame = design(past, cfg)
    return frame.iloc[first:middle], frame.iloc[middle:-gap]


def retest(
    data: dict, bars: pd.DataFrame, cfg: Settings, policy: Policy
) -> tuple[dict, list[dict]]:
    """Refit only the probability mapping using the first half of earlier MT5 prices."""
    spec = Contract(**data["contract"])
    cal, val = periods(data, bars, cfg)
    print(f"Broker calibration | {cal.index[0]} to {cal.index[-1]} including label horizon")
    print(f"Broker validation | {val.index[0]} to {val.index[-1]}")
    models = {}
    for side, name in SIDE.items():
        # outcomes leaves the last horizon+1 rows unknown. Nothing crosses into validation.
        label = outcomes(cal, side, cfg, spec)
        use = label.notna() & cal.ready & (cal.spread_ok > 0)
        y = label.loc[use].astype(int)
        if len(y) < 200 or y.nunique() != 2 or y.value_counts().min() < 15:
            raise ValueError(f"Insufficient historical {name} examples for broker calibration.")
        base = data["models"][side].estimator
        if not isinstance(base, FrozenEstimator):
            raise ValueError("Expected V3 frozen LightGBM estimators.")
        models[side] = CalibratedClassifierCV(base, method="sigmoid", ensemble=False).fit(
            cal.loc[use, NAMES], y
        )
    scored = probabilities(val, models)
    rows = funnel(scored, policy, "MT5")
    thresholds, grid = choose(
        scored, replace(cfg, initial_equity=data["initial_equity"]), spec, policy
    )
    print("Broker validation | " + describe(thresholds))
    for side, name in SIDE.items():
        candidates = [item for item in grid if item["direction"] == name]
        if thresholds[side] is None:
            print(
                f"{name} disabled | " + ", ".join(sorted({item["reason"] for item in candidates}))
            )
    return dict(
        models=models,
        thresholds=thresholds,
        selection=grid,
        start=cal.index[0],
        cal_end=cal.index[-1],
        val_start=val.index[0],
        end=val.index[-1],
    ), rows


def replay(data: dict, result: dict, cfg: Settings, policy: Policy) -> list[dict]:
    """Report the saved later period without using its outcome for policy selection."""
    frame = probabilities(data["broker"], result["models"])
    orders = signals(frame, result["thresholds"], policy)
    spec = Contract(**data["contract"])
    cfg = replace(cfg, initial_equity=data["initial_equity"])
    rows = []
    print(f"Historical MT5 replay | {frame.index[0]} to {frame.index[-1]}")
    for name, params in (("Standard", cfg), ("Higher slippage", stressed(cfg))):
        report, _ = run(frame, orders, params, spec, policy)
        print(
            f"{name} | {report}" if report.trades else f"{name} | no trades, win rate undefined"
        )
        rows.append({"scenario": name, **vars(report)})
    return rows


def verify(data: dict, result: dict, digest: str, policy: Policy) -> None:
    """Never arm a result belonging to a different source or missing a validation pass."""
    if result["source"] != digest or not (
        data["refit"]["calibration"][0]
        <= result["start"]
        < result["cal_end"]
        < result["val_start"]
        < result["end"]
        < data["broker"].index[0]
    ):
        raise ValueError("V3 source or calibration dates changed. Run retest.")
    if set(result["thresholds"]) != {1, -1}:
        raise ValueError("Missing broker thresholds")
    for side, name in SIDE.items():
        cutoff = result["thresholds"][side]
        if cutoff is None:
            continue
        if not any(
            r["direction"] == name
            and r["selected"]
            and r["eligible"]
            and policy.floor <= cutoff == r["cutoff"] <= 1
            and min(r["trades"], r["stress_trades"]) >= policy.min_trades
            and min(r["net_return"], r["stress_return"]) > 0
            and r["profit_factor"] > 1
            for r in result["selection"]
        ):
            raise ValueError(f"Unqualified broker cutoff for {name}.")


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action",
        nargs="?",
        default="diagnose",
        choices=["diagnose", "retest", "check", "paper", "start"],
    )
    args = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "state").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "v3_broker.log", maxBytes=5000000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = settings("V3")
    policy = Policy.load()
    digest = fingerprint(MODEL)
    data = load_v3(cfg, policy)
    if fingerprint(MODEL) != digest:
        raise ValueError("V3 changed during load. Stop training and retry.")
    if args.action in {"diagnose", "retest"}:
        rows = diagnose(data, policy)
        if args.action == "diagnose":
            return
        with DemoClient(cfg) as client:
            verify_model(client, data)
            bars = client.history()
        result, counts = retest(data, bars, cfg, policy)
        result["source"] = digest
        verify(data, result, digest, policy)
        scores = replay(data, result, cfg, policy)
        export(pd.DataFrame(rows + counts), OUTPUT / "filters.csv")
        export(pd.DataFrame(result["selection"]), OUTPUT / "thresholds.csv")
        export(pd.DataFrame(scores), OUTPUT / "replay.csv")
        save(result, ARTIFACT)
        print(f"Saved separate retest. No orders sent. Reports in {OUTPUT}")
        if all(t is None for t in result["thresholds"].values()):
            print("No broker direction qualified. Demo entries remain disabled.")
        else:
            print("Review both replay results before enabling demo orders.")
        return
    if not ARTIFACT.is_file():
        raise ValueError("Run v3_broker.py retest first.")
    result = joblib.load(ARTIFACT)
    verify(data, result, digest, policy)
    print("Broker-calibrated V3 | " + describe(result["thresholds"]))
    active = dict(data, models=result["models"], thresholds=result["thresholds"])
    launch_model(args.action, cfg, policy, active, V3Runner, OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Check MT5 Trade for any remaining positions.")
    except (DemoSafetyError, BrokerError, ValueError, OSError) as exc:
        raise SystemExit(f"Stopped. {exc}") from None
