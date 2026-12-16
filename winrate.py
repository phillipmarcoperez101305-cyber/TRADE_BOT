"""Research stricter XAUUSD entry rules without modifying the model or trading settings."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from backtest import Report, load_artifact, simulate
from config import Settings, load_settings
from features import WARMUP, build_features, decisions
from mt5_client import BrokerError, Contract, MT5Client

MIN_TRADES = 100
TARGET = 0.90


@dataclass(frozen=True)
class Rule:
    threshold: float = 1 / 3
    trend: bool = False

    def __str__(self) -> str:
        return (
            f"confidence >= {self.threshold:.4f}, EMA alignment {'on' if self.trend else 'off'}"
        )

    def apply(self, x: pd.DataFrame, side: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        """Optionally require EMA20, EMA50 and EMA200 to agree with the forecast."""
        keep = confidence >= self.threshold
        if self.trend:
            keep &= (side * x.ema20_50.to_numpy() > 0) & (side * x.ema50_200.to_numpy() > 0)
        return np.where(keep, side, 0)


BASE = Rule()
RULES = tuple(
    Rule(t, trend)
    for trend in (False, True)
    for t in (1 / 3, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50)
)


def split(frame: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use separate portfolios and skip a full horizon at the selection boundary."""
    cut = int(0.60 * len(frame))
    if cut - horizon < 2 or len(frame) - cut < 2:
        raise ValueError("Insufficient bars for selection and evaluation.")
    return frame.iloc[: cut - horizon], frame.iloc[cut:]


def ranking(report: Report) -> float:
    """Use a Wilson lower score to penalize small samples, not as a formal guarantee."""
    n, p, z = report.trades, report.win_rate, 1.96
    if n < MIN_TRADES or not (report.net_return > 0 and report.profit_factor > 1):
        return -math.inf
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


def select(frame: pd.DataFrame, model, cfg: Settings, spec: Contract) -> tuple[Rule, Report]:
    """Use only the early window. Revert to the baseline if all candidates fail."""
    side, conf = decisions(model, frame, cfg)
    results = [
        (rule, simulate(frame, rule.apply(frame, side, conf), cfg, spec)) for rule in RULES
    ]
    return max(results, key=lambda pair: ranking(pair[1]))


def describe(label: str, result: Report, cfg: Settings) -> None:
    """Report net expectancy and the payoff asymmetry including flat trades."""
    n = result.trades
    print(f"\n{label}")
    if not n:
        print("No completed trades. Win rate undefined.")
        return
    print(result)
    net = result.final_equity - cfg.initial_equity
    wins = round(result.win_rate * n)
    print(f"Wins {wins}/{n} | mean net per trade {net / n:+.2f}", end="")
    # PF = gross profits / gross losses, net = gross profits - gross losses.
    # The original report pools flats with non-wins. Avoid unstable inversion at PF=1.
    pf = result.profit_factor
    if 0 < wins < n and math.isfinite(pf) and abs(pf - 1) > 1e-8 and result.final_equity > 0:
        losses = net / (pf - 1)
        print(
            f" | mean win {losses * pf / wins:+.2f} | mean non-win incl. flats {-losses / (n - wins):+.2f}",
            end="",
        )
    print()


def compare(frame: pd.DataFrame, model, cfg: Settings, spec: Contract, chosen: Rule) -> None:
    """Score the frozen rule, baseline and simple controls on exactly the same bars."""
    print(f"\nEvaluation {frame.index[0]} to {frame.index[-1]}")
    side, conf = decisions(model, frame, cfg)
    signals = chosen.apply(frame, side, conf)
    baseline = simulate(frame, side, cfg, spec)
    result = simulate(frame, signals, cfg, spec)
    stress_cfg = replace(cfg, slippage_points=max(1, 2 * cfg.slippage_points))
    stress = simulate(frame, signals, stress_cfg, spec)
    describe("Current demo execution test", baseline, cfg)
    describe("Selected rule", result, cfg)
    describe(f"Selected rule at {stress_cfg.slippage_points} slippage points", stress, stress_cfg)
    for direction, name in ((-1, "Sell"), (1, "Buy")):
        describe(
            f"{name} only, same risk and spread rules",
            simulate(frame, np.full(len(frame), direction), cfg, spec),
            cfg,
        )
    if result.trades < MIN_TRADES:
        print(f"\nInconclusive: fewer than {MIN_TRADES} selected trades.")
    elif result.win_rate < TARGET:
        print(f"\n90% target missed. Observed {result.win_rate:.2%}.")
    elif not math.isfinite(ranking(result)) or not math.isfinite(ranking(stress)):
        print("\nObserved at least 90%, but profitability or stress sample checks failed.")
    else:
        print("\nObserved at least 90% in this sample. Future performance is unknown.")
    if baseline.trades and result.trades:
        print(
            f"Win-rate change vs demo {100 * (result.win_rate - baseline.win_rate):+.2f} percentage points."
        )


def forward_frame(bars: pd.DataFrame, cutoff: pd.Timestamp, cfg: Settings) -> pd.DataFrame:
    """Historical context may seed features, but only later candles enter evaluation."""
    if cutoff not in bars.index:
        raise ValueError(
            "Cannot verify continuity. Load enough history to include the model cutoff."
        )
    recent = bars.loc[bars.index > cutoff]
    if len(recent) < 2:
        raise ValueError("Wait for at least two new closed bars after the saved test period.")
    if len(bars) - len(recent) < WARMUP:
        raise ValueError("Load more pre-cutoff history for warm-up.")
    x = build_features(bars, cfg)
    return recent.join(x.loc[recent.index])


def fetch_forward(data: dict, cfg: Settings) -> pd.DataFrame:
    """Optional terminal data read. Never construct or send a trade request."""
    with MT5Client(replace(cfg, dry_run=True)) as client:
        account = client.call("account_info")
        if (client.symbol, account.server, account.currency) != (
            data["symbol"],
            data["server"],
            data["currency"],
        ):
            raise ValueError("Terminal symbol, server or currency differs from the saved model.")
        spec = client.contract()
        if (spec.point, spec.tick_size) != (
            data["contract"]["point"],
            data["contract"]["tick_size"],
        ):
            raise ValueError("Contract price grid changed.")
        bars = client.history()
    return forward_frame(bars, data["test"].index[-1], cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forward",
        action="store_true",
        help="Also read later closed MT5 bars after the artifact cutoff.",
    )
    args = parser.parse_args()
    original = load_settings()
    data = load_artifact(original)
    cfg = replace(
        original,
        risk_per_trade=min(original.risk_per_trade, 0.005),
        max_open_trades=1,
        min_probability=1 / 3,
        dry_run=True,
    )
    spec = Contract(**data["contract"])
    early, later = split(data["test"], cfg.horizon_bars)
    print("Research only. Previously reviewed history is exploratory.")
    print(
        f"{data['symbol']} {cfg.mt5_timeframe} | {data['currency']} | risk {cfg.risk_per_trade:.2%} | "
        f"slippage {cfg.slippage_points} points | commission/lot {cfg.commission_per_lot:g}"
    )
    print(
        f"Selection {early.index[0]} to {early.index[-1]} | {len(RULES)} rules | minimum {MIN_TRADES} trades"
    )
    rule, report = select(early, data["model"], cfg, spec)
    if not math.isfinite(ranking(report)):
        print("No eligible candidate. Retaining the baseline for comparison.")
    elif rule == BASE:
        print("The baseline ranked first. No stricter rule selected.")
    print(f"Frozen rule: {rule}")
    describe("Selection window only", report, cfg)
    compare(later, data["model"], cfg, spec, rule)
    if args.forward:
        new = fetch_forward(data, cfg)
        print("\nPOST-CUTOFF SIMULATION | later bars only")
        compare(new, data["model"], cfg, spec, rule)
    print("No trading settings, files or model weights changed.")


if __name__ == "__main__":
    try:
        main()
    except (BrokerError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
