"""XAU/USD V5. Only run and start can send orders, exclusively on a qualified MT5 demo."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from logging.handlers import RotatingFileHandler

from bot import single_instance
from config import ROOT, Settings
from demo import DemoClient, DemoSafetyError
from mt5_client import BrokerError
from v2 import launch_model, settings, status
from v2_model import Policy
from v2_review import export
from v2_risk import history
from v4 import V4Runner, train
from v4_research import months, validation_summary
from v5_paper import monitor, pnl
from v5_research import MODEL, OUTPUT, fit, load_v5, validate
from v5_strategy import decisions, entries, score

log = logging.getLogger("xau.v5")


class V5Runner(V4Runner):
    """Share the broker checks, trailing stop, ownership and loss controls with V4."""

    version = "V5"
    order_comment = "xau-v5"
    logger = log
    validate_model = staticmethod(validate)

    def forecast(self) -> tuple[int, float]:
        self.signal = 0
        stamp = self.closed.index[-1]
        if self.blocked or stamp <= self.data["cutoff"]:
            log.info("Hold | blocked or training candle %s", stamp)
            return 0, 0.0
        frame = score(entries(self.closed, self.cfg).tail(1), self.data["models"])
        row = frame.iloc[0]
        if not row.ready:
            log.info("Hold | incomplete M15/H1/H4 or indicator history")
            return 0, 0.0
        self.signal = int(decisions(frame, self.data["selected"], self.policy)[0])
        log.info(
            "V5 %s | %s %s %s | ADX %.1f ATR ratio %.2f | Buy %.4f Sell %.4f | spread %.1f | side %+d",
            stamp,
            row.session,
            row.regime,
            row.setup,
            row.adx14,
            row.atr_ratio,
            row.p_buy,
            row.p_sell,
            row.spread,
            self.signal,
        )
        return self.signal, float(row.atr_14)


def explain(data: dict) -> None:
    print("Validation signal counts after each filter")
    for row in data["filters"]:
        print(
            "{candidate:14} pattern {pattern} | trend {trend} | ADX {adx} | volatility {volatility} | spread {spread} | ML {score}".format(
                **row
            )
        )
    for line in validation_summary(data, OUTPUT):
        print(line)
    if data["selected"]:
        print(f"Final test | {data['test_start']} through {data['cutoff']}")
        for r in data["evidence"]:
            if r["candidate"] == "portfolio":
                if r["trades"]:
                    print(
                        f"{r['cost']} | {r['trades']} trades | win rate {r['win_rate']:.2%} | net {r['net_return']:+.2%} | PF {r['profit_factor']:.3f} | max drawdown {r['max_drawdown']:.2%}"
                    )
                else:
                    print(f"{r['cost']} | no trades, win rate undefined")
    print(
        "V5 BLOCKED | " + " | ".join(data["reasons"])
        if data["reasons"]
        else "V5 PASSED | " + ", ".join(data["selected"]),
        flush=True,
    )


def comparison(data: dict) -> None:
    """Show the same out-of-sample intervals even if none of the setups qualified."""
    print("Final test comparisons | simulations only")
    for row in data["comparison"]:
        name = f"{row['candidate']:14} {row['cost']:8}"
        if row["trades"]:
            print(
                f"{name} | {row['trades']} trades | wins {row['win_rate']:.2%} | net {row['net_return']:+.2%} | PF {row['profit_factor']:.3f} | drawdown {row['max_drawdown']:.2%}"
            )
        else:
            print(f"{name} | no trades")
    print(f"By session at entry | standard costs | net in {data['currency']}")
    for row in data["sessions"]:
        if row["cost"] == "standard" and row["trades"]:
            print(
                f"{row['candidate']:14} {row['value']:9} | {row['trades']} trades | wins {row['win_rate']:.2%} | net {row['net']:+.2f}"
            )


def dispatch(action: str, cfg: Settings, policy: Policy, data: dict) -> None:
    """Only an explicit run may fall back to paper. A failed start always exits."""
    reasons = validate(data, cfg, policy)
    if action == "pnl":
        pnl(data)
        return
    explain(data)
    if action == "report":
        comparison(data)
    if action in ("train", "report"):
        return
    if cfg.mt5_login and cfg.mt5_login != data["login"]:
        raise DemoSafetyError("Unexpected V5 demo login")
    pinned = replace(cfg, mt5_login=data["login"])
    if action == "run":
        action = "paper" if reasons else "start"
    if action == "paper":
        monitor(pinned, data)
        return
    if reasons and action in ("start", "check"):
        raise DemoSafetyError("Qualification failed. No orders sent. Use v5.py paper.")
    if action not in ("start", "check", "acknowledge-reconciled"):
        raise ValueError("Unknown V5 action")
    launch_model(action, pinned, policy, data, V5Runner, OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action",
        choices=[
            "train",
            "report",
            "paper",
            "pnl",
            "deals",
            "check",
            "run",
            "start",
            "acknowledge-reconciled",
        ],
    )
    action = parser.parse_args().action
    for name in ("logs", "state"):
        (ROOT / name).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "v5.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = settings("V5")
    configured = Policy.load()
    policy = replace(configured, min_trades=max(30, configured.min_trades))
    if action == "deals":
        with DemoClient(cfg) as client:
            status(client, policy, "V5", OUTPUT)
            export(
                months([t for t in history(client) if t.strategy == "V5"], cfg.broker_timezone),
                OUTPUT / "demo_monthly.csv",
            )
        return
    if action in ("train", "run"):
        with single_instance(ROOT / "state" / "v5-paper.lock"):
            data = train(cfg, policy, version="V5", trainer=fit, destination=MODEL)
    else:
        data = load_v5(cfg, policy)
    dispatch(action, cfg, policy, data)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Check MT5 Trade. Any existing positions remain open.")
        raise SystemExit(130) from None
    except (BrokerError, DemoSafetyError, ValueError, OSError) as exc:
        log.error("V5 stopped. %s", exc)
        raise SystemExit(1) from None
    except Exception:
        log.exception("V5 stopped")
        raise SystemExit(1) from None
