"""Shared loss controls and position-level accounting for V2."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from config import Settings
from mt5_client import BrokerError, MT5Client
from v2_model import SIDE, Policy


@dataclass(frozen=True)
class Closed:
    position: int
    side: int
    opened: pd.Timestamp
    time: pd.Timestamp
    lots: float
    net: float
    reason: str
    strategy: str = "simulation"


def restriction(
    closed: list[Closed], now: pd.Timestamp, balance: float, cfg: Settings, policy: Policy
) -> str:
    """Evaluate only completed position outcomes, in chronological order."""
    if not math.isfinite(balance) or balance <= 0:
        return "invalid balance"
    if not closed:
        return ""
    if closed[-1].time > now + pd.Timedelta(seconds=2):
        return "deal clock ahead of UTC, verify timestamp shift"
    midnight = now.tz_convert(cfg.broker_timezone).normalize()
    daily = 0.0
    for item in reversed(closed):
        if item.time < midnight:
            break
        daily += item.net
    basis = balance - daily
    if basis <= 0 or daily <= -policy.daily_loss * basis:
        return f"daily net loss limit reached ({daily:.2f})"
    if len(closed) >= policy.losses and all(t.net < 0 for t in closed[-policy.losses :]):
        until = closed[-1].time + pd.Timedelta(hours=policy.pause_hours)
        if now < until:
            return f"cooldown after {policy.losses} losses until {until.tz_convert(cfg.broker_timezone)}"
    return ""


def aggregate(deals: list[Any], client: MT5Client, opened: set[int]) -> list[Closed]:
    """Match entry ownership by magic and symbol, then include all exits and costs."""
    api = client.api
    groups = defaultdict(list)
    for d in deals:
        if (
            d.symbol == client.symbol
            and d.position_id
            and d.type in (api.DEAL_TYPE_BUY, api.DEAL_TYPE_SELL)
        ):
            groups[d.position_id].append(d)
    results = []

    def stamp(deal: Any) -> pd.Timestamp:
        return pd.Timestamp(deal.time_msc - client.cfg.shift * 1000, unit="ms", tz="UTC")

    for pid, items in groups.items():
        items.sort(key=lambda d: (d.time_msc, d.ticket))
        entries = [d for d in items if d.entry == api.DEAL_ENTRY_IN]
        exits = [d for d in items if d.entry in (api.DEAL_ENTRY_OUT, api.DEAL_ENTRY_OUT_BY)]
        if not any(d.magic == client.cfg.magic_number for d in entries):
            continue
        if any(d.entry == api.DEAL_ENTRY_INOUT for d in items) or any(
            d.magic != client.cfg.magic_number or d.type != entries[0].type for d in entries
        ):
            raise BrokerError(f"Mixed or reversed position {pid}. Reconcile before trading.")
        if pid in opened:
            continue
        size = sum(d.volume for d in entries)
        if not exits or not math.isclose(size, sum(d.volume for d in exits), abs_tol=1e-8):
            raise BrokerError(f"Missing or partial exit for position {pid}. Entries paused.")
        net = sum(d.profit + d.swap + d.commission + d.fee for d in items)
        if not math.isfinite(net):
            raise BrokerError("Invalid execution P/L")
        side = 1 if entries[0].type == api.DEAL_TYPE_BUY else -1
        label = {
            "xau-v2": "V2",
            "xau-v3": "V3",
            "xau-v4": "V4",
            "xau-v5": "V5",
            "xau-v5-forward": "V5-forward",
        }.get(getattr(entries[0], "comment", ""), "earlier/other")
        results.append(
            Closed(pid, side, stamp(entries[0]), stamp(exits[-1]), size, net, "MT5", label)
        )
    return sorted(results, key=lambda t: (t.time, t.position))


def history(client: MT5Client) -> list[Closed]:
    """Rebuild the last 90 days including existing strategy trades across restarts."""
    until = time.time() + client.cfg.shift + 60
    since = until - 90 * 86400
    deals = list(
        client.call(
            "history_deals_get",
            datetime.fromtimestamp(since, UTC),
            datetime.fromtimestamp(until, UTC),
        )
    )
    # A held position might have opened before the reporting window.
    relevant = [d for d in deals if d.position_id and d.symbol == client.symbol]
    entered = {d.position_id for d in relevant if d.entry == client.api.DEAL_ENTRY_IN}
    unmatched = {
        d.position_id
        for d in relevant
        if d.magic == client.cfg.magic_number and d.position_id not in entered
    }
    for pid in unmatched:
        all_deals = client.call("history_deals_get", position=int(pid))
        if not any(d.entry == client.api.DEAL_ENTRY_IN for d in all_deals):
            raise BrokerError(f"Incomplete history for position {pid}")
        deals = [d for d in deals if d.position_id != pid] + list(all_deals)
    opened = {p.identifier for p in client.call("positions_get") if p.symbol == client.symbol}
    return aggregate(deals, client, opened)


def stats(trades: list[Closed]) -> dict[str, float | int]:
    """Net outcomes including costs. A flat result is not a win."""
    wins = [t.net for t in trades if t.net > 0]
    losses = [-t.net for t in trades if t.net < 0]
    net = sum(t.net for t in trades)
    return {
        "trades": len(trades),
        "wins": len(wins),
        "net": net,
        "win_rate": len(wins) / len(trades) if trades else math.nan,
        "profit_factor": sum(wins) / sum(losses) if losses else (math.inf if wins else math.nan),
        "mean_win": sum(wins) / len(wins) if wins else math.nan,
        "mean_loss": -sum(losses) / len(losses) if losses else math.nan,
        "mean_net": net / len(trades) if trades else math.nan,
    }


def report_sides(trades: list[Closed]) -> None:
    for side, name in [(0, "All"), *SIDE.items()]:
        row = stats([t for t in trades if not side or t.side == side])
        if row["trades"]:
            print(
                f"{name:4} {row['wins']}/{row['trades']} wins ({row['win_rate']:.2%}) | net {row['net']:+.2f} | "
                f"profit factor {row['profit_factor']:.3f} | average win {row['mean_win']:.2f} | "
                f"average loss {row['mean_loss']:.2f} | per trade {row['mean_net']:+.2f}"
            )
        else:
            print(f"{name:4} no closed trades")
