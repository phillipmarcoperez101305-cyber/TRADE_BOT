"""Read-only MT5 monitoring. Persist once-only decisions and mark virtual positions at M15 closes."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pandas as pd

from backtest import Position, simulate
from bot import single_instance
from config import ROOT, Settings
from demo import DemoClient, DemoSafetyError
from features import WARMUP
from mt5_client import BrokerError, Contract
from v2_model import BAR, SIDE, Policy
from v2_review import Journal, export
from v4 import verify_account
from v4_strategy import broker_quotes, tighten
from v5_research import OUTPUT, tagged, validate
from v5_strategy import KEYS, decisions, entries, score, technical

log = logging.getLogger("xau.v5.paper")
COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "spread",
    "ask_open",
    "ask_high",
    "ask_low",
    "ask_close",
    "atr_14",
    "setup",
    "session",
    "regime",
    "direction",
    "adx14",
    "atr_ratio",
]


def book_folder(data: dict) -> Path:
    """A retrain creates a new book. Old trades cannot be re-scored by the new model."""
    if not re.fullmatch("[a-f0-9]{32}", data["book_id"]):
        raise ValueError("Invalid V5 book ID")
    return OUTPUT / "paper" / data["book_id"]


def ledger(db: sqlite3.Connection) -> pd.DataFrame:
    rows = db.execute("SELECT stamp, payload FROM bars ORDER BY stamp").fetchall()
    return pd.DataFrame(
        [json.loads(payload) for _, payload in rows],
        index=pd.to_datetime([stamp for stamp, _ in rows], unit="s", utc=True),
    ).rename_axis("time")


def snapshot(frame: pd.DataFrame, path: Path) -> None:
    """A CSV held open by Excel must not stop the SQLite ledger."""
    try:
        export(frame, path)
    except PermissionError:
        log.warning("Could not refresh %s. Close it in Excel. The ledger is saved.", path)


def summarize(frame: pd.DataFrame, cfg: Settings, data: dict, folder: Path) -> pd.DataFrame:
    """Replay only recorded decisions. Keep open P/L separate from settled wins and losses."""
    cfg = replace(cfg, initial_equity=data["initial_equity"])
    spec = Contract(**data["contract"])
    policy = Policy(**data["policy"])
    rows = []
    for book in ("model", "rules"):
        events = Journal(frame, cfg, policy)
        positions: list[Position] = []
        equity = cfg.initial_equity
        if len(frame) > 1:
            report = simulate(
                frame,
                frame[book].to_numpy(),
                cfg,
                spec,
                events=events,
                adjust=tighten,
                open_positions=positions,
            )
            equity = report.final_equity
        closed = events.closed_trades
        realized = sum(t.net for t in closed)
        pos = positions[0] if positions else None
        label = (
            "rules benchmark"
            if book == "rules"
            else "unqualified ML"
            if data["reasons"]
            else "qualified ML"
        )
        rows.append(
            dict(
                book=label,
                as_of=frame.index[-1] + BAR,
                currency=data["currency"],
                trades=len(closed),
                wins=sum(t.net > 0 for t in closed),
                win_rate=sum(t.net > 0 for t in closed) / len(closed) if closed else None,
                realized=realized,
                floating=equity - cfg.initial_equity - realized,
                equity=equity,
                position=SIDE[pos.side] if pos else "flat",
                lots=pos.lots if pos else 0,
                entry=pos.price if pos else None,
                sl=pos.sl if pos else None,
                tp=pos.tp if pos else None,
                next_signal=SIDE.get(frame[book].iat[-1], "Hold"),
            )
        )
        snapshot(tagged(frame, closed), folder / f"{book}_closed.csv")
    summary = pd.DataFrame(rows)
    snapshot(frame.reset_index(), folder / "observations.csv")
    snapshot(summary, folder / "summary.csv")
    return summary


def display(table: pd.DataFrame) -> None:
    for r in table.itertuples():
        log.info(
            "PAPER %s | %s | %s | closed %d wins %d (%s) | realized %+.2f | open %+.2f | equity %.2f %s | next signal %s",
            r.book,
            r.as_of,
            r.position,
            r.trades,
            r.wins,
            f"{r.win_rate:.2%}" if r.trades else "n/a",
            r.realized,
            r.floating,
            r.equity,
            r.currency,
            r.next_signal,
        )


class Monitor:
    """One model and one price-rule ledger. No execution client methods are used."""

    def __init__(self, client: DemoClient, data: dict, db: sqlite3.Connection, folder: Path):
        self.client, self.cfg, self.data, self.db, self.folder = (
            client,
            client.cfg,
            data,
            db,
            folder,
        )
        if not self.cfg.dry_run or not isinstance(client, DemoClient):
            raise DemoSafetyError("Paper requires a read-only demo session.")
        self.policy = Policy(**data["policy"])
        validate(data, self.cfg, self.policy)
        verify_account(client, data)
        self.spec = Contract(**data["contract"])
        db.execute(
            "CREATE TABLE IF NOT EXISTS bars(stamp INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.last = db.execute("SELECT MAX(stamp) FROM bars").fetchone()[0]
        if self.last is not None:
            display(summarize(ledger(db), self.cfg, data, folder))

    def poll(self) -> None:
        """Skip missed decisions. Previously queued virtual fills and exits survive restarts."""
        latest, current = self.client.recent(1)
        if self.last is not None and latest.index[-1].timestamp() <= self.last:
            return
        verify_account(self.client, self.data)
        bars, current = self.client.recent(2 * WARMUP)
        start = len(bars) - 1
        if self.last is not None:
            previous = pd.Timestamp(self.last, unit="s", tz="UTC")
            if previous != bars.index[-2]:
                # Resolve an interruption using terminal history, without predicting missed entries.
                bars = self.client.history()
                if previous not in bars.index:
                    raise DemoSafetyError(
                        "Cannot bridge the paper history gap. Restore MT5 history."
                    )
                if bars.index[-1] != latest.index[-1]:
                    return
            start = bars.index.get_loc(previous) + 1
        if bars.index[-1] < self.data["cutoff"]:
            raise DemoSafetyError("Paper history predates V5. Check MT5 date and chart.")
        age = time.time() - current.timestamp()
        if age < -2:
            raise DemoSafetyError(
                "Candle clock is ahead of UTC. Check MT5_TIMESTAMP_SHIFT_HOURS."
            )
        if start < WARMUP:
            raise DemoSafetyError("Load more M15 history to reconstruct paper exits.")
        x = broker_quotes(
            entries(bars.iloc[max(0, start - 2 * WARMUP) :], self.cfg), self.cfg, self.spec
        )
        new = x.loc[bars.index[start:], COLUMNS].copy()
        new["model"] = new["rules"] = 0
        new["p_buy"] = new["p_sell"] = float("nan")
        new["status"] = "missed"
        stamp = new.index[-1]
        if self.last is None:
            new.at[stamp, "status"] = "start"
        elif (
            current == stamp + BAR
            and stamp > self.data["cutoff"]
            and 0 <= age <= min(self.cfg.max_entry_delay_seconds, self.cfg.seconds - 1)
        ):
            scored = score(x.tail(1), self.data["models"])
            enabled = list(KEYS) if self.data["reasons"] else self.data["selected"]
            new.at[stamp, "model"] = int(decisions(scored, enabled, self.policy)[0])
            new.at[stamp, "rules"] = int(technical(scored)[0])
            for key in ("p_buy", "p_sell"):
                new.at[stamp, key] = scored[key].iat[0]
            new.at[stamp, "status"] = "observed"
        if (
            new[
                [
                    "open",
                    "close",
                    "high",
                    "low",
                    "ask_open",
                    "ask_low",
                    "ask_high",
                    "ask_close",
                    "atr_14",
                ]
            ]
            .isna()
            .any()
            .any()
        ):
            raise DemoSafetyError("Incomplete simulated prices or ATR.")
        with self.db:
            self.db.executemany(
                "INSERT INTO bars VALUES (?,?)",
                [(int(t.timestamp()), r.to_json(double_precision=15)) for t, r in new.iterrows()],
            )
        self.last = int(stamp.timestamp())
        log.info(
            "PAPER %s | %s | setup %s | Buy %.4f Sell %.4f | %d missed decisions",
            stamp,
            new.status.iat[-1],
            new.setup.iat[-1],
            new.p_buy.iat[-1],
            new.p_sell.iat[-1],
            int((new.status == "missed").sum()),
        )
        display(summarize(ledger(self.db), self.cfg, self.data, self.folder))


def monitor(cfg: Settings, data: dict) -> None:
    folder = book_folder(data)
    folder.mkdir(exist_ok=True, parents=True)
    log.warning(
        "V5 PAPER ONLY | no MT5 orders | virtual P/L updates after M15 closes | %s", folder
    )
    with (
        single_instance(ROOT / "state" / "v5-paper.lock"),
        DemoClient(cfg) as client,
        closing(sqlite3.connect(folder / "ledger.sqlite")) as db,
    ):
        watcher = Monitor(client, data, db, folder)
        while True:
            try:
                watcher.poll()
            except BrokerError:
                log.exception("Paper feed unavailable")
            time.sleep(1)


def pnl(data: dict) -> None:
    path = book_folder(data) / "summary.csv"
    if not path.is_file():
        print("No virtual book for this model yet. Use v5.py paper.")
        return
    display(pd.read_csv(path))
    print(f"Paper files | {path.parent}")
