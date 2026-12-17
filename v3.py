"""XAU/USD M15 V3. Train from Dukascopy files and reserve recent MT5 demo history."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace
from datetime import date
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd

from config import ROOT
from demo import DemoClient, DemoSafetyError
from mt5_client import BrokerError
from train import save
from v2 import V2Runner, launch_model, settings, status
from v2_model import Policy
from v3_data import discover, read_pair
from v3_download import END, FIRST, download
from v3_research import MODEL, OUTPUT, fit_v3, load_v3, report

log = logging.getLogger("xau.v3")


class V3Runner(V2Runner):
    """Use the frozen paired-feed model, with the existing demo account and risk gates."""

    version = "V3"
    logger = log
    order_comment = "xau-v3"


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    dl = actions.add_parser(
        "download",
        help="Get paired XAU/USD CSVs with npx, resuming verified years",
        allow_abbrev=False,
    )
    dl.add_argument("--from-date", type=date.fromisoformat, default=FIRST)
    dl.add_argument(
        "--to-date", type=date.fromisoformat, default=END, help="Exclusive UTC end date"
    )
    dl.add_argument("--folder", type=Path, default=ROOT / "download")
    for name, description in [
        ("inspect", "Check the paired exports without connecting to MT5"),
        ("train", "Run rolling training and the independent broker test"),
    ]:
        action = actions.add_parser(name, help=description, allow_abbrev=False)
        action.add_argument(
            "--folder",
            type=Path,
            default=ROOT / "download",
            help="Folder of dukascopy-node M15 files",
        )
        action.add_argument("--bid", type=Path, nargs="+", help="One or more explicit Bid CSVs")
        action.add_argument("--ask", type=Path, nargs="+", help="One or more explicit Ask CSVs")
        action.add_argument(
            "--allow-unpaired",
            action="store_true",
            help="Discard unmatched timestamps after reviewing counts",
        )
        if name == "train":
            action.add_argument(
                "--holdout-from", help="Reserve MT5 candles starting on YYYY-MM-DD UTC"
            )
    for name, description in [
        ("report", "Replay the two saved tests offline"),
        ("deals", "Show demo outcomes by direction and version"),
        ("paper", "Log new proposals without transmitting"),
        ("check", "Check the demo terminal and artifact without sending"),
        ("start", "Explicitly enable demo orders for this session"),
        ("acknowledge-reconciled", "Clear an unresolved marker after manual reconciliation"),
    ]:
        actions.add_parser(name, help=description)
    return cli


def main() -> None:
    args = parser().parse_args()
    if args.action == "download":
        download(args.folder, args.from_date, args.to_date)
        return
    if args.action in ("inspect", "train"):
        bars = read_pair(
            args.bid or discover(args.folder, "bid"),
            args.ask or discover(args.folder, "ask"),
            allow_unpaired=args.allow_unpaired,
        )
        if args.action == "inspect":
            print("CSV check passed. No terminal connection or orders.")
            return
    for name in ("logs", "state"):
        (ROOT / name).mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                ROOT / "logs" / "v3.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
            ),
        ],
    )
    cfg = settings("V3")
    policy = Policy.load()
    if args.action == "train":
        start = (
            pd.to_datetime(args.holdout_from, format="%Y-%m-%d", utc=True)
            if args.holdout_from
            else None
        )
        with DemoClient(cfg) as client:
            account = client.call("account_info")
            spec = client.contract()
            symbol = client.symbol
            broker = client.history()
            cfg = replace(
                cfg, initial_equity=float(os.getenv("V3_START_EQUITY") or account.balance)
            )
        if not any(tag in symbol.upper() for tag in ("XAUUSD", "GOLD")):
            raise ValueError("V3 requires the broker's XAUUSD or GOLD contract.")
        data = fit_v3(
            bars, broker, cfg, policy, spec, symbol, account.server, account.currency, start
        )
        report(data, cfg, policy)
        save(data, MODEL)
        print(f"Saved {MODEL}. Training sends no orders.")
    elif args.action == "deals":
        with DemoClient(cfg) as client:
            status(client, policy, "V3", OUTPUT)
    else:
        data = load_v3(cfg, policy)
        if args.action == "report":
            report(data, cfg, policy)
        else:
            launch_model(args.action, cfg, policy, data, V3Runner, OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Stopped. Check MT5 Trade. Existing positions remain open.")
    except (BrokerError, DemoSafetyError, ValueError, OSError) as exc:
        log.error("V3 stopped. %s", exc)
        raise SystemExit(1) from None
    except Exception:
        log.exception("V3 stopped")
        raise SystemExit(1) from None
