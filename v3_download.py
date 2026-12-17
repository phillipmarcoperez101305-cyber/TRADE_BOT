"""Optional, resumable download through the pinned dukascopy-node CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from v3_data import read_side

FIRST = date(2003, 5, 5)
END = date(2026, 1, 1)
PACKAGE = "dukascopy-node@1.52.0"


def verify_chunk(path: Path, side: str, start: date, end: date) -> None:
    """Reject empty, truncated and out-of-range exports before publishing a file."""
    bars = read_side([path], side, pd.Timestamp.now(tz="UTC"))
    a, b = bars.index[0].date(), bars.index[-1].date()
    if a < start or b >= end or (a - start).days > 7 or (end - b).days > 7:
        raise ValueError(f"Unexpected dates in {path.name}: {a} to {b}")
    if bars.index.to_series().diff().max() > pd.Timedelta(days=7):
        raise ValueError(f"Missing more than a week of prices in {path.name}. Review the export.")


def download(directory: Path, start: date, end: date) -> None:
    """One complete year or partial year per side. Skip verified prior chunks."""
    if not FIRST <= start < end <= datetime.now(UTC).date():
        raise ValueError(f"Use dates from {FIRST} through today UTC, with the end date excluded.")
    directory.mkdir(parents=True, exist_ok=True)
    npx = shutil.which("npx.cmd" if os.name == "nt" else "npx")
    while start < end:
        stop = min(date(start.year + 1, 1, 1), end)
        for side in ("bid", "ask"):
            stem = f"xauusd-m15-{side}-{start}-{stop}"
            path = directory / (stem + ".csv")
            if path.exists():
                verify_chunk(path, side, start, stop)
                print(f"Verified existing {path.name}", flush=True)
                continue
            if not npx:
                raise ValueError(
                    "Install Node.js LTS and reopen PowerShell, or supply existing CSVs."
                )
            print(f"Downloading {stem} with {PACKAGE}", flush=True)
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                # Arguments contain fixed literals and parsed calendar dates only.
                run = subprocess.run(
                    [
                        npx,
                        "--yes",
                        PACKAGE,
                        "-i",
                        "xauusd",
                        "-t",
                        "m15",
                        "-from",
                        str(start),
                        "-to",
                        str(stop),
                        "-p",
                        side,
                        "-f",
                        "csv",
                        "-v",
                        "-dir",
                        ".",
                        "-fn",
                        stem,
                        "-bs",
                        "5",
                        "-bp",
                        "1250",
                        "-r",
                        "1",
                        "--waf-mode",
                        "off",
                        "--no-waf-token-cache",
                    ],
                    cwd=temp,
                    check=False,
                )
                source = Path(temp) / path.name
                if run.returncode or not source.is_file():
                    raise ValueError(
                        f"Download failed at {stem}. Resolve any provider or network error, then rerun to resume."
                    )
                verify_chunk(source, side, start, stop)
                os.replace(source, path)
        start = stop
    print(f"Completed exports in {directory}. Run v3.py inspect next.")
