"""Back up and update a stopped TRADE_BOT installation using verified release files."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

REPOSITORY = "phillipmarcoperez101305-cyber/TRADE_BOT"
ROOT = Path(__file__).resolve().parent
DIGESTS = {
    ".env.example": "8ac2baf089052bb8430cbe869eab168201a3bcc030d689836e7e2f09b2b72520",
    "README.md": "046ee86936df1c913fdc8f505ac3204c40ba2146f2bd659e5904752ba02e93b6",
    "V2.md": "f4c83b1225d372ee564883c0ab270053da8eec75b9924e235a7a39758f2bdf3e",
    "backtest.py": "512a7743ae0953e27f7a08ef81a0e0fa91dfd8e1b0b8105f2bce1f6e9b81b2fd",
    "bot.py": "9c15698291286b2fac6f2465b2d0248665ee4e8a94266c2b2f444f2d6a15d108",
    "config.py": "be1ea49a8bed90ef9c9ef5a91b4bf07ad2750f28a14da6bd767ac41c1c782c76",
    "demo.py": "471a79f1ae2ee212ceea11f61ca42b53d90c303c411da8956326b00831da479c",
    "features.py": "25e0c59ca8ca6c6a296383e7c99d8b0cbcfa55ab2d2beeb457b986f05c57e748",
    "mt5_client.py": "c46bb16c7b942dd4d1ec9ba98c88477a0a0ed24a0652c005de8769661de95def",
    "requirements.txt": "d215af7ec07ae69e7f4ff795328d87497a226f86639f129a2b9c69efd3601e2d",
    "test_demo.py": "d35169888c4f2891124fe7acdb2117062298937692d8cbe34bc40925a909639e",
    "test_order_check.py": "3c4c57ad7c521fa81c0702fdc43281dae999d19a32d1cfbe711199eb4f6af444",
    "test_project.py": "9352465a6a9575db23c0e84a46ce24d718df8f609b10d31e5b27baeb854d894d",
    "test_v2.py": "58a210a8d2946ccd00df881e5ea62b3ee3feecd27c588758aaca2dd3a5b098c5",
    "test_winrate.py": "4c6535b2a2e840c9dec0da74bd15838cfc6548922b986ba5c8c1c77d64405922",
    "train.py": "9192e6ab3dde6d074b913bfcfebe6b418d6de7f3161e0813423fbb6395b344b0",
    "v2.py": "96e3374a0160bb046a9d6627838fbae42d9818091b6bb3d3eb411a9baf316ade",
    "v2_model.py": "6e15c1a3ebd0115d548b6e1824f4f1a297b9ce1b28fc8b3527eb9213a2b80fc1",
    "v2_review.py": "f1d2781ac43a2fac61b894430c784c496675e08b104746f5940b878309fd34dd",
    "v2_risk.py": "f3c120e04ed2513af0ea63f9149324c6d200372c267236c02ebaf59da606b02d",
    "winrate.py": "f2efaf250a4e75314c21300da1809f47cc760a25913f701c1053d5cd21b04daf",
}


def download(ref: str, destination: Path) -> None:
    if ref != "refs/heads/main" and not re.fullmatch("[0-9a-fA-F]{40}", ref):
        raise ValueError("Use the full GitHub commit ID for --ref.")
    url = f"https://codeload.github.com/{REPOSITORY}/zip/{ref}"
    print("Downloading TRADE_BOT from GitHub...", flush=True)
    with urlopen(url, timeout=45) as response:
        archive = response.read(10_000_001)
    if len(archive) > 10_000_000:
        raise ValueError("Unexpected download size.")
    destination.write_bytes(archive)


def stage(archive: Path, folder: Path) -> None:
    """Never extract paths supplied by the archive or run unverified code."""
    with zipfile.ZipFile(archive) as bundle:
        for name, digest in DIGESTS.items():
            matches = [
                item for item in bundle.infolist() if item.filename.split("/")[1:] == [name]
            ]
            if len(matches) != 1 or matches[0].file_size > 500_000:
                raise ValueError(f"Missing or unexpected release file {name}")
            content = bundle.read(matches[0])
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}. Get a matching release.")
            (folder / name).write_bytes(content)
    print("Files verified. Running offline tests in a temporary folder...", flush=True)
    result = subprocess.run(
        [sys.executable, "-E", "-B", "-m", "unittest", "-q"],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=300,
    )
    if result.returncode:
        sys.stderr.buffer.write(result.stderr)
        raise ValueError("Tests failed before installation. Check the virtual environment.")
    print("Offline tests passed.")


def lock_existing(stack: ExitStack) -> None:
    """Use the same lock mechanism as bot.py to detect running instances."""
    for path in (ROOT / "state").glob("*.lock"):
        handle = stack.enter_context(path.open("r+b"))
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(
                "Stop the current trading process with Ctrl+C before upgrading."
            ) from exc


def install(folder: Path) -> None:
    """Retain the local configuration, logs, models and execution database."""
    changed = []
    for name, digest in DIGESTS.items():
        dest = ROOT / name
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise ValueError(f"Unsafe target path {dest}")
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            changed.append(name)
    if not changed:
        print("V2 files already match this release.")
        return
    parent = ROOT / "backups"
    if parent.is_symlink():
        raise ValueError("The backup directory must be local.")
    parent.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="pre-v2-", dir=parent))
    for name in changed:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, backup / name)
    print(f"Backup of replaced files: {backup}", flush=True)
    written = []
    try:
        for name in changed:
            os.replace(folder / name, ROOT / name)
            written.append(name)
    except BaseException:
        for name in reversed(written):
            if (backup / name).is_file():
                shutil.copy2(backup / name, ROOT / name)
            else:
                (ROOT / name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ref", default="refs/heads/main", help="Full release commit ID")
    source.add_argument("--archive", type=Path, help="Local release zip instead of downloading")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not all(
        (ROOT / n).is_file() for n in (".env", "config.py", "bot.py")
    ):
        raise ValueError(
            "Use Python 3.11+ and save upgrade_v2.py beside your existing bot.py and .env."
        )
    with ExitStack() as stack:
        lock_existing(stack)
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT)))
        archive = args.archive
        if archive is None:
            archive = folder / "release.zip"
            download(args.ref, archive)
        stage(archive, folder)
        install(folder)
    print("V2 installed. No MT5 orders sent. Next run: .\\.venv\\Scripts\\python.exe v2.py train")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Upgrade stopped. {exc}") from None
