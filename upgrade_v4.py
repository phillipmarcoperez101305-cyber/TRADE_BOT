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
    ".env.example": "7936cc506709948f1ea2bc15cc90a70cf8db849905a64e55323f35d250105c61",
    "Broker-demo.md": "ddc81cdc5ee88650039bd9885bb110f68e5a1b35ffc915db7914695f8012f3c3",
    "README.md": "7e1070748db8d9a3b9e663b368f11e53a5df1ef8c2fc292679df2eb55af9210f",
    "V2.md": "127bd607ce255059898a8ed1cc6f65eee137a35d7efd2361e319cf8910fe52a3",
    "V3.md": "8fd4e682ebf1f0c2a2569705b0744dfe2c9715f6f341b20cb3d85d6e5652336e",
    "V4.md": "40fcf5c2a3bfa9bc63e34e2965bb90e54f6e2e3ea8c99124617017a567f21137",
    "backtest.py": "2edb4f20236a9a008341ff254174d681111b72fb3e8ebcd28e1afdffe3a46eeb",
    "bot.py": "9c15698291286b2fac6f2465b2d0248665ee4e8a94266c2b2f444f2d6a15d108",
    "config.py": "be1ea49a8bed90ef9c9ef5a91b4bf07ad2750f28a14da6bd767ac41c1c782c76",
    "demo.py": "f0e4c813c5900ab8913a3fd2ef5d06d0c6bd84a704cf5033aa8f64bc5e0f0e5b",
    "features.py": "96f28f261b0cd4b536e1db08c3b6d49c952de777e000a8eee2f25aeaec17e11b",
    "mt5_client.py": "fa6b7e61c196aff48d0978f14ba0ebb90499e1d4a0c3330b09e8169d7a1f1d98",
    "requirements.txt": "d215af7ec07ae69e7f4ff795328d87497a226f86639f129a2b9c69efd3601e2d",
    "test_demo.py": "d35169888c4f2891124fe7acdb2117062298937692d8cbe34bc40925a909639e",
    "test_order_check.py": "3c4c57ad7c521fa81c0702fdc43281dae999d19a32d1cfbe711199eb4f6af444",
    "test_project.py": "9352465a6a9575db23c0e84a46ce24d718df8f609b10d31e5b27baeb854d894d",
    "test_v2.py": "58a210a8d2946ccd00df881e5ea62b3ee3feecd27c588758aaca2dd3a5b098c5",
    "test_v3.py": "1d13f5f5166d54592f7a9a2fbd29db33963669d541a98202fcea636d286a2d41",
    "test_v3_broker.py": "4254f4626f6d9d0e3dc11ee178bb968c7936ece1b88646630a5d568def37e52c",
    "test_v4.py": "b9983e6898eed213dd7ce19807bd1a32c3635a26d67579a1c6b16103ca7ce15f",
    "test_winrate.py": "4c6535b2a2e840c9dec0da74bd15838cfc6548922b986ba5c8c1c77d64405922",
    "train.py": "9192e6ab3dde6d074b913bfcfebe6b418d6de7f3161e0813423fbb6395b344b0",
    "v2.py": "96d9399ceec16fe38d98ab9873d911af5492bf76df15b38a5501cd23b8c6d49d",
    "v2_model.py": "dae95a68ba8db68b1dc2e1511c256c70a3c1c95e99ba2616ae20cd86ba2a42e7",
    "v2_review.py": "940dc7506b8a9899565fed2a92116ad14d3e43c5fce29c496a38359c195cdc24",
    "v2_risk.py": "4308c655de3dedad0062da8e7b92ef0136bb4a53f39ec60d0f13d81c3b2d5c8b",
    "v3.py": "1efc693761d221c6e220cacc3e1a2e6352dcb7709c13a7e30a7e9d60af888188",
    "v3_broker.py": "bf6ad2fb626359ad22e60104a09ce596281abcadd331c807148eaae7fc6553fd",
    "v3_data.py": "14ce4dbef8c1e9389f413544adb936b8cc0e2ba5a80265d84e27b323376bbf68",
    "v3_download.py": "9909247b6ee00d5d2f1e380d1862a781a1df834cf380ea9fd78151c2c459484b",
    "v3_research.py": "1cbb632f69961e6b03b956f483ace867ad56df29ef43d3bf859a689f2d8d04d4",
    "v4.py": "3421dbc950b5559ec8c17f24a4d19e9cb6d9b9065ab524ea4e31311c8d255cf8",
    "v4_research.py": "cbfa1a721765ea49f941c8e085234d38c7ac95d9220fdb9ee630b0245a3b8cfd",
    "v4_strategy.py": "0a1eee88edbad759e13ff00f4e28543a36525d7dd8dfef2d6697e37e51b3df22",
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
        print("V4 files already match this release.")
        return
    parent = ROOT / "backups"
    if parent.is_symlink():
        raise ValueError("The backup directory must be local.")
    parent.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="pre-v4-", dir=parent))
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
            "Use Python 3.11+ and save upgrade_v4.py beside your existing bot.py and .env."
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
    print(
        "V4 installed. No MT5 orders sent. For training without orders run: .\\.venv\\Scripts\\python.exe v4.py train"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Upgrade stopped. {exc}") from None
