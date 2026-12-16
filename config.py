"""Validated settings. Environment variables override the project .env file."""

import os
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "xau_model.joblib"
MINUTES = {f"M{n}": n for n in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30)}
MINUTES.update({f"H{n}": 60 * n for n in (1, 2, 3, 4, 6, 8, 12)})
MINUTES["D1"] = 1440


def boolean(value: str) -> bool:
    """Never let a typo turn off dry-run mode."""
    if value.lower() not in ("true", "false"):
        raise ValueError("DRY_RUN must be True or False")
    return value.lower() == "true"


@dataclass(frozen=True)
class Settings:
    mt5_symbol: str = "XAUUSD"
    mt5_timeframe: str = "M15"
    risk_per_trade: float = 0.01
    max_open_trades: int = 1
    max_spread_points: int = 35
    magic_number: int = 202601
    dry_run: bool = True
    mt5_path: str = ""
    mt5_login: int = 0
    broker_timezone: str = "UTC"
    mt5_timestamp_shift_hours: float = 0.0
    session_start_hour: int = 0
    session_end_hour: int = 24
    daily_max_drawdown: float = 0.03
    sl_atr: float = 1.5
    tp_atr: float = 2.0
    horizon_bars: int = 16
    min_probability: float = 0.5
    slippage_points: int = 3
    deviation_points: int = 10
    commission_per_lot: float = 0.0
    initial_equity: float = 10000.0
    max_quote_age_seconds: int = 10
    max_entry_delay_seconds: int = 30

    def __post_init__(self) -> None:
        for key, value in vars(self).items():
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(f"{key} must be finite")
        if not self.mt5_symbol or self.mt5_timeframe not in MINUTES:
            raise ValueError(f"Specify MT5_SYMBOL and MT5_TIMEFRAME in {list(MINUTES)}")
        ZoneInfo(self.broker_timezone)
        if not -14 <= self.mt5_timestamp_shift_hours <= 14:
            raise ValueError("Invalid timestamp shift")
        if (
            not 0 <= self.session_start_hour < 24
            or not 0 <= self.session_end_hour <= 24
            or self.session_start_hour == self.session_end_hour
        ):
            raise ValueError("Invalid session hours. Use 0 and 24 for all day.")
        if not (
            0 < self.risk_per_trade < 1
            and 0 < self.daily_max_drawdown < 1
            and 0 < self.min_probability <= 1
        ):
            raise ValueError("Invalid risk, drawdown or probability")
        if (
            min(
                self.max_open_trades,
                self.max_spread_points,
                self.sl_atr,
                self.tp_atr,
                self.initial_equity,
                self.max_quote_age_seconds,
                self.max_entry_delay_seconds,
            )
            <= 0
        ):
            raise ValueError("Limits, distances, equity and timeouts must be positive")
        if not 1 <= self.horizon_bars <= 1000 or not 0 < self.magic_number < 2**63:
            raise ValueError("Invalid horizon (1..1000) or magic number")
        if (
            min(
                self.slippage_points,
                self.deviation_points,
                self.commission_per_lot,
                self.mt5_login,
            )
            < 0
        ):
            raise ValueError("Costs, deviation and login must be nonnegative")
        if not self.dry_run and not self.mt5_login:
            raise ValueError("Set MT5_LOGIN to the intended account before disabling dry run")

    @property
    def seconds(self) -> int:
        return MINUTES[self.mt5_timeframe] * 60

    @property
    def shift(self) -> int:
        return round(self.mt5_timestamp_shift_hours * 3600)

    def timeframe(self, mt5: Any) -> int:
        """Resolve constants from the installed terminal API."""
        return getattr(mt5, "TIMEFRAME_" + self.mt5_timeframe)

    def in_session(self, hour: int) -> bool:
        a, b = self.session_start_hour, self.session_end_hour
        return a <= hour < b if a < b else hour >= a or hour < b

    def signature(self) -> dict:
        """Settings that affect model inputs or training targets."""
        names = (
            "mt5_symbol",
            "mt5_timeframe",
            "broker_timezone",
            "mt5_timestamp_shift_hours",
            "max_spread_points",
            "sl_atr",
            "tp_atr",
            "horizon_bars",
            "slippage_points",
        )
        return {k: getattr(self, k) for k in names}


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env", interpolate=False)
    values = {}
    for f in fields(Settings):
        raw = os.getenv(f.name.upper())
        if raw is None:
            continue
        raw = raw.strip()
        if not raw and f.name == "mt5_login":
            continue
        values[f.name] = (boolean if f.type is bool else f.type)(raw)
    return Settings(**values)
