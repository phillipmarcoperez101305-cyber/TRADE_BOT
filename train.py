"""Fit on an early period, calibrate on later observations, score once on the last period."""

import logging
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import classification_report

from backtest import FORMAT, evaluate
from config import MODEL, Settings, load_settings
from features import FEATURES, WARMUP, build_features, targets
from mt5_client import Contract, MT5Client


def partitions(n: int, horizon: int) -> tuple[slice, slice, slice]:
    """Purge the entire forward target window before both temporal boundaries."""
    start = WARMUP - 1
    cal = start + int(0.65 * (n - start))
    test = start + int(0.80 * (n - start))
    if min(cal - start - horizon, test - cal - horizon, n - test - horizon) < 250:
        raise ValueError("Insufficient history after warm-up and purge. Load more MT5 bars.")
    return slice(start, cal - horizon), slice(cal, test - horizon), slice(test, n)


def fit(
    bars: pd.DataFrame, cfg: Settings, spec: Contract, symbol: str, currency: str, server: str
) -> dict:
    """Keep unlabeled test tails for execution simulation, never turn them into Hold."""
    train, cal, test = partitions(len(bars), cfg.horizon_bars)
    x = build_features(bars, cfg)
    y = targets(bars, x, cfg, spec)

    def labeled(block: slice) -> tuple[pd.DataFrame, pd.Series]:
        labels = y.iloc[block].dropna().astype(int)
        return x.loc[labels.index], labels

    xt, yt = labeled(train)
    xc, yc = labeled(cal)
    xv, yv = labeled(test)
    for name, labels in (("fit", yt), ("calibrate", yc), ("test", yv)):
        if labels.empty:
            raise ValueError(f"Empty {name} period")
        print(
            f"{name} {labels.index[0]} to {labels.index[-1]} | {labels.value_counts().to_dict()}"
        )
        if name != "test" and (
            set(labels.unique()) != {-1, 0, 1} or labels.value_counts().min() < 10
        ):
            raise ValueError(f"Need at least 10 examples per class for {name}")
    estimator = LGBMClassifier(
        objective="multiclass",
        n_estimators=250,
        num_leaves=23,
        learning_rate=0.035,
        min_child_samples=60,
        reg_lambda=2.0,
        random_state=202601,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    estimator.fit(xt, yt)
    # FrozenEstimator prevents the calibrator from fitting a second base model.
    model = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid", ensemble=False)
    model.fit(xc, yc)
    print("Held-out classification before execution filters")
    print(
        classification_report(
            yv,
            model.predict(xv),
            labels=[-1, 0, 1],
            target_names=["Sell", "Hold", "Buy"],
            digits=4,
            zero_division=0,
        )
    )
    data = dict(
        format=FORMAT,
        model=model,
        features=FEATURES.copy(),
        signature=cfg.signature(),
        contract=asdict(spec),
        symbol=symbol,
        currency=currency,
        server=server,
        train_end=yt.index[-1],
        calibration_start=yc.index[0],
        calibration_end=yc.index[-1],
        calibration_label_end=bars.index[cal.stop - 1 + cfg.horizon_bars],
        test=bars.iloc[test].join(x.iloc[test]),
    )
    print(evaluate(data, cfg))
    return data


def save(data: dict, path: Path = MODEL) -> None:
    """Replace the previous artifact only after a complete successful write."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        joblib.dump(data, name, compress=3)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings()
    with MT5Client(cfg) as client:
        account = client.call("account_info")
        spec = client.contract()
        bars = client.history()
        print(f"Downloaded {len(bars):,} closed bars from {bars.index[0]} to {bars.index[-1]}")
        data = fit(bars, cfg, spec, client.symbol, account.currency, account.server)
    save(data)
    print(f"Saved {MODEL}")


if __name__ == "__main__":
    main()
