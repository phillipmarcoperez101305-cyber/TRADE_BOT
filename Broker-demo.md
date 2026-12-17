# Retest the V3 models on an MT5 demo broker

Use **v3_broker.py** alongside an existing V3 installation. This optional tool keeps the trained LightGBM trees, replaces the probability calibration with a separate broker calibration and reruns the same threshold validation. It never switches to another strategy automatically. The original V3 model and its reports stay in place.

## PowerShell

Open your project folder, stop existing bot processes and check the Trade tab for open positions. Keep DRY_RUN=True and sign in to the same demo server. Use only your own locally trained model.

~~~powershell
.\.venv\Scripts\python.exe v3_broker.py diagnose
.\.venv\Scripts\python.exe v3_broker.py retest
~~~

**diagnose** checks the original V3 final validation period offline. Counts are cumulative. After the indicators are ready, trend requires agreement on M15, H1 and H4. Spread applies the entry limit, score checks the configured probability floor and edge requires an advantage over the opposite direction. The last bar cannot generate a fill in that window. A large drop in a column shows where potential signals were removed.

**retest** includes the diagnosis and reads closed M15 history from the demo terminal. It transmits no orders. The tool excludes dates before the original Dukascopy calibration window and all candles from the saved MT5 test period onward. It uses the first half of eligible history to fit sigmoid probability mappings on spread-eligible bars. The second half selects thresholds. An entire label horizon plus one bar is excluded from calibration at the boundary and purged before the later test. If there is insufficient earlier history, synchronize more M15 bars in MT5. The original validation and new calibration periods can cover the same calendar dates on different feeds.

The standard minimum is 30 completed validation trades per direction at both normal and higher slippage. Positive returns at both costs and a base profit factor above one are still required. Either or both directions can stay disabled. **Broker validation** shows the resulting thresholds. **Historical MT5 replay** then measures the frozen result on the original later broker period. This period has already been inspected. Treat the repeat evaluation as exploratory and use new demo candles for fresh evidence.

See **reports/v3_broker/filters.csv**, **thresholds.csv** and **replay.csv**. Each successful retest replaces the separate **models/xau_v3_broker.joblib** file. If a retest fails, resolve the error before using a previously saved result. Retraining V3 requires a new retest. A source-model fingerprint and validation checks protect against incompatible saved results.

## Demo use

Run **v3_broker.py paper** for log-only proposals or **v3_broker.py check** to verify terminal permissions and inspect current risk restrictions. Neither sends orders. A passed terminal check alone says nothing about strategy qualification.

Only after reviewing the replay and confirming an eligible direction, the following explicit command enables automatic MT5 demo orders.

~~~powershell
.\.venv\Scripts\python.exe v3_broker.py start
~~~

This reuses the V3 demo runner, xau-v3 comment, account lock, history, trade limits, cooldown and daily stop. Existing V3 positions and results are shared with the original V3 launcher. Run one process at a time. Monitor **logs/v3_broker.log** and MT5 Trade. The runner waits for a qualifying newly closed M15 candle. Stopping with Ctrl+C leaves any open positions in MT5. See [the V3 guide](V3.md) for monitoring and uncertain orders.
