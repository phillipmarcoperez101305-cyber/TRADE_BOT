# XAU/USD trading with MetaTrader 5

**[V5 guide for Windows and MT5 demo accounts](V5.md)**. V5 tests Buy and Sell breakouts and retests independently. It reports results by session and compares five benchmarks. Use **v5.py train** for research and **v5.py paper** for simulated P/L. **v5.py run** trains, then automatically starts demo execution if the checks pass or switches to paper monitoring after a strategy rejection. The separate [forward command](V5.md#ongoing-experimental-mt5-demo-orders) can place ongoing experimental demo trades even after failed profitability tests. Keep **DRY_RUN=True** for V5.

**[V4 guide for MT5 demo accounts](V4.md)**. Train on broker M15 candles with trend and pullback entries, broker spread estimates, break-even and trailing stops, monthly reports and a final profitability check before demo startup. The **run** command can place demo orders automatically after passing the checks. Use **train** for research only. V1 through V3 remain available.

**[V3 setup and upgrade guide](V3.md)** — train on paired Dukascopy Bid and Ask CSVs, evaluate bullish, bearish and sideways periods and reserve recent MT5 history for a separate broker test. V3 runs on demo accounts only. To use an existing V2 folder follow the V3 updater steps. New installations can follow steps 1 to 3 below and then switch to V3.md.

**[V2 demo trading](V2.md)**. V2 adds separate Buy and Sell models, closed H1 and H4 confirmation, M15 momentum, four walk-forward tests, position-level demo results and a loss cooldown. Use the upgrade instructions if you already have the original project. For a fresh setup, complete steps 1 to 3 here and then follow the V2 guide. Keep the original bot stopped during a switch.

## Original strategy and shared setup

V1 trains a three-class LightGBM model on completed broker candles, measures performance on a later period and runs the same features against MT5. Start with a **demo account**. The default `DRY_RUN=True` logs proposed orders without sending requests to the trade server.

Gold CFDs are leveraged. A stop may fill beyond its trigger. The risk budget and drawdown threshold cannot guarantee a maximum loss. No trained model, performance claim or credentials are included.

## 1. Prepare Windows and the terminal

1. Install **64-bit CPython 3.11** from [python.org](https://www.python.org/downloads/windows/) with the Python launcher. Python 3.12 x64 is also suitable. Install your broker's **MetaTrader 5 desktop terminal** on the same Windows computer. The official MT5 Python extension needs Windows.
2. Open MT5. Choose **File → Login to Trade Account** and sign in to your broker's demo server with a trading password. Confirm the account number, server and moving quotes during market hours. Keep the terminal running under the same Windows user as Python.
3. Open **View → Market Watch** (Ctrl+M). Press **Ctrl+U** to open Symbols, search for your exact gold contract and choose **Show Symbol** if hidden. Close Symbols. In Market Watch, right-click the contract, choose **Specification** and check its quote digits, tick size, lot limits and trading hours. Open **Chart Window** and choose **M15**.
4. Open **Tools → Options** (Ctrl+O) → **Charts**. Start with **Max bars in chart** set to **50,000**, press **OK**, then restart MT5. For more history, increase the limit in stages or select **Unlimited** if memory permits. Disable chart auto-scroll temporarily and press **Home** repeatedly to request older bars. Wait for synchronization. Increasing this limit may require considerable memory.
5. For demo order testing, open **Tools → Options → Expert Advisors**. Check **Allow algorithmic trading** and clear **Disable automated trading via external Python API**. Click **OK**, then enable **Algo Trading** on the main toolbar (Ctrl+E). Confirm the enabled icon. These permissions allow order transmission from external processes. You can leave them disabled during data collection and dry runs.
6. Enable automatic clock synchronization in Windows. The bot checks quote age and the time since the new candle opened.

## 2. Install and configure

Extract the archive. Open PowerShell **inside the extracted project folder** containing `train.py`. These commands use the virtual environment directly and work without activating it.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
Copy-Item .env.example .env
notepad .env
```

Copy the example only on first setup. Process environment variables take precedence over `.env`. Keep the file private. MT5 supplies the authenticated session. No password is stored in the project.

| Setting | How to choose it |
|---|---|
| `MT5_SYMBOL`, `MT5_TIMEFRAME` | Defaults are XAUUSD and M15. The wrapper tries the configured gold name first, then XAUUSD, XAUUSDm and GOLD. Enter a custom name such as XAUUSD.a exactly. Fixed intervals M1 through D1 supported by MT5 are listed in config.py. |
| `MT5_PATH`, `MT5_LOGIN` | When several terminals are installed, set a full path such as `C:\Program Files\MetaTrader 5\terminal64.exe`. Enter the intended account number for an identity check. The general bot.py execution mode requires this setting. The demo launcher can pin the verified demo login automatically. |
| `BROKER_TIMEZONE` | Set the IANA timezone whose local time and daylight-saving schedule match the server. The default assumes UTC. Check against Market Watch. |
| `MT5_TIMESTAMP_SHIFT_HOURS` | Leave at 0 for UTC epochs. If raw quote times are consistently two hours ahead of UTC, set 2 to subtract two hours before conversion. The shift applies to bars, ticks and position times. A fixed correction cannot model a changing raw timestamp offset. Verify historical alignment around DST changes before using such feeds. |
| `SESSION_START_HOUR`, `SESSION_END_HOUR` | Broker-local integer hours, start inclusive, end exclusive. 0 and 24 allow all hours. 22 and 4 span midnight. |
| `RISK_PER_TRADE`, `DAILY_MAX_DRAWDOWN` | Fractions of account equity. Defaults risk 1% per entry and latch the daily entry stop at 3% below the highest observed account equity that broker day. |
| `MAX_OPEN_TRADES`, `MAGIC_NUMBER` | One strategy position by default. Assign a unique magic number per strategy. The count covers the entire account for that magic number. A pending strategy order blocks new entries. |
| `MAX_SPREAD_POINTS`, `SLIPPAGE_POINTS`, `DEVIATION_POINTS` | All in broker points. Defaults are 35 for the spread cap, 3 for simulated slippage and the sizing allowance, and 10 for requested deal deviation. With point 0.01, 35 points equal 0.35 price units. Market execution can ignore deviation. |
| `SL_ATR`, `TP_ATR`, `HORIZON_BARS` | Default stop 1.5 ATR, take profit 2 ATR and time limit 16 trading candles. |
| `INITIAL_EQUITY`, `COMMISSION_PER_LOT` | Starting backtest equity and round-trip commission per lot in account currency. Defaults are 10000 and 0. Enter your fee schedule. Live size uses account equity. |
| `MIN_PROBABILITY` | Directional confidence cutoff, default 0.50. If no prediction qualifies, the strategy remains flat. |
| `MAX_QUOTE_AGE_SECONDS`, `MAX_ENTRY_DELAY_SECONDS` | Default maximum quote age 10 seconds and entry delay 30 seconds. Missed opportunities are skipped. |

## 3. Verify the connection

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe mt5_client.py
```

The tests use fabricated candles and a fake API, including simulated disconnections and orders. Outputs from those tests have no investment significance. The second command is read-only and uses the actual terminal. Compare the selected symbol, account, broker clock, current candle opening time, spread, point size, lot step and quote age to MT5. During active trading the quote age should be close to zero. Investigate stale quotes, unexpected symbols or large clock differences before continuing.

### If MT5 reports error −3 during symbol selection

MT5 could not allocate memory for the request. Close unused charts and reduce **Max bars in chart** to **50,000** or **10,000**, then exit and reopen MT5. Make sure the exact gold name shown on the chart is visible in Market Watch and set `MT5_SYMBOL` in `.env` to that name. With multiple terminals, set `MT5_PATH` to the intended terminal64.exe. Run `mt5_client.py` again before training. The client skips selection for a visible symbol. If the error persists, check Windows Task Manager → Performance → Memory and the latest MT5 Toolbox → Journal messages.

**For V3, continue with [paired data](V3.md#2-get-bid-and-ask-data). For V2, continue with [train and review](V2.md#train-and-review).** The remaining steps apply to V1.

## 4. Train and backtest

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe backtest.py
```

Training discovers the history visible to the terminal, requests overlapping UTC ranges with `copy_rates_range`, checks both endpoints and counts, reduces failed chunks, deduplicates timestamps and removes the newest bar. The terminal and broker determine the earliest accessible date. History probes may report `-4` at the edge. Check the printed dates and count. If a rollover or incomplete range prevents verification, resynchronize the chart and rerun. At least 1,200 bars are used for indicator warm-up. Each chronological block must also have enough labeled examples.

Training prints per-class precision and recall before execution filters. Both commands print trade count, win rate, profit factor, maximum drawdown, net return, annualized daily Sharpe and final equity after the execution filters. Profit factor is gross gains divided by absolute gross losses. Sharpe uses changes in broker-day closing equity, zero risk-free rate and a square-root-of-252 multiplier. An undefined ratio prints `nan`, or `inf` for profits with no losses.

The atomic save to `models/xau_model.joblib` includes the calibrated estimator, ordered features, broker contract, split dates, configuration signature and held-out bars with causal features. The backtest can then run offline. **Load only artifacts you trained and trust.** Joblib files can execute code. Retrain after changes to the symbol, timeframe, clock settings, spread cap, ATR barriers, horizon or simulated slippage, and after changing feature logic or package versions.

### Timing and labels

- Candle times are opening times. The live feed reserves position zero for rollover detection. Only the deduplicated slice ending immediately before it reaches feature calculation. The newest bar is also excluded when the market is closed.
- Features include log returns, volatility, Wilder-style ATR and RSI, EMA spreads, signed body and wick ratios, spread in points, a spread eligibility flag and broker-local cyclical time. Finite exponential weights limit history to the same input window used live.
- A forecast after bar t can first enter at the open of t+1. For each of Buy and Sell, the target tests whether its ATR take-profit is reached before its stop within the next H bars. The first winning direction receives +1 or −1. Both losing, a tie or a timeout gives 0. A same-bar stop and profit collision counts as a stop. The last H samples have unknown targets and are excluded from classification.
- After warm-up, the chronological blocks are approximately 65% fitting, 15% calibration and 20% testing. The last H candidate signals before each boundary are purged so their future windows cannot overlap the next block. The base LightGBM model is frozen before sigmoid calibration. No test labels participate in fitting, calibration or threshold selection.
- The final test rows remain available to simulate trading and liquidation. Repeatedly tuning parameters against this report compromises its independence. Reserve a fresh later period for a new evaluation.

### Execution assumptions

Historical candles represent bid OHLC. Ask prices use the preceding completed bar's spread throughout each simulated bar. The backtester charges adverse slippage on entries, stop fills and market exits. A stop gap fills at the worse opening quote plus adverse slippage. A take-profit fills at its limit. Time exits occur at the next open after H bars. Remaining positions close at the end of the test. Entry across a missing interval is skipped.

Sizing divides the equity risk budget by the per-lot loss at the rounded stop, including estimated stop slippage and commission. The contract supplies tick size and tick value in account currency. Volumes round down to the permitted grid, cap at the maximum and skip below the minimum. Broker stop distances are checked.

Historical tick values and contract rules use the training-time snapshot. The simulator samples equity at opens and closes, so it can miss intrabar drawdown. It cannot reconstruct tick order, true historical ask prices, financing, margin calls, changing FX conversion rates, liquidity, requotes or latency. Compare results with demo fills and stress higher costs.

## 5. Run in dry mode first

Keep `DRY_RUN=True`. Leave the MT5 terminal connected and run the following command.

```powershell
.\.venv\Scripts\python.exe bot.py
```

Expect the startup mode to read **paper**. Inspect `logs/bot.log` or use a second PowerShell window in this folder.

```powershell
Get-Content .\logs\bot.log -Tail 30 -Wait
```

The runner polls about once per second when connected. It claims each new closed timestamp in SQLite before inference and skips stale bars. A crash can therefore skip a signal. Paper mode logs proposed requests and reads actual terminal exposure. It creates no virtual positions and never calls `order_send`. For simulated portfolio results use the backtester.

**Ctrl+C** stops polling. Existing positions remain open. Their broker-side SL and TP remain in effect if accepted, while time exits require an active bot and terminal.

## 6. Send orders to a demo account only

Use `demo.py` for demo execution. Leave `DRY_RUN=True` in the file and shell. Stop other bot processes, sign in to the intended demo account and check both trading permissions from step 1. Do not switch accounts while running. The launcher verifies MT5's demo account type, pins the login and server, and checks the account again before sending. Use a dedicated terminal and a unique magic number. A trade request and an MT5 account change cannot be made atomic from Python.

Run this check during market hours. It checks the model, terminal permissions, account type, symbol, candle clock and quote freshness without placing orders.

```powershell
.\.venv\Scripts\python.exe demo.py
```

Once you see **DEMO CHECK PASSED**, verify the broker's order validation path while the market is open. Keep `DRY_RUN=True` and use a demo account. This builds a minimum-volume Sell example with stops from closed bars, calls only the MT5 preflight and exits. It never calls `order_send`.

```powershell
.\.venv\Scripts\python.exe mt5_client.py --check-order
```

Look for **ORDER CHECK PASSED. No order sent.** If the API rejects a positional request with error −2 and "Unnamed arguments not allowed", the client can check individual named fields and verifies the request echoed by MT5. Other parameter errors stop validation. A later order still requires its own successful check. The bot never retries a send to try another calling convention.

After both checks pass, choose one command. The first command runs the strategy at your configured confidence threshold.

```powershell
.\.venv\Scripts\python.exe demo.py --start
```

The optional execution test below uses a one-third cutoff for this session. This allows any winning Buy or Sell class through the probability filter. It can generate many demo orders, especially when a model favors one direction. Hold, spread, session, position, drawdown, freshness and sizing checks still apply. No order is forced. This tests plumbing and fills. It does not establish that the strategy is profitable.

```powershell
.\.venv\Scripts\python.exe demo.py --start --execution-test
```

Both start commands enable actual simulated broker orders only for the running demo process. They cap the sizing budget at 0.5% of demo equity per trade or the configured risk, whichever is smaller, and limit the strategy to one open position. They preserve your .env and model. Look for **DEMO ORDERS ENABLED**. Entries are evaluated on fresh closed candles. Check **Toolbox → Trade** and **History** against `logs/bot.log`. Ctrl+C stops polling and leaves positions open. Time exits require the bot to remain running. Disable external trading permissions when finished.

If you receive an uncertain submission, follow the reconciliation procedure below. Use `demo.py --acknowledge-reconciled` for this launcher, then start it separately.

### Understand skipped demo entries

A successful order preflight checks the sample request only. On each new signal, a wider ATR stop can push even the broker's minimum lot over the current risk budget. The log separates `Skipped sizing` (equity, budget and minimum-volume loss including costs), `Skipped invalid stops` (quote, barriers and required distance) and invalid ATR. The strategy does not round up to force a trade.

For a previous Sell signal you can estimate the calculation without sending or checking an order. Use the UTC **bar opening time** from the signal line and the approximate account equity in account currency. Replace both example values for your own signal. Omitting `--equity` uses current equity.

```powershell
.\.venv\Scripts\python.exe mt5_client.py --explain-sell 2026-01-05T10:00:00Z --equity 3000
```

The estimate uses completed history through that candle, the closing bid, current symbol specifications and the demo risk cap. It cannot recover an unrecorded entry tick or historical changes to the contract. This diagnostic requires a demo account and `DRY_RUN=True`.

### General execution mode

The separate `bot.py` entry point supports funded accounts. It requires `DRY_RUN=False` and an explicit `MT5_LOGIN` for order transmission. Keep these settings disabled for demo.py. Recheck account, permissions, symbol and model provenance before any funded deployment. The trained server, currency, symbol and price grid must match, and losses can exceed the intended risk.

### Recovery and monitoring

- Reads and order checks retry through bounded initialization attempts. API errors include `last_error()`. The broker's trade retcode and comment explain order rejections. Filling choices use the symbol bitmask and only allow RETURN outside Market Execution. Every send requires a successful `order_check`.
- The daily stop blocks new entries for the rest of the broker day. It leaves broker protection and timed exit logic active. It tracks total account equity, including unrelated trades and cash flows, from the first observation each day. Outages can hide interim equity peaks. Paper and live state are separate. Preserve the `state` directory across restarts.
- An uncertain send, partial fill or failed reconciliation halts the process with a persistent marker. Immediately check MT5 **Toolbox → Trade** and **History**, including open orders, actual volume and protective levels. Resolve unexpected exposure manually. Once you have reconciled the account, use the command below with the same login, mode and magic number. It clears only the pending marker and exits. Start the bot separately afterward.
- Protect the logs, model and state directory. Monitor terminal connectivity, available margin, log rotation and process exits. Never rely on an automatic restart to resolve uncertain exposure.

```powershell
.\.venv\Scripts\python.exe bot.py --acknowledge-reconciled
```

Official references include [MT5 Python integration](https://www.mql5.com/en/docs/python_metatrader5), [bar ranges and UTC](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py), [order filling policies](https://www.mql5.com/en/docs/constants/tradingconstants/orderproperties#enum_order_type_filling) and [trade validation](https://www.mql5.com/en/docs/python_metatrader5/mt5ordercheck_py).

## 7. Research win rate without changing the demo

Run `winrate.py` in the project folder with your existing model. The default command is offline. It does not send orders, edit settings, change the model or update the demo process.

```powershell
.\.venv\Scripts\python.exe winrate.py
```

The baseline matches the demo execution test with one position, risk capped at 0.5%, and a one-third confidence cutoff. The study compares nine cutoffs with and without directional EMA20/50/200 alignment. It keeps the configured stop, target, spread cap and holding period. Selection uses the first 60% of stored test bars minus one holding horizon. Each simulation starts flat and liquidates at the end. Only profitable candidates with at least 100 trades and profit factor above one are eligible. The Wilson lower score ranks win rates while penalizing small samples. It cannot account for strategy selection or dependence among trades. If no rule qualifies, the script evaluates the baseline and reports the fallback.

The last 40% compares the selected rule with the demo, Buy-only and Sell-only controls, plus additional slippage. Non-wins include breakeven trades. Mean payoffs can be unavailable when profit factor is undefined or exactly one. Check net profit, average losses and drawdown alongside win rate. A 90% observed rate is a research target and carries no promise for future trades.

If you previously reviewed results on these candles, this comparison is exploratory. To simulate on closed bars after the saved model's final test timestamp, keep the same model and settings and run the following command once enough new history has accumulated. It requires the same MT5 server and price grid and uses the original contract snapshot. It does not read executed deals or calculate your actual demo account performance.

```powershell
.\.venv\Scripts\python.exe winrate.py --forward
```

Avoid retuning based on later results. Treat fewer than 100 forward trades as inconclusive. New periods can still have different trading conditions and costs.
