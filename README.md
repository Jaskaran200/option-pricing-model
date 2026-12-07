# USD/CNY Options: Pricing, Volatility Forecasting and Risk

Pricing, volatility forecasting, Value-at-Risk and delta hedging for USD/CNY, with out-of-sample tests from January 2022 to April 2025.

## Key results
| Question | Result |
|---|---|
| Best one-day volatility forecast (QLIKE) | GARCH(1,1) with Student-t errors, ahead of EWMA, GARCH-normal and 63-day rolling |
| 99% one-day VaR, about 8.4 breaches expected | GARCH-t: 9 (Kupiec p = 0.83). GARCH-normal: 19 (p = 0.002), rejected |
| Delta hedging a short 1-month ATM call, 39 trades | P&L standard deviation falls from 103 bp (unhedged) to 25 bp (hedged) |
| Monte Carlo variance reduction | Control variate: about 3x. Antithetic: about 1.5x |

## Contents
- `Option_Pricing_USD_CNY_Jaskaran.ipynb`: analysis with saved outputs
- `fxoptions.py`: Garman-Kohlhagen, Greeks, CRR (European and American), Monte Carlo, GARCH by maximum likelihood, VaR test, hedging
- `test_fxoptions.py`: put-call parity, method agreement, Greeks against finite differences, hedging on simulated paths
- `USDCNY.csv`: daily data from Yahoo Finance

## Method notes
- Sample starts 12 August 2015, after the reform of the CNY fixing.
- Yahoo data has one-day spikes that reverse. Removing prints more than 0.75% from the 5-day centred median drops 26 points and moves lag-1 autocorrelation from -0.16 to -0.05.
- GARCH parameters are estimated on 2015-2021 only.
- CNY is the domestic currency (`r`), USD the foreign currency (`q`).

## Limitations
- Rates are constant assumptions (CNY 2%, USD 5%), including through the hedging backtest.
- Options are priced with forecast volatility; no market option quotes are used.
- The cleaning rule looks two days ahead, so it is a data-quality step, not a trading signal, and the results depend on its threshold.
- Weekly and daily hedging give similar risk here, unlike on simulated data, so more frequent hedging added little on this series.
- 39 hedging trades and about 840 test days are small samples.
- The data is for onshore USD/CNY; the analysis ignores trading restrictions on that market.

## Run
```
pip install -r requirements.txt
pytest
jupyter notebook Option_Pricing_USD_CNY_Jaskaran.ipynb
```
