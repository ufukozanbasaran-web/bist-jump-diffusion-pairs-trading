# Mean-Reverting Jump–Diffusion Pairs Trading on Borsa Istanbul

A modular Python implementation of the pairs-trading framework of Stübinger & Endres (2018), applied to the BIST energy/petrochemical pair **TUPRS.IS / PETKM.IS**, accompanied by a short technical review of the underlying probability theory.

> **Disclaimer.** This is an educational research project, not investment advice. Results are a simplified backtest and are not directly comparable to the original high-frequency study.

## Overview

Spreads between related stocks mean-revert, but they are also hit by sudden **overnight and weekend gaps** that distort standard Ornstein–Uhlenbeck (OU) calibration. The strategy:

1. builds a log-price spread and hedges it with a rolling OLS ratio,
2. detects and removes overnight jumps before estimating the OU parameters,
3. trades dynamic Bollinger bands around a trailing mean,
4. reports returns and Sharpe ratio **net of transaction costs**.

| | |
|---|---|
| Review paper | [`docs/Probabilistic_Modeling_Pairs_Trading_Review.pdf`](docs/Probabilistic_Modeling_Pairs_Trading_Review.pdf) |
| Code | [`src/pairs_trading_bist.py`](src/pairs_trading_bist.py) |
| Outputs | [`results/`](results) |

## Mathematical Methodology

**Spread dynamics.** With $X_t = \ln P^A_t - \beta \ln P^B_t$, the spread follows a mean-reverting jump–diffusion

$$
dX_t = \theta\big(\mu(t) - X_t\big)\,dt + \sigma\,dW_t + \ln(J_t)\,dN_t ,
$$

where $W_t$ is a Brownian motion, $N_t$ an inhomogeneous Poisson process with intensity

$$
\lambda(t)=\begin{cases}0 & \text{intraday}\\ \lambda & \text{overnight / weekend}\end{cases}
$$

and $Z_t=\ln J_t \sim \mathcal N(\mu_J,\sigma_J^2)$ are i.i.d. log-jump sizes.

**Conditional moments** (independent $W$, $N$, $Z$):

$$
\mathbb E[X_{t+\Delta t}\mid X_t=x]= x e^{-\theta\Delta t}+\theta\!\int_t^{t+\Delta t}\! e^{-\theta(t+\Delta t-s)}\mu(s)\,ds+\mu_J\!\int_t^{t+\Delta t}\! e^{-\theta(t+\Delta t-s)}\lambda(s)\,ds
$$

$$
\mathrm{Var}(X_{t+\Delta t}\mid X_t=x)=\frac{\sigma^2}{2\theta}\big(1-e^{-2\theta\Delta t}\big)+(\mu_J^2+\sigma_J^2)\!\int_t^{t+\Delta t}\! e^{-2\theta(t+\Delta t-s)}\lambda(s)\,ds
$$

For constant parameters, $\mathbb E[X_\infty]=\mu+\lambda\mu_J/\theta$ and $\mathrm{Var}(X_\infty)=\frac{\sigma^2+\lambda(\mu_J^2+\sigma_J^2)}{2\theta}$: jumps inflate the spread variance relative to a pure OU diffusion.

**Calibration pipeline** (rolling windows: 10-day initialisation + 30-day training = 40-day formation, then 5-day out-of-sample trading):

| Step | Description |
|---|---|
| Jump extraction | Threshold $\bar{\Delta X}^{night} \pm k\, s^{night}$ ($k=2$) from the initialisation window; exceeding overnight moves are zeroed in the training window |
| Drift adjustment | Trailing 5-day mean $g(t)$; $Y_t = X_t - g(t)$ |
| OU estimation | Exact discretisation $Y_{t+\Delta t}=aY_t+\varepsilon$, $a=e^{-\theta\Delta t}$ (conditional MLE = OLS), giving $\hat\theta=-\ln\hat a/\Delta t$ and $\hat\sigma$. Windows with $\hat\theta\le 0$ are skipped |
| Signals | Bands $\mu(t)\pm2\sigma(t)$ from trailing mean/std. Short spread above the upper band, long below the lower band, close on crossing $\mu(t)$ or at the end of the window |
| Performance | PnL $=\text{pos}\cdot\Delta X/(1+|\beta|)-c\,|\Delta\text{pos}|$; Sharpe $=\sqrt{252}\,\bar r/s_r$ on daily returns |

## BIST Adaptation

- **Data:** daily Yahoo Finance bars (`yfinance`, adjusted) for `TUPRS.IS` and `PETKM.IS`. Each bar is expanded to an *open → close* sequence so that overnight gaps (close → open) are isolated from intraday moves. Hourly bars (`--interval 1h`) are also supported (limited by Yahoo's history).
- **Costs:** 10 bps per unit of traded normalised notional (adjustable via `--cost-bps`).
- **Fallback:** if `yfinance` is unreachable, the program falls back to a synthetic OU jump-diffusion spread with overnight-only Poisson jumps, so the pipeline always runs (`--source synthetic` forces it).

## Installation & Usage

```bash
pip install -r requirements.txt
python src/pairs_trading_bist.py                      # BIST data, synthetic fallback if offline
python src/pairs_trading_bist.py --source synthetic   # force synthetic data
python src/pairs_trading_bist.py --cost-bps 5 --start 2021-01-01
```

Outputs: `results/spread_signals.png`, `results/equity_curve.png`, `results/metrics.json`.

## Results

BIST run, `TUPRS.IS / PETKM.IS`, daily data from 2019-01-01 to December 2026, 392 rolling windows, 10 bps costs:

| Metric | Gross | Net of costs |
|---|---|---|
| Annualised return | 2.4% | −1.8% |
| Sharpe ratio | 0.19 | −0.15 |
| Maximum drawdown (net) | – | −39.6% |
| Total return (net) | – | −13.0% |
| Trades | 161 | |

Mean estimated reversion speed $\hat\theta\approx0.43$/day (half-life ≈ 2 days); ≈3.7 overnight jumps removed per window.

![Spread and signals](results/spread_signals.png)

![Equity curve](results/equity_curve.png)

*Spread panel: trading-window segments are concatenated and each uses its own hedge ratio, so level shifts appear at window boundaries.*

**Interpretation.** The pair shows fast statistical mean reversion, yet the simple daily-bar version has no robust edge after costs: gross alpha is small and turnover consumes it. The original study reports a 5.30 net Sharpe on minute data for S&P 500 oil stocks; with only two daily observations per day, a 5-day band window is noisy, and BIST has higher costs, regime shifts (e.g. 2021–2023) and fewer liquid pairs. This is a useful negative result.

A synthetic sanity check (`results/synthetic_demo/`) with a genuinely mean-reverting jump-diffusion spread yields a net Sharpe of ≈3.9, confirming that the pipeline recovers an edge when the model assumptions hold.

## Limitations & Future Work

- Only one pair is traded; the paper ranks and selects the top-10 pairs by $\theta$ and jump frequency.
- Daily bars approximate "overnight vs. intraday" with open/close; intraday data would give a closer replication.
- Execution at observed prices, no slippage, short-selling constraints or borrow costs.
- Parameters ($k$, band width, window lengths) are fixed, not optimised.
- Extension to a BIST-wide pair universe and general Lévy jump processes.

## Reference

J. Stübinger and S. Endres, "Pairs trading with a mean-reverting jump–diffusion model on high-frequency data," *Quantitative Finance*, vol. 18, no. 10, pp. 1735–1751, 2018. doi:10.1080/14697688.2017.1417624

## Repository Structure

```
├── docs/      Review paper (PDF)
├── src/       pairs_trading_bist.py
├── results/   Figures and metrics (BIST) + synthetic_demo/
├── requirements.txt
└── README.md
```
