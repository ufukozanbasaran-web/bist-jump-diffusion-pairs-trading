# Jump–Diffusion Pairs Trading on BIST

*Coursework review & empirical Python experiment*

This project has two parts: a short probability-theory review of the paper by Stübinger & Endres (2018), and a Python experiment based on it.

I wanted to understand the stochastic model in the paper (an Ornstein–Uhlenbeck process with overnight Poisson jumps) and see what it gives on **daily** Borsa Istanbul data for the pair **TUPRS.IS / PETKM.IS**. The original paper uses minute-level S&P 500 data, so I don't expect to reproduce its results. This is a learning exercise, not a trading recommendation.

- Review paper: [`docs/Probabilistic_Modeling_Pairs_Trading_Review.pdf`](docs/Probabilistic_Modeling_Pairs_Trading_Review.pdf)
- Code: [`src/pairs_trading_bist.py`](src/pairs_trading_bist.py)
- Outputs: [`results/`](results)

## Idea

Prices of two related stocks can drift apart and come back, so their log-price spread may mean-revert. Overnight gaps make this harder to model, because they are sudden jumps rather than smooth noise. The approach is to:

1. build a hedged log-price spread (rolling OLS hedge ratio),
2. detect and remove overnight jumps before fitting the mean reversion speed,
3. trade when the spread leaves a moving Bollinger band,
4. measure return and Sharpe ratio after transaction costs.

## Mathematical Background

With $X_t = \ln P^A_t - \beta \ln P^B_t$, the spread follows

$$
dX_t = \theta\big(\mu(t) - X_t\big)\,dt + \sigma\,dW_t + \ln(J_t)\,dN_t ,
$$

where $W_t$ is a Brownian motion and $N_t$ is a Poisson process whose intensity is nonzero only overnight and on weekends:

$$
\lambda(t)=\begin{cases}0 & \text{intraday}\\ \lambda & \text{overnight / weekend}\end{cases}
$$

The log-jump sizes $Z_t=\ln J_t \sim \mathcal N(\mu_J,\sigma_J^2)$ are i.i.d. and independent of $W$ and $N$. Under these assumptions the conditional moments are:

$$
\mathbb E[X_{t+\Delta t}\mid X_t=x]= x e^{-\theta\Delta t}+\theta\!\int_t^{t+\Delta t}\! e^{-\theta(t+\Delta t-s)}\mu(s)\,ds+\mu_J\!\int_t^{t+\Delta t}\! e^{-\theta(t+\Delta t-s)}\lambda(s)\,ds
$$

$$
\mathrm{Var}(X_{t+\Delta t}\mid X_t=x)=\frac{\sigma^2}{2\theta}\big(1-e^{-2\theta\Delta t}\big)+(\mu_J^2+\sigma_J^2)\!\int_t^{t+\Delta t}\! e^{-2\theta(t+\Delta t-s)}\lambda(s)\,ds
$$

For constant parameters, $\mathbb E[X_\infty]=\mu+\lambda\mu_J/\theta$ and $\mathrm{Var}(X_\infty)=\frac{\sigma^2+\lambda(\mu_J^2+\sigma_J^2)}{2\theta}$, so jumps increase the spread variance compared with a pure OU process.

## Implementation

Rolling windows: 10 days to calibrate the jump threshold, 30 days of training, then 5 days of out-of-sample trading.

| Step | What the code does |
|---|---|
| Jump extraction | Threshold $\bar{\Delta X}^{night} \pm k\, s^{night}$ with $k=2$ from the first 10 days; larger overnight moves are removed from the training window |
| Detrending | Subtract a trailing 5-day mean $g(t)$: $Y_t = X_t - g(t)$ |
| OU estimation | Exact discretisation $Y_{t+\Delta t}=aY_t+\varepsilon$, $a=e^{-\theta\Delta t}$ (conditional MLE equals OLS), so $\hat\theta=-\ln\hat a/\Delta t$. Windows with $\hat\theta\le 0$ are skipped |
| Signals | Bands $\mu(t)\pm2\sigma(t)$ from trailing mean and std. Short above the upper band, long below the lower band, close at $\mu(t)$ or at the end of the window |
| Performance | PnL $=\text{pos}\cdot\Delta X/(1+|\beta|)-c\,|\Delta\text{pos}|$; Sharpe $=\sqrt{252}\,\bar r/s_r$ on daily returns |

**Data.** Daily adjusted prices from Yahoo Finance (`yfinance`). Each daily bar is split into close→open (overnight) and open→close (intraday) steps so the gaps can be treated separately. Hourly bars (`--interval 1h`) are also supported. Costs are 10 bps per unit of traded notional (`--cost-bps`).

**Fallback.** If `yfinance` cannot be reached, the code switches to a synthetic OU spread with overnight-only Poisson jumps (`--source synthetic` forces this), so it always runs.

## Installation & Usage

```bash
pip install -r requirements.txt
python src/pairs_trading_bist.py                      # BIST data, synthetic fallback if offline
python src/pairs_trading_bist.py --source synthetic   # force synthetic data
python src/pairs_trading_bist.py --cost-bps 5 --start 2021-01-01
```

It writes `results/spread_signals.png`, `results/equity_curve.png` and `results/metrics.json`.

## Results

`TUPRS.IS / PETKM.IS`, daily data from 2019-01-01 to December 2026, 392 rolling windows, 10 bps costs:

| Metric | Gross | Net of costs |
|---|---|---|
| Annualised return | 2.4% | −1.8% |
| Sharpe ratio | 0.19 | −0.15 |
| Maximum drawdown (net) | – | −39.6% |
| Total return (net) | – | −13.0% |
| Trades | 161 | |

The estimated reversion speed is $\hat\theta\approx0.43$/day (half-life about 2 days), and about 3.7 overnight jumps are removed per window.

![Spread and signals](results/spread_signals.png)

![Equity curve](results/equity_curve.png)

*In the top panel, trading windows are concatenated and each uses its own hedge ratio, so level shifts appear at window boundaries.*

**What I take from this.** The spread does mean-revert statistically, but on daily data the strategy has almost no edge before costs, and transaction costs turn it negative. Likely reasons: only two observations per day, a noisy 5-day band window, a single pair instead of the paper's top-10 selection, and a market with structural breaks. This is a negative result, and I think it's still useful.

As a sanity check, on a synthetic spread that really follows a jump–diffusion (`results/synthetic_demo/`), the same code gets a net Sharpe of about 3.9. So the implementation works when the model assumptions hold.

## Limitations

- Only one pair is traded; the paper selects pairs by $\theta$ and jump frequency.
- Daily open/close is only a rough proxy for overnight vs. intraday; intraday data would be closer to the paper.
- No slippage, borrowing costs or short-selling constraints.
- Parameters ($k$, band width, window lengths) are fixed and not tuned.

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

## Note

I used AI tools to help with the documentation and the code structure. I verified all mathematical derivations and interpretations myself.
