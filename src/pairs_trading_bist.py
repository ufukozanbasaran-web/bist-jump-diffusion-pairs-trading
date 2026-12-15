"""Mean-reverting jump-diffusion pairs trading on Borsa Istanbul (BIST).

Adapts the framework of Stuebinger & Endres (2018), "Pairs trading with a
mean-reverting jump-diffusion model on high-frequency data", to the
TUPRS.IS / PETKM.IS pair:

1. Log-price spread  X_t = ln P^A_t - beta * ln P^B_t  (beta by rolling OLS).
2. Overnight / weekend jumps are detected with a threshold calibrated on an
   initialisation window and removed from the training series.
3. The Ornstein-Uhlenbeck speed theta is estimated on the jump-free series
   (exact discretisation -> AR(1); the conditional MLE equals OLS).
4. Dynamic Bollinger bands  mu(t) +/- 2 sigma(t)  generate signals.
5. Net-of-cost return and annualised Sharpe ratio are reported.

Run:  python src/pairs_trading_bist.py [--source auto|yfinance|synthetic]
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("pairs_bist")
ROOT = Path(__file__).resolve().parents[1]
TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    ticker_a: str = "TUPRS.IS"
    ticker_b: str = "PETKM.IS"
    interval: str = "1d"          # "1d" or "1h"
    start: str = "2019-01-01"
    end: str | None = None
    init_days: int = 10           # jump-threshold initialisation window
    train_days: int = 30          # jump-filtered training window
    trade_days: int = 5           # out-of-sample trading window
    band_days: int = 5            # trailing window for g(t) and sigma(t)
    jump_k: float = 2.0           # threshold = mean +/- k * std of overnight moves
    band_width: float = 2.0       # Bollinger multiplier
    cost_bps: float = 10.0        # cost per unit of traded (normalised) notional
    min_theta: float = 0.0        # trade only if estimated theta > min_theta
    seed: int = 42


# --------------------------------------------------------------------------- #
# Data layer
# --------------------------------------------------------------------------- #
def _build_observations(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Return an observation table: ln_a, ln_b, overnight (bool).

    The ``overnight`` flag marks observations whose preceding step spans a
    market close (overnight or weekend). Daily bars are expanded to an
    open/close sequence so that overnight gaps (close->open) are separated
    from intraday moves (open->close).
    """
    if interval == "1d":
        rows = []
        for ts, r in df.iterrows():
            day = pd.Timestamp(ts).normalize()
            rows.append((day + pd.Timedelta(hours=10), r["a_open"], r["b_open"], True))
            rows.append((day + pd.Timedelta(hours=18), r["a_close"], r["b_close"], False))
        obs = pd.DataFrame(rows, columns=["ts", "a", "b", "overnight"]).set_index("ts")
    else:
        obs = df[["a_close", "b_close"]].rename(columns={"a_close": "a", "b_close": "b"}).copy()
        days = pd.Series(obs.index.date, index=obs.index)
        obs["overnight"] = (days != days.shift(1)).to_numpy()
    obs = obs.dropna()
    obs = obs[(obs["a"] > 0) & (obs["b"] > 0)]
    out = pd.DataFrame(
        {"ln_a": np.log(obs["a"]), "ln_b": np.log(obs["b"]), "overnight": obs["overnight"]}
    )
    out.iloc[0, out.columns.get_loc("overnight")] = False
    return out


def load_yfinance(cfg: Config) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        [cfg.ticker_a, cfg.ticker_b], start=cfg.start, end=cfg.end,
        interval=cfg.interval, auto_adjust=True, progress=False, group_by="column",
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")
    df = pd.DataFrame({
        "a_open": raw["Open"][cfg.ticker_a], "a_close": raw["Close"][cfg.ticker_a],
        "b_open": raw["Open"][cfg.ticker_b], "b_close": raw["Close"][cfg.ticker_b],
    }).dropna()
    if len(df) < 200:
        raise RuntimeError(f"too few observations from yfinance ({len(df)})")
    return df


def synthetic_prices(cfg: Config, n_days: int = 1500) -> pd.DataFrame:
    """Two cointegrated assets whose log-spread is an OU jump-diffusion.

    X: dX = theta (mu_t - X) dt + sigma dW + Z dN, with jumps arriving only
    overnight (inhomogeneous Poisson, lambda(t)=0 intraday). The common
    factor is a random walk with its own overnight gaps.
    """
    rng = np.random.default_rng(cfg.seed)
    theta, sigma = 6.0, 0.012         # per-day speed; per-sqrt(day) vol
    lam, mu_j, sig_j = 0.15, 0.0, 0.02
    beta = 0.9
    dt_intra, dt_night = 0.6, 0.4     # fractions of a day
    days = pd.bdate_range("2019-01-01", periods=n_days)
    x, f = 0.0, np.log(100.0)
    mu_slow = 0.0
    rows = []
    for d in days:
        mu_slow += rng.normal(0, 0.002)        # slowly drifting equilibrium
        mu_slow *= 0.995
        a_open = None
        for phase, dt in (("night", dt_night), ("day", dt_intra)):
            a = np.exp(-theta * dt)
            x = mu_slow + (x - mu_slow) * a + sigma * np.sqrt((1 - a**2) / (2 * theta)) * rng.normal()
            if phase == "night":
                if rng.random() < 1 - np.exp(-lam):
                    x += rng.normal(mu_j, sig_j)
                f += rng.normal(0, 0.008)
            else:
                f += rng.normal(0, 0.014)
            la, lb = beta * f + x + 0.3, f
            if phase == "night":
                a_open = (np.exp(la), np.exp(lb))
        rows.append((d, a_open[0], a_open[1], np.exp(la), np.exp(lb)))
    return pd.DataFrame(rows, columns=["date", "a_open", "b_open", "a_close", "b_close"]).set_index("date")


def load_data(cfg: Config, source: str) -> tuple[pd.DataFrame, str]:
    if source in ("auto", "yfinance"):
        try:
            df = load_yfinance(cfg)
            return _build_observations(df, cfg.interval), "yfinance"
        except Exception as exc:  # network, rate limit, delisted symbol, ...
            if source == "yfinance":
                raise
            log.warning("yfinance unavailable (%s) -> using synthetic fallback", exc)
    return _build_observations(synthetic_prices(cfg), "1d"), "synthetic"


# --------------------------------------------------------------------------- #
# Model components
# --------------------------------------------------------------------------- #
def hedge_ratio(ln_a: np.ndarray, ln_b: np.ndarray) -> float:
    """OLS slope of ln A on ln B (with intercept)."""
    return float(np.polyfit(ln_b, ln_a, 1)[0])


def jump_threshold(dx: np.ndarray, is_night: np.ndarray, k: float) -> tuple[float, float]:
    """Lower/upper threshold for overnight spread changes."""
    night = dx[is_night]
    if len(night) < 3:
        return -np.inf, np.inf
    m, s = night.mean(), night.std(ddof=1)
    return m - k * s, m + k * s


def remove_jumps(x: np.ndarray, is_night: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, int]:
    """Zero out overnight increments outside [lo, hi] and re-integrate."""
    dx = np.diff(x, prepend=x[0])
    dx[0] = 0.0
    jumps = is_night & ((dx < lo) | (dx > hi))
    dx_f = np.where(jumps, 0.0, dx)
    return x[0] + np.cumsum(dx_f), int(jumps.sum())


def estimate_ou(y: np.ndarray, dt: float) -> tuple[float, float]:
    """(theta, sigma) of a zero-mean OU process from the exact AR(1) form.

    Y_{t+dt} = a Y_t + eps,  a = exp(-theta dt),
    Var(eps) = sigma^2 (1 - a^2) / (2 theta).
    """
    y0, y1 = y[:-1], y[1:]
    a = float(np.dot(y0, y1) / np.dot(y0, y0))
    if not 0.0 < a < 1.0:
        return 0.0, float("nan")
    theta = -np.log(a) / dt
    resid = y1 - a * y0
    sigma = float(np.sqrt(resid.var(ddof=1) * 2 * theta / (1 - a**2)))
    return float(theta), sigma


# --------------------------------------------------------------------------- #
# Strategy
# --------------------------------------------------------------------------- #
def positions_from_bands(x, g, upper, lower, valid) -> np.ndarray:
    """Open beyond the bands, close on crossing g(t); flat at the end."""
    pos = np.zeros(len(x))
    cur = 0
    for i in range(len(x)):
        if not valid[i]:
            pos[i] = 0
            continue
        if cur == 0:
            if x[i] > upper[i]:
                cur = -1
            elif x[i] < lower[i]:
                cur = 1
        elif (cur == 1 and x[i] >= g[i]) or (cur == -1 and x[i] <= g[i]):
            cur = 0
        pos[i] = cur
    pos[-1] = 0  # forced close at the end of the trading window
    return pos


def run_strategy(obs: pd.DataFrame, cfg: Config) -> dict:
    ppd = max(1, int(round(obs.groupby(obs.index.date).size().median())))
    init_n, train_n = cfg.init_days * ppd, cfg.train_days * ppd
    form_n, trade_n, band_n = init_n + train_n, cfg.trade_days * ppd, cfg.band_days * ppd
    dt = 1.0 / ppd  # in days

    ln_a, ln_b = obs["ln_a"].to_numpy(), obs["ln_b"].to_numpy()
    night = obs["overnight"].to_numpy()
    idx = obs.index
    cost = cfg.cost_bps / 1e4

    frames, windows = [], []
    start = 0
    while start + form_n + trade_n <= len(obs):
        f_sl = slice(start, start + form_n)
        t_sl = slice(start + form_n, start + form_n + trade_n)
        beta = hedge_ratio(ln_a[f_sl], ln_b[f_sl])
        x_all = ln_a - beta * ln_b
        seg = slice(start, start + form_n + trade_n)
        x = x_all[seg]
        night_seg = night[seg]

        # 1) jump threshold from the initialisation window, filter training window
        dx = np.diff(x, prepend=x[0])
        lo, hi = jump_threshold(dx[:init_n], night_seg[:init_n], cfg.jump_k)
        x_tr, n_jumps = remove_jumps(x[init_n:form_n], night_seg[init_n:form_n], lo, hi)

        # 2) OU parameters on the jump-free, de-meaned (trailing mean) series
        g_tr = pd.Series(x_tr).rolling(band_n, min_periods=band_n // 2).mean().to_numpy()
        y = (x_tr - g_tr)[~np.isnan(g_tr)]
        theta, sigma = estimate_ou(y, dt) if len(y) > 10 else (0.0, float("nan"))

        # 3) dynamic Bollinger bands on the full path (trailing => no look-ahead)
        s = pd.Series(x)
        g = s.rolling(band_n, min_periods=band_n).mean().to_numpy()
        sd = s.rolling(band_n, min_periods=band_n).std().to_numpy()
        upper, lower = g + cfg.band_width * sd, g - cfg.band_width * sd
        n_form = form_n
        tradable = theta > cfg.min_theta
        valid = np.zeros(len(x), dtype=bool)
        valid[n_form:] = tradable & ~np.isnan(g[n_form:])

        pos = positions_from_bands(x[n_form:], g[n_form:], upper[n_form:], lower[n_form:], valid[n_form:])
        dx_t = np.diff(x[n_form - 1:])                  # spread change over each trading step
        prev_pos = np.concatenate([[0.0], pos[:-1]])
        gross = prev_pos * dx_t / (1 + abs(beta))       # normalise by gross exposure
        turnover = np.abs(pos - prev_pos)
        net = gross - cost * turnover

        frames.append(pd.DataFrame({
            "x": x[n_form:], "g": g[n_form:], "upper": upper[n_form:], "lower": lower[n_form:],
            "pos": pos, "gross": gross, "net": net, "window": len(windows),
        }, index=idx[t_sl]))
        windows.append({
            "start": str(idx[t_sl.start].date()), "beta": beta, "theta": theta, "sigma": sigma,
            "half_life_days": float(np.log(2) / theta) if theta > 0 else None,
            "jumps_removed": n_jumps, "traded": bool(tradable),
        })
        start += trade_n

    if not frames:
        raise RuntimeError("not enough data for a single formation + trading window")
    res = pd.concat(frames)
    return {"series": res, "windows": pd.DataFrame(windows), "ppd": ppd}


# --------------------------------------------------------------------------- #
# Performance & plots
# --------------------------------------------------------------------------- #
def performance(res: pd.DataFrame) -> dict:
    daily = res[["gross", "net"]].groupby(res.index.normalize()).sum()
    out = {}
    for col in ("gross", "net"):
        r = daily[col]
        sd = r.std(ddof=1)
        out[f"sharpe_{col}"] = float(np.sqrt(TRADING_DAYS) * r.mean() / sd) if sd > 0 else 0.0
        out[f"ann_return_{col}"] = float(r.mean() * TRADING_DAYS)
    eq = np.exp(daily["net"].cumsum())
    out["max_drawdown_net"] = float((eq / eq.cummax() - 1).min())
    out["total_return_net"] = float(eq.iloc[-1] - 1)
    out["n_trades"] = int(((res["pos"].diff().fillna(res["pos"]) != 0) & (res["pos"] != 0)).sum())
    out["n_days"] = int(len(daily))
    return out


def make_plots(res: pd.DataFrame, windows: pd.DataFrame, out_dir: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    pos = res["pos"]
    entries = pos.diff().fillna(pos)

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=False,
                           gridspec_kw={"height_ratios": [3, 1, 1.2]})
    xs = np.arange(len(res))
    ax[0].plot(xs, res["x"], lw=0.8, color="#1f3b73", label="Spread $X_t$")
    ax[0].plot(xs, res["g"], lw=0.8, color="gray", label=r"$\mu(t)$")
    ax[0].fill_between(xs, res["lower"], res["upper"], color="#9ecae1", alpha=0.35,
                       label=r"$\mu(t)\pm2\sigma(t)$")
    longs, shorts = (entries > 0) & (pos > 0), (entries < 0) & (pos < 0)
    ax[0].scatter(xs[longs.to_numpy()], res["x"][longs], marker="^", color="green", s=22, label="Long spread", zorder=3)
    ax[0].scatter(xs[shorts.to_numpy()], res["x"][shorts], marker="v", color="red", s=22, label="Short spread", zorder=3)
    ax[0].set_title(f"Spread, dynamic Bollinger bands and entries ({title})")
    ax[0].legend(ncol=5, fontsize=8, loc="upper left")
    ax[0].set_ylabel("log-spread")
    ax[1].fill_between(xs, pos, step="post", color="#555", alpha=0.7)
    ax[1].set_ylabel("Position")
    ax[1].set_xlabel("Out-of-sample observation (open/close steps)")
    ax[2].bar(np.arange(len(windows)), windows["theta"], color="#2c7fb8")
    ax[2].set_ylabel(r"$\hat\theta$ (1/day)")
    ax[2].set_xlabel("Rolling window")
    ax[2].set_title("Estimated OU mean-reversion speed per formation window", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "spread_signals.png", dpi=140)
    plt.close(fig)

    daily = res[["gross", "net"]].groupby(res.index.normalize()).sum()
    eq_g, eq_n = np.exp(daily["gross"].cumsum()), np.exp(daily["net"].cumsum())
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(eq_g.index, eq_g, color="#999", lw=1, label="Gross")
    ax[0].plot(eq_n.index, eq_n, color="#1f3b73", lw=1.4, label="Net of transaction costs")
    ax[0].axhline(1, color="k", lw=0.5)
    ax[0].set_title(f"Equity curve ({title})")
    ax[0].set_ylabel("Growth of 1 unit")
    ax[0].legend()
    ax[1].fill_between(eq_n.index, eq_n / eq_n.cummax() - 1, color="#c0392b", alpha=0.6)
    ax[1].set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curve.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["auto", "yfinance", "synthetic"], default="auto")
    p.add_argument("--interval", choices=["1d", "1h"], default="1d")
    p.add_argument("--start", default=Config.start)
    p.add_argument("--end", default=None)
    p.add_argument("--cost-bps", type=float, default=Config.cost_bps)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = Config(interval=args.interval, start=args.start, end=args.end, cost_bps=args.cost_bps)
    obs, source = load_data(cfg, args.source)
    log.info("data source: %s | observations: %d", source, len(obs))

    out = run_strategy(obs, cfg)
    metrics = performance(out["series"])
    w = out["windows"]
    metrics.update({
        "data_source": source,
        "pair": f"{cfg.ticker_a}/{cfg.ticker_b}" if source == "yfinance" else "synthetic",
        "windows": int(len(w)), "windows_traded": int(w["traded"].sum()),
        "mean_theta_per_day": float(w["theta"].mean()),
        "mean_half_life_days": float(w["half_life_days"].dropna().mean()),
        "mean_jumps_removed_per_window": float(w["jumps_removed"].mean()),
        "config": asdict(cfg),
    })
    label = "BIST: TUPRS/PETKM" if source == "yfinance" else "synthetic jump-diffusion spread"
    make_plots(out["series"], w, args.out, label)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    for k, v in metrics.items():
        if k != "config":
            log.info("%-32s %s", k, round(v, 4) if isinstance(v, float) else v)
    return metrics


if __name__ == "__main__":
    main()
