from typing import Any
import numpy as np
import pandas as pd
from scipy import optimize, stats

FREQ_MAP = {
    "daily": (None, 252),
    "weekly": ("W-FRI", 52),
    "monthly": ("ME", 12),
}


def compute_returns(
    prices: pd.DataFrame,
    frequency: str = "weekly",
    method: str = "simple",
) -> tuple[pd.DataFrame, int]:
    """
    Resample aligned adjusted prices to the chosen frequency and compute returns.
    Resampling to period-end prices before differencing reduces non-synchronous
    trading bias on HOSE.
    """
    freq_key = frequency.strip().lower()
    if freq_key not in FREQ_MAP:
        raise ValueError(f"Unsupported frequency '{frequency}'. Choose from {list(FREQ_MAP.keys())}.")

    resample_rule, periods_per_year = FREQ_MAP[freq_key]
    working_prices = prices.resample(resample_rule).last().dropna() if resample_rule else prices.copy()

    method_key = method.strip().lower()
    if method_key == "simple":
        returns = working_prices.pct_change().dropna()
    elif method_key == "log":
        returns = np.log(working_prices / working_prices.shift(1)).dropna()
    else:
        raise ValueError(f"Unsupported return method '{method}'. Choose 'simple' or 'log'.")

    if len(returns) < 12:
        raise ValueError(f"Insufficient return observations ({len(returns)}). Provide a longer price history.")

    return returns, periods_per_year


def blume_adjust(beta_ols: float) -> float:
    """Apply Blume (1975) shrinkage toward market beta = 1.0."""
    return (2.0 / 3.0) * beta_ols + (1.0 / 3.0) * 1.0


def run_capm_analysis(
    returns: pd.DataFrame,
    benchmark_col: str,
    tickers: list[str],
    rf_annual: float,
    rm_annual: float,
    periods_per_year: int = 52,
    use_blume: bool = True,
) -> pd.DataFrame:
    """
    Estimate CAPM parameters and expected returns for each selected equity.
    Uses excess returns (R - Rf_period) for OLS estimation of beta and Jensen's alpha.
    """
    bench = benchmark_col.strip().upper()
    if bench not in returns.columns:
        raise ValueError(f"Benchmark '{bench}' missing from returns DataFrame.")

    clean_tickers = [t.strip().upper() for t in tickers if t.strip().upper() in returns.columns and t.strip().upper() != bench]
    if not clean_tickers:
        raise ValueError("No valid equity tickers selected for CAPM estimation.")

    rf_period = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    erp_annual = rm_annual - rf_annual
    excess_market = returns[bench] - rf_period

    rows = []
    for ticker in clean_tickers:
        asset_ret = returns[ticker]
        excess_asset = asset_ret - rf_period

        reg = stats.linregress(excess_market.to_numpy(), excess_asset.to_numpy())
        beta_ols = float(reg.slope)
        beta_blume = float(blume_adjust(beta_ols))
        beta_used = beta_blume if use_blume else beta_ols

        alpha_annual = float(reg.intercept * periods_per_year)
        r_squared = float(reg.rvalue ** 2)
        t_stat_beta = float(reg.slope / reg.stderr) if reg.stderr > 0 else np.nan
        p_value_beta = float(reg.pvalue)

        capm_expected_return = float(rf_annual + beta_used * erp_annual)
        hist_mean_annual = float(asset_ret.mean() * periods_per_year)
        hist_vol_annual = float(asset_ret.std(ddof=1) * np.sqrt(periods_per_year))

        rows.append(
            {
                "Ticker": ticker,
                "Beta_OLS": round(beta_ols, 4),
                "Beta_Blume": round(beta_blume, 4),
                "Beta_Used": round(beta_used, 4),
                "Alpha_Annual": round(alpha_annual, 4),
                "R_Squared": round(r_squared, 4),
                "Beta_T_Stat": round(t_stat_beta, 3),
                "Beta_P_Value": round(p_value_beta, 4),
                "CAPM_Expected_Return": round(capm_expected_return, 4),
                "Hist_Mean_Return": round(hist_mean_annual, 4),
                "Annual_Volatility": round(hist_vol_annual, 4),
            }
        )

    return pd.DataFrame(rows).set_index("Ticker")


def optimize_portfolios(
    asset_returns: pd.DataFrame,
    expected_returns: pd.Series,
    rf_annual: float,
    periods_per_year: int = 52,
    max_weight: float = 0.40,
    allow_short: bool = False,
    frontier_points: int = 25,
) -> dict[str, Any]:
    """
    Solve for Minimum Variance, Maximum Sharpe (Tangency), Equal-Weight portfolios,
    and the constrained Efficient Frontier using annual covariance and CAPM expected returns.
    """
    tickers = list(expected_returns.index)
    n = len(tickers)
    if n < 2:
        raise ValueError("Select at least 2 assets for portfolio optimization.")

    lower_bound = -max_weight if allow_short else 0.0
    if not allow_short and max_weight * n < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible constraints: {n} assets with max_weight={max_weight:.0%} cannot sum to 100%."
        )

    mu = expected_returns.to_numpy(dtype=float)
    cov_annual = asset_returns[tickers].cov().to_numpy(dtype=float) * periods_per_year
    bounds = tuple((lower_bound, max_weight) for _ in range(n))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    w0 = np.full(n, 1.0 / n)

    def port_stats(w: np.ndarray) -> dict[str, float]:
        ret = float(np.dot(w, mu))
        vol = float(np.sqrt(np.dot(w, np.dot(cov_annual, w))))
        sharpe = float((ret - rf_annual) / vol) if vol > 1e-12 else 0.0
        return {"return": ret, "volatility": vol, "sharpe": sharpe}

    # 1. Minimum Variance Portfolio
    res_mvp = optimize.minimize(
        lambda w: np.dot(w, np.dot(cov_annual, w)),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    if not res_mvp.success:
        raise RuntimeError(f"Minimum variance optimization failed: {res_mvp.message}")
    w_mvp = res_mvp.x

    # 2. Maximum Sharpe (Tangency) Portfolio
    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(np.dot(w, np.dot(cov_annual, w)))
        return -((np.dot(w, mu) - rf_annual) / vol) if vol > 1e-12 else 1e6

    res_tan = optimize.minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    if not res_tan.success:
        raise RuntimeError(f"Tangency portfolio optimization failed: {res_tan.message}")
    w_tan = res_tan.x

    # 3. Constrained Efficient Frontier
    res_max_ret = optimize.minimize(
        lambda w: -np.dot(w, mu),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    min_ret = port_stats(w_mvp)["return"]
    max_ret = float(np.dot(res_max_ret.x, mu)) if res_max_ret.success else float(np.max(mu))

    frontier_rows = []
    for target_r in np.linspace(min_ret, max_ret, frontier_points):
        cons = [
            sum_constraint,
            {"type": "eq", "fun": lambda w, tr=target_r: np.dot(w, mu) - tr},
        ]
        res_f = optimize.minimize(
            lambda w: np.dot(w, np.dot(cov_annual, w)),
            w_mvp,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
        )
        if res_f.success:
            st = port_stats(res_f.x)
            frontier_rows.append({"Return": st["return"], "Volatility": st["volatility"], "Sharpe": st["sharpe"]})

    weights_df = pd.DataFrame(
        {
            "Equal_Weight": np.round(w0, 4),
            "Min_Variance": np.round(w_mvp, 4),
            "Max_Sharpe_Tangency": np.round(w_tan, 4),
        },
        index=tickers,
    )

    return {
        "weights": weights_df,
        "summary": {
            "Equal_Weight": port_stats(w0),
            "Min_Variance": port_stats(w_mvp),
            "Max_Sharpe_Tangency": port_stats(w_tan),
        },
        "efficient_frontier": pd.DataFrame(frontier_rows),
        "covariance_annual": pd.DataFrame(cov_annual, index=tickers, columns=tickers),
    }
