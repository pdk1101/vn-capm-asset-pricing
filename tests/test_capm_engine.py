import numpy as np
import pandas as pd
import pytest
from src.capm_engine import blume_adjust, compute_returns, optimize_portfolios, run_capm_analysis


def _make_synthetic_returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-06", periods=150, freq="W-FRI")
    mkt = rng.normal(0.002, 0.025, size=150)
    rf_w = (1.0438) ** (1 / 52) - 1.0

    # Asset A has true beta = 1.2; Asset B has true beta = 0.7; CLONE equals market
    asset_a = rf_w + 1.2 * (mkt - rf_w) + rng.normal(0.0, 0.01, size=150)
    asset_b = rf_w + 0.7 * (mkt - rf_w) + rng.normal(0.0, 0.01, size=150)

    return pd.DataFrame(
        {"VNINDEX": mkt, "FPT": asset_a, "TCB": asset_b, "CLONE": mkt},
        index=dates,
    )


def test_blume_adjustment():
    assert pytest.approx(blume_adjust(1.3), rel=1e-6) == (2 / 3) * 1.3 + (1 / 3)
    assert pytest.approx(blume_adjust(1.0), rel=1e-6) == 1.0


def test_capm_beta_and_expected_return():
    rets = _make_synthetic_returns()
    rf = 0.0438
    rm = 0.1236
    table = run_capm_analysis(
        returns=rets,
        benchmark_col="VNINDEX",
        tickers=["FPT", "TCB", "CLONE"],
        rf_annual=rf,
        rm_annual=rm,
        periods_per_year=52,
        use_blume=False,
    )

    assert pytest.approx(table.loc["CLONE", "Beta_OLS"], abs=1e-6) == 1.0
    assert pytest.approx(table.loc["CLONE", "R_Squared"], abs=1e-6) == 1.0
    assert pytest.approx(table.loc["CLONE", "CAPM_Expected_Return"], abs=1e-4) == rm
    assert 1.10 < table.loc["FPT", "Beta_OLS"] < 1.30
    assert 0.60 < table.loc["TCB", "Beta_OLS"] < 0.80


def test_portfolio_optimization_constraints():
    rets = _make_synthetic_returns()
    rf = 0.0438
    rm = 0.1236
    capm_df = run_capm_analysis(rets, "VNINDEX", ["FPT", "TCB", "CLONE"], rf, rm, 52, use_blume=True)

    opt = optimize_portfolios(
        asset_returns=rets[["FPT", "TCB", "CLONE"]],
        expected_returns=capm_df["CAPM_Expected_Return"],
        rf_annual=rf,
        periods_per_year=52,
        max_weight=0.50,
        allow_short=False,
    )

    weights = opt["weights"]
    for col in weights.columns:
        assert pytest.approx(weights[col].sum(), abs=1e-3) == 1.0
        assert (weights[col] >= -1e-6).all()
        assert (weights[col] <= 0.50 + 1e-6).all()

    assert opt["summary"]["Max_Sharpe_Tangency"]["sharpe"] >= opt["summary"]["Equal_Weight"]["sharpe"] - 1e-5
