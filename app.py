import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.capm_engine import compute_returns, optimize_portfolios, run_capm_analysis
from src.data_loader import load_assumptions, load_price_data, load_reliable_sources

st.set_page_config(
    page_title="Vietnam Equity CAPM & Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
)

st.title("Vietnam Equity CAPM & Optimal Portfolio Engine")
st.caption(
    "Empirical Capital Asset Pricing Model (CAPM), Security Market Line (SML), and Constrained "
    "Mean-Variance Optimization for HOSE Equities"
)

# 1. Load baseline configuration and source documentation
assumptions = load_assumptions()
sources_df = load_reliable_sources()

# 2. Sidebar controls
st.sidebar.header("1. Data Source & Benchmark")
uploaded_file = st.sidebar.file_uploader(
    "Upload aligned adjusted prices CSV (optional)",
    type=["csv"],
    help="Must include a Date column, a benchmark column (VNINDEX/VN30), and stock adjusted close columns.",
)

benchmark_options = [assumptions["benchmark_primary"], assumptions["benchmark_secondary"]]
benchmark_col = st.sidebar.selectbox(
    "Market Proxy Benchmark",
    options=benchmark_options,
    index=0,
    help="Use VNINDEX as primary HOSE benchmark and VN30 for large-cap robustness checks.",
)

try:
    prices_df, audit_summary = load_price_data(source=uploaded_file, benchmark_col=benchmark_col)
except FileNotFoundError:
    st.warning(
        "**No baseline dataset found at `data/processed/vn_capm_baseline.csv` yet.** "
        "Either upload an aligned CSV in the left sidebar or save your historical ticker CSVs "
        "(`VNINDEX.csv`, `VN30.csv`, `FPT.csv`, `TCB.csv`, etc.) into `data/raw/` and run "
        "`build_baseline_from_raw_folder()`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Data loading error: {exc}")
    st.stop()

available_tickers = [c for c in prices_df.columns if c not in {"VNINDEX", "VN30"}]
default_selection = [t for t in assumptions["default_tickers"] if t in available_tickers] or available_tickers[:5]

selected_tickers = st.sidebar.multiselect(
    "Select Portfolio Equities (HOSE)",
    options=available_tickers,
    default=default_selection,
)

st.sidebar.header("2. CAPM & Macro Parameters")
rf_pct = st.sidebar.number_input(
    "Risk-Free Rate Rf (% p.a.)",
    min_value=0.0,
    max_value=20.0,
    value=round(assumptions["risk_free_rate"] * 100, 2),
    step=0.05,
    help="Vietnam 10-year government bond yield benchmark.",
)
erp_pct = st.sidebar.number_input(
    "Vietnam Total Equity Risk Premium (% p.a.)",
    min_value=1.0,
    max_value=25.0,
    value=round(assumptions["erp_total"] * 100, 2),
    step=0.10,
    help="Mature market ERP + Vietnam Country Risk Premium (Damodaran implied approach).",
)
rf_annual = rf_pct / 100.0
rm_annual = rf_annual + (erp_pct / 100.0)
st.sidebar.caption(f"Implied Market Expected Return **E(Rm)**: **{rm_annual:.2%}** p.a.")

frequency = st.sidebar.selectbox(
    "Return Frequency",
    options=["weekly", "daily", "monthly"],
    index=["weekly", "daily", "monthly"].index(assumptions["return_frequency"]),
    help="Weekly (Friday close) mitigates non-synchronous trading bias on HOSE.",
)
return_method = st.sidebar.radio(
    "Return Calculation",
    options=["simple", "log"],
    index=0 if assumptions["return_method"] == "simple" else 1,
    horizontal=True,
)
use_blume = st.sidebar.checkbox(
    "Apply Blume (1975) Beta Adjustment",
    value=assumptions["use_blume_adjustment"],
    help="Adjusts historical OLS beta toward 1.0: Beta_Blume = (2/3)*Beta_OLS + (1/3)*1.0.",
)

st.sidebar.header("3. Portfolio Constraints")
max_weight_pct = st.sidebar.slider(
    "Max Single-Asset Weight (%)",
    min_value=10,
    max_value=100,
    value=int(assumptions["max_single_asset_weight"] * 100),
    step=5,
)
allow_short = st.sidebar.checkbox(
    "Allow Short Selling",
    value=assumptions["allow_short_selling"],
    help="Keep unchecked for standard HOSE long-only institutional constraints.",
)

if len(selected_tickers) < 2:
    st.info("Select at least **2 equities** in the sidebar to run CAPM pricing and portfolio optimization.")
    st.stop()

# 3. Run CAPM & Portfolio Optimization
try:
    returns_df, periods_per_year = compute_returns(prices_df, frequency=frequency, method=return_method)
    capm_df = run_capm_analysis(
        returns=returns_df,
        benchmark_col=benchmark_col,
        tickers=selected_tickers,
        rf_annual=rf_annual,
        rm_annual=rm_annual,
        periods_per_year=periods_per_year,
        use_blume=use_blume,
    )
    opt_results = optimize_portfolios(
        asset_returns=returns_df[selected_tickers],
        expected_returns=capm_df["CAPM_Expected_Return"],
        rf_annual=rf_annual,
        periods_per_year=periods_per_year,
        max_weight=max_weight_pct / 100.0,
        allow_short=allow_short,
    )
except Exception as exc:
    st.error(f"Calculation error: {exc}")
    st.stop()

# Top KPI Ribbon
tan_stats = opt_results["summary"]["Max_Sharpe_Tangency"]
mvp_stats = opt_results["summary"]["Min_Variance"]
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Aligned Sample Window", f"{audit_summary['start_date']} → {audit_summary['end_date']}")
kpi2.metric("Return Observations", f"{len(returns_df)} ({frequency})")
kpi3.metric("Tangency Expected Return", f"{tan_stats['return']:.2%}", f"Vol: {tan_stats['volatility']:.2%}")
kpi4.metric("Tangency Sharpe Ratio", f"{tan_stats['sharpe']:.2f}", f"Min-Var Sharpe: {mvp_stats['sharpe']:.2f}")

# 4. Main Analytical Tabs
tab_sml, tab_opt, tab_audit, tab_export = st.tabs(
    [
        "1. CAPM & Security Market Line",
        "2. Efficient Frontier & Weights",
        "3. Data Hygiene & Sources",
        "4. Export Thesis Tables",
    ]
)

with tab_sml:
    st.subheader(f"CAPM Parameter Estimates (Benchmark: {benchmark_col})")
    display_capm = capm_df.copy()
    pct_cols = ["Alpha_Annual", "CAPM_Expected_Return", "Hist_Mean_Return", "Annual_Volatility"]
    for col in pct_cols:
        display_capm[col] = display_capm[col].map(lambda x: f"{x:.2%}")
    st.dataframe(display_capm, use_container_width=True)

    # Security Market Line Chart
    beta_max = max(1.5, float(capm_df["Beta_Used"].max()) * 1.15)
    beta_grid = np.linspace(0.0, beta_max, 50)
    sml_returns = rf_annual + beta_grid * (rm_annual - rf_annual)

    fig_sml = go.Figure()
    fig_sml.add_trace(
        go.Scatter(
            x=beta_grid,
            y=sml_returns,
            mode="lines",
            name="Theoretical SML: E(Ri) = Rf + β·ERP",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig_sml.add_trace(
        go.Scatter(
            x=capm_df["Beta_Used"],
            y=capm_df["CAPM_Expected_Return"],
            mode="markers+text",
            text=capm_df.index,
            textposition="top center",
            name="CAPM Equilibrium E(Ri)",
            marker=dict(size=10, color="#1f77b4"),
        )
    )
    fig_sml.add_trace(
        go.Scatter(
            x=capm_df["Beta_Used"],
            y=capm_df["Hist_Mean_Return"],
            mode="markers+text",
            text=capm_df.index,
            textposition="bottom center",
            name="Realized Historical Mean Return",
            marker=dict(size=10, symbol="diamond", color="#ff7f0e"),
        )
    )
    fig_sml.update_layout(
        title="Security Market Line (SML) vs. Realized Historical Returns",
        xaxis_title=f"Systematic Risk ({'Blume-Adjusted' if use_blume else 'OLS'} Beta vs. {benchmark_col})",
        yaxis_title="Annualized Return",
        yaxis_tickformat=".1%",
        height=480,
    )
    st.plotly_chart(fig_sml, use_container_width=True)

with tab_opt:
    col_ef, col_w = st.columns([1.3, 1.0])

    with col_ef:
        ef_df = opt_results["efficient_frontier"]
        fig_ef = go.Figure()
        if not ef_df.empty:
            fig_ef.add_trace(
                go.Scatter(
                    x=ef_df["Volatility"],
                    y=ef_df["Return"],
                    mode="lines",
                    name="Constrained Efficient Frontier",
                    line=dict(color="#2ca02c", width=3),
                )
            )
        fig_ef.add_trace(
            go.Scatter(
                x=capm_df["Annual_Volatility"],
                y=capm_df["CAPM_Expected_Return"],
                mode="markers+text",
                text=capm_df.index,
                textposition="top right",
                name="Individual Equities",
                marker=dict(size=9, color="#7f7f7f"),
            )
        )
        for label, color, symbol in [
            ("Min_Variance", "#1f77b4", "square"),
            ("Max_Sharpe_Tangency", "#d62728", "star"),
            ("Equal_Weight", "#9467bd", "circle"),
        ]:
            s = opt_results["summary"][label]
            fig_ef.add_trace(
                go.Scatter(
                    x=[s["volatility"]],
                    y=[s["return"]],
                    mode="markers",
                    name=label.replace("_", " "),
                    marker=dict(size=14, color=color, symbol=symbol),
                )
            )
        fig_ef.update_layout(
            title="Efficient Frontier (CAPM Expected Returns)",
            xaxis_title="Annualized Volatility (σ)",
            yaxis_title="Annualized Expected Return E(Rp)",
            xaxis_tickformat=".1%",
            yaxis_tickformat=".1%",
            height=470,
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with col_w:
        st.subheader("Optimal Portfolio Weights")
        weights_df = opt_results["weights"]
        st.dataframe(weights_df.style.format("{:.2%}"), use_container_width=True)

        w_long = weights_df.reset_index().melt(id_vars="index", var_name="Portfolio", value_name="Weight")
        fig_bar = px.bar(
            w_long,
            x="index",
            y="Weight",
            color="Portfolio",
            barmode="group",
            labels={"index": "Ticker", "Weight": "Allocation"},
            title="Weight Allocation Comparison",
        )
        fig_bar.update_layout(yaxis_tickformat=".0%", height=340)
        st.plotly_chart(fig_bar, use_container_width=True)

with tab_audit:
    st.subheader("HOSE Data Hygiene & Corporate Action Audit")
    st.dataframe(audit_summary["ticker_audit"], use_container_width=True, hide_index=True)

    st.subheader("Documented Macro & Benchmark Reference Registry")
    st.dataframe(sources_df, use_container_width=True, hide_index=True)

with tab_export:
    st.subheader("Download Reproducible Results")
    st.download_button(
        label="Download CAPM Regression & Pricing Table (CSV)",
        data=capm_df.to_csv().encode("utf-8"),
        file_name=f"vn_capm_results_{benchmark_col.lower()}_{frequency}.csv",
        mime="text/csv",
    )
    st.download_button(
        label="Download Optimal Portfolio Weights (CSV)",
        data=opt_results["weights"].to_csv().encode("utf-8"),
        file_name=f"vn_optimal_weights_{benchmark_col.lower()}_{frequency}.csv",
        mime="text/csv",
    )
