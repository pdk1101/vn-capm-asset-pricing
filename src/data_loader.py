import json
from pathlib import Path
from typing import Any, Optional, Union
import numpy as np
import pandas as pd

DEFAULT_ASSUMPTIONS_PATH = Path("config/default_assumptions.json")
DEFAULT_SOURCES_PATH = Path("data/reference/reliable_sources.csv")
DEFAULT_BASELINE_PATH = Path("data/processed/vn_capm_baseline.csv")


def load_assumptions(path: Union[str, Path] = DEFAULT_ASSUMPTIONS_PATH) -> dict[str, Any]:
    """Load baseline CAPM parameters from JSON config."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_reliable_sources(path: Union[str, Path] = DEFAULT_SOURCES_PATH) -> pd.DataFrame:
    """Load documented Vietnam Rf, ERP, and benchmark reference table."""
    return pd.read_csv(path)


def _find_date_column(columns: list[str]) -> str:
    candidates = [
        c for c in columns
        if str(c).strip().lower() in {"date", "time", "ngay", "tradingdate", "<dtyyyymmdd>"}
    ]
    if not candidates:
        raise ValueError(f"No date column found in {columns}. Expected 'Date', 'time', or 'Ngay'.")
    return candidates[0]


def _find_price_column(columns: list[str], date_col: str) -> str:
    remaining = [c for c in columns if c != date_col]
    preferred = ["adj_close", "adjusted_close", "giadieuchinh", "close", "<close>", "gia_dong_cua"]
    for target in preferred:
        for col in remaining:
            if str(col).strip().lower() == target:
                return col
    if len(remaining) == 1:
        return remaining[0]
    raise ValueError(f"Could not identify adjusted close column from {remaining}.")


def validate_and_align_prices(
    raw_df: pd.DataFrame,
    benchmark_col: str = "VNINDEX",
    hose_limit_threshold: float = 0.075,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean, calendar-align, and audit historical adjusted prices for Vietnam equities.

    Checks performed:
    1. Standardizes Date index (supports YYYY-MM-DD and DD/MM/YYYY), sorts ascending, drops duplicates.
    2. Coerces price columns to numeric and removes non-positive values.
    3. Aligns all tickers to valid benchmark trading sessions.
    4. Flags single-period moves > +/-7.5% (catches unadjusted stock dividends/bonus shares on HOSE).
    5. Reports missingness and zero-return stale-price streaks per ticker.
    """
    df = raw_df.copy()
    date_col = _find_date_column(list(df.columns))

    df[date_col] = pd.to_datetime(df[date_col], format="mixed", dayfirst=True, errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(subset=[date_col])
    df = df.set_index(date_col)
    df.index.name = "Date"

    df.columns = [str(c).strip().upper() for c in df.columns]
    benchmark_col = benchmark_col.strip().upper()

    if benchmark_col not in df.columns:
        raise ValueError(f"Benchmark '{benchmark_col}' not found. Available columns: {list(df.columns)}")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0, col] = np.nan

    # Align to valid benchmark trading days
    df = df[df[benchmark_col].notna()].copy()

    audit_rows = []
    for col in df.columns:
        series = df[col]
        missing_pct = float(series.isna().mean())
        pct_ret = series.pct_change(fill_method=None).dropna()
        limit_breaches = int((pct_ret.abs() > hose_limit_threshold).sum())
        max_abs_move = float(pct_ret.abs().max()) if not pct_ret.empty else 0.0
        zero_move_days = int((pct_ret == 0).sum())

        flags = []
        if missing_pct > 0.02:
            flags.append(f"High missingness ({missing_pct:.1%})")
        if col != benchmark_col and limit_breaches > 0:
            flags.append(f"{limit_breaches} move(s) > {hose_limit_threshold:.1%} (check split/dividend adjustment)")
        if zero_move_days > len(pct_ret) * 0.15 and len(pct_ret) > 10:
            flags.append("Frequent 0% periods (check suspension/illiquidity)")

        audit_rows.append(
            {
                "Ticker": col,
                "Observations": int(series.notna().sum()),
                "Missing_Pct": round(missing_pct * 100, 2),
                "Max_Period_Move_Pct": round(max_abs_move * 100, 2),
                "Limit_Breach_Count": limit_breaches,
                "Audit_Status": "OK" if not flags else "; ".join(flags),
            }
        )

    clean_df = df.dropna(how="any")
    audit_summary = {
        "start_date": str(clean_df.index.min().date()) if not clean_df.empty else None,
        "end_date": str(clean_df.index.max().date()) if not clean_df.empty else None,
        "aligned_periods": int(len(clean_df)),
        "benchmark": benchmark_col,
        "ticker_audit": pd.DataFrame(audit_rows),
    }
    return clean_df, audit_summary


def build_baseline_from_raw_folder(
    raw_dir: Union[str, Path] = "data/raw",
    output_path: Union[str, Path] = DEFAULT_BASELINE_PATH,
    benchmark_col: str = "VNINDEX",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Merge individual ticker CSVs in data/raw/ (e.g., VNINDEX.csv, VN30.csv, FPT.csv, TCB.csv)
    into one aligned, audited baseline CSV at data/processed/vn_capm_baseline.csv.
    """
    raw_path = Path(raw_dir)
    csv_files = sorted(raw_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{raw_path}'. Download adjusted historical CSVs for VNINDEX, VN30, "
            "FPT, TCB, etc. into data/raw/ first."
        )

    series_list = []
    for file_path in csv_files:
        ticker = file_path.stem.strip().upper()
        temp = pd.read_csv(file_path)
        date_col = _find_date_column(list(temp.columns))
        price_col = _find_price_column(list(temp.columns), date_col)

        temp[date_col] = pd.to_datetime(temp[date_col], format="mixed", dayfirst=True, errors="coerce")
        temp = temp.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(subset=[date_col])
        s = pd.to_numeric(temp.set_index(date_col)[price_col], errors="coerce").rename(ticker)
        series_list.append(s)

    merged = pd.concat(series_list, axis=1).reset_index()
    clean_df, audit = validate_and_align_prices(merged, benchmark_col=benchmark_col)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out)
    return clean_df, audit


def load_price_data(
    source: Optional[Union[str, Path, Any]] = None,
    benchmark_col: str = "VNINDEX",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate adjusted prices from an uploaded file, CSV path, or baseline snapshot."""
    target = source if source is not None else DEFAULT_BASELINE_PATH
    if isinstance(target, (str, Path)) and not Path(target).exists():
        raise FileNotFoundError(
            f"Price dataset not found at '{target}'. Run build_baseline_from_raw_folder() "
            "or upload a CSV file in the app."
        )
    raw_df = pd.read_csv(target)
    return validate_and_align_prices(raw_df, benchmark_col=benchmark_col)