
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Locate project and input data
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OPTIONS_DIR = PROJECT_ROOT / "data" / "processed" / "options"

files = sorted(OPTIONS_DIR.glob("spx_iv_surface_*.csv"))

if not files:
    raise FileNotFoundError(
        f"No SPX IV surface CSV found in {OPTIONS_DIR}"
    )

input_file = files[-1]

print(f"Input file: {input_file.name}")

# Extract snapshot date from the filename:
# spx_iv_surface_20261210.csv -> 2026-12-10

date_match = re.search(r"(\d{8})$", input_file.stem)

if date_match:
    snapshot_date = pd.to_datetime(
        date_match.group(1),
        format="%Y%m%d",
    ).strftime("%Y-%m-%d")
else:
    snapshot_date = "unknown"


# ---------------------------------------------------------
# 2. Load and validate data
# ---------------------------------------------------------

df = pd.read_csv(input_file)

required_columns = [
    "expiration",
    "strike",
    "side",
    "iv_mid",
    "time_to_expiry",
    "underlyingPrice",
    "risk_free_rate",
    "implied_carry_yield",
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

numeric_columns = [
    "expiration",
    "strike",
    "iv_mid",
    "time_to_expiry",
    "underlyingPrice",
    "risk_free_rate",
    "implied_carry_yield",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

df["side"] = df["side"].astype(str).str.lower()

df = df.dropna(
    subset=required_columns
).copy()

df = df[
    df["side"].isin(["call", "put"])
    & (df["strike"] > 0)
    & (df["underlyingPrice"] > 0)
    & (df["iv_mid"] > 0)
    & (df["time_to_expiry"] > 0)
].copy()

if df.empty:
    raise ValueError("No valid option observations remain.")

print(f"Valid contracts: {len(df)}")


# ---------------------------------------------------------
# 3. Calculate forward price and log-forward moneyness
# ---------------------------------------------------------

# Forward price:
# F = S * exp((r - q) * T)

df["forward_price"] = (
    df["underlyingPrice"]
    * np.exp(
        (df["risk_free_rate"] - df["implied_carry_yield"])
        * df["time_to_expiry"]
    )
)

# Log-forward moneyness:
# k = ln(K / F)

df["log_forward_moneyness"] = np.log(
    df["strike"] / df["forward_price"]
)

df["iv_pct"] = df["iv_mid"] * 100

df["expiry_date"] = pd.to_datetime(
    df["expiration"],
    unit="s",
    utc=True,
).dt.strftime("%Y-%m-%d")


# ---------------------------------------------------------
# 4. Combine call and put IVs at matching strikes
# ---------------------------------------------------------

# Each row of this table represents one expiry and strike.
# Calls and puts are averaged when both are available.

group_columns = [
    "expiry_date",
    "strike",
]

iv_wide = df.pivot_table(
    index=group_columns,
    columns="side",
    values="iv_pct",
    aggfunc="mean",
)

# Ensure both columns exist, even if one side is absent.

for side in ["call", "put"]:
    if side not in iv_wide.columns:
        iv_wide[side] = np.nan

iv_wide = iv_wide[
    ["call", "put"]
].reset_index()

# Metadata shared by call and put at each strike.

metadata = (
    df.groupby(group_columns, as_index=False)
    .agg(
        time_to_expiry_days=(
            "time_to_expiry",
            lambda x: x.mean() * 365,
        ),
        forward_price=("forward_price", "mean"),
        log_forward_moneyness=(
            "log_forward_moneyness",
            "mean",
        ),
        n_contracts=("iv_mid", "size"),
    )
)

points = iv_wide.merge(
    metadata,
    on=group_columns,
    how="inner",
)

# Average the available call and put IVs.
# For skew regression, we will use matched call-put strikes.

points["paired_iv_pct"] = points[
    ["call", "put"]
].mean(axis=1)

points["is_matched_pair"] = (
    points["call"].notna()
    & points["put"].notna()
)

points["call_put_iv_gap_pp"] = (
    points["call"] - points["put"]
).abs()


# ---------------------------------------------------------
# 5. Calculate skew statistics for each expiry
# ---------------------------------------------------------

summary_rows = []

for expiry in sorted(points["expiry_date"].unique()):

    expiry_data = points[
        points["expiry_date"] == expiry
    ].copy()

    paired = expiry_data[
        expiry_data["is_matched_pair"]
    ].copy()

    if len(paired) < 2:
        raise ValueError(
            f"Not enough matched call-put strikes for {expiry}"
        )

    x = paired["log_forward_moneyness"].to_numpy()
    y = paired["paired_iv_pct"].to_numpy()

    if np.unique(x).size < 2:
        raise ValueError(
            f"Not enough distinct moneyness values for {expiry}"
        )

    # Fit:
    # IV percentage = intercept + slope * log-forward moneyness

    slope, intercept = np.polyfit(
        x,
        y,
        deg=1,
    )

    fitted = intercept + slope * x

    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot > 0:
        r_squared = 1 - ss_res / ss_tot
    else:
        r_squared = np.nan

    # A one-percentage-point change in log moneyness
    # corresponds to a change of 0.01 in k.

    slope_per_1pct_moneyness = slope * 0.01

    # Find the observed strike closest to the forward.
    # This is an ATM proxy, not necessarily exact ATM.

    nearest_index = (
        paired["log_forward_moneyness"]
        .abs()
        .idxmin()
    )

    nearest = paired.loc[nearest_index]

    nearest_k = float(
        nearest["log_forward_moneyness"]
    )

    if nearest_k < -1e-6:
        nearest_location = "below_forward"
    elif nearest_k > 1e-6:
        nearest_location = "above_forward"
    else:
        nearest_location = "at_forward"

    summary_rows.append(
        {
            "expiry_date": expiry,

            "time_to_expiry_days": float(
                paired["time_to_expiry_days"].mean()
            ),

            "n_contracts": int(
                expiry_data["n_contracts"].sum()
            ),

            "n_unique_strikes": int(
                len(expiry_data)
            ),

            "n_matched_call_put_strikes": int(
                len(paired)
            ),

            "min_strike": float(
                expiry_data["strike"].min()
            ),

            "max_strike": float(
                expiry_data["strike"].max()
            ),

            "min_iv_pct": float(
                paired["paired_iv_pct"].min()
            ),

            "max_iv_pct": float(
                paired["paired_iv_pct"].max()
            ),

            "skew_slope_pp_per_unit_k": float(slope),

            "skew_slope_pp_per_1pct_moneyness": float(
                slope_per_1pct_moneyness
            ),

            "skew_regression_r_squared": (
                float(r_squared)
                if np.isfinite(r_squared)
                else None
            ),

            "sampled_min_log_moneyness_pct": float(
                x.min() * 100
            ),

            "sampled_max_log_moneyness_pct": float(
                x.max() * 100
            ),

            "nearest_forward_strike": float(
                nearest["strike"]
            ),

            "forward_price": float(
                nearest["forward_price"]
            ),

            "nearest_forward_iv_pct": float(
                nearest["paired_iv_pct"]
            ),

            "nearest_forward_abs_moneyness_pct": float(
                abs(nearest_k) * 100
            ),

            "nearest_forward_location": nearest_location,

            "mean_call_put_iv_gap_pp": float(
                paired["call_put_iv_gap_pp"].mean()
            ),

            "max_call_put_iv_gap_pp": float(
                paired["call_put_iv_gap_pp"].max()
            ),
        }
    )


# ---------------------------------------------------------
# 6. Build per-expiry metrics DataFrame
# ---------------------------------------------------------

metrics = pd.DataFrame(summary_rows)

metrics = metrics.sort_values(
    "time_to_expiry_days"
).reset_index(drop=True)


# ---------------------------------------------------------
# 7. Calculate term-structure statistics
# ---------------------------------------------------------

if len(metrics) < 2:
    raise ValueError(
        "At least two expiries are required for term analysis."
    )

days = metrics[
    "time_to_expiry_days"
].to_numpy()

atm_proxy_iv = metrics[
    "nearest_forward_iv_pct"
].to_numpy()

# Linear slope of nearest-to-forward IV against maturity.

term_slope_per_day, term_intercept = np.polyfit(
    days,
    atm_proxy_iv,
    deg=1,
)

term_slope_per_30_days = (
    term_slope_per_day * 30
)

first_iv = float(atm_proxy_iv[0])
last_iv = float(atm_proxy_iv[-1])

total_iv_change = last_iv - first_iv

if total_iv_change < 0:
    term_direction = "downward_sloping"
elif total_iv_change > 0:
    term_direction = "upward_sloping"
else:
    term_direction = "flat"


term_structure = {
    "number_of_expiries": int(len(metrics)),

    "first_expiry": str(metrics.iloc[0]["expiry_date"]),

    "last_expiry": str(metrics.iloc[-1]["expiry_date"]),

    "first_maturity_days": float(days[0]),

    "last_maturity_days": float(days[-1]),

    "first_nearest_forward_iv_pct": first_iv,

    "last_nearest_forward_iv_pct": last_iv,

    "iv_change_first_to_last_pp": float(
        total_iv_change
    ),

    "term_structure_slope_pp_per_30_days": float(
        term_slope_per_30_days
    ),

    "term_structure_direction": term_direction,

    "method": (
        "Linear regression of nearest-to-forward "
        "paired call-put average IV against maturity."
    ),
}


# ---------------------------------------------------------
# 8. Save structured outputs
# ---------------------------------------------------------

metrics_file = (
    OPTIONS_DIR
    / f"spx_surface_metrics_{date_match.group(1) if date_match else 'latest'}.csv"
)

summary_file = (
    OPTIONS_DIR
    / f"spx_surface_summary_{date_match.group(1) if date_match else 'latest'}.json"
)

metrics.to_csv(
    metrics_file,
    index=False,
)

# Convert NumPy/Pandas values into JSON-compatible values.

expiry_records = metrics.astype(object).where(
    pd.notna(metrics),
    None,
).to_dict(orient="records")

report = {
    "project": "Volatility-to-Hedge",

    "source_file": input_file.name,

    "snapshot_date_from_filename": snapshot_date,

    "methodology": {
        "forward_price": "F = S * exp((r-q)*T)",

        "log_forward_moneyness": "k = ln(K/F)",

        "skew": (
            "OLS regression of average call-put IV "
            "at matched strikes against log-forward moneyness."
        ),

        "skew_unit": (
            "Implied-volatility percentage points "
            "per 1 percentage-point change in log-forward moneyness."
        ),

        "atm_proxy": (
            "Observed matched strike closest to the forward price; "
            "not necessarily exact ATM."
        ),

        "term_structure": (
            "OLS regression of nearest-to-forward IV "
            "against time to expiry."
        ),
    },

    "term_structure": term_structure,

    "expiry_metrics": expiry_records,

    "data_limitations": [
        "Only three expirations are included.",
        "Only a narrow set of strikes around the forward region is sampled.",
        "The sampled strikes may all lie below the forward price.",
        "The nearest-to-forward IV is an ATM proxy, not necessarily exact ATM.",
        "The analysis uses one historical market-data snapshot.",
        "Linear skew regression is a local descriptive approximation, not a full volatility-surface model.",
    ],
}

with open(
    summary_file,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False,
    )


# ---------------------------------------------------------
# 9. Print results
# ---------------------------------------------------------

print("\nPER-EXPIRY VOLATILITY METRICS")
print("=" * 90)

display_columns = [
    "expiry_date",
    "time_to_expiry_days",
    "n_unique_strikes",
    "n_matched_call_put_strikes",
    "skew_slope_pp_per_1pct_moneyness",
    "skew_regression_r_squared",
    "nearest_forward_strike",
    "nearest_forward_iv_pct",
    "nearest_forward_location",
]

print(
    metrics[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nTERM STRUCTURE SUMMARY")
print("=" * 90)

for key, value in term_structure.items():
    print(f"{key}: {value}")

print("\nOUTPUT FILES")
print("=" * 90)
print(metrics_file)
print(summary_file)

print("\nSPX VOLATILITY SURFACE ANALYSIS COMPLETED.")
