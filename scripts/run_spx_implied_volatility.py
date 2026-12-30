
from pathlib import Path
import numpy as np
import pandas as pd

from src.derivatives.market_inputs import (
    interpolate_risk_free_rate,
    estimate_implied_carry,
)

from src.derivatives.implied_vol import implied_volatility


# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "options"
OUTPUT_DIR = ROOT / "data" / "processed" / "options"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("marketdata_spx_raw_*.csv"))

if not files:
    raise FileNotFoundError("MarketData SPX CSV not found")

INPUT_FILE = files[-1]

print(f"Reading: {INPUT_FILE.name}")


# ---------------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# ---------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "optionSymbol",
    "expiration",
    "side",
    "strike",
    "bid",
    "ask",
    "underlyingPrice",
    "updated",
    "iv",
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")


numeric_columns = [
    "expiration",
    "strike",
    "bid",
    "ask",
    "underlyingPrice",
    "updated",
    "iv",
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["side"] = df["side"].str.lower()

df = df[
    df["side"].isin(["call", "put"])
    & (df["bid"] > 0)
    & (df["ask"] >= df["bid"])
    & (df["underlyingPrice"] > 0)
].copy()

if df.empty:
    raise ValueError("No valid option quotes found")


# Calculate midpoint independently from bid and ask.
df["market_mid"] = (df["bid"] + df["ask"]) / 2.0


# ---------------------------------------------------------
# 3. CALCULATE TIME TO EXPIRY
# ---------------------------------------------------------

SECONDS_PER_YEAR = 365.0 * 24 * 60 * 60

df["seconds_to_expiry"] = df["expiration"] - df["updated"]

df["days_to_expiry_exact"] = (
    df["seconds_to_expiry"] / (24 * 60 * 60)
)

df["time_to_expiry"] = (
    df["seconds_to_expiry"] / SECONDS_PER_YEAR
)

if (df["time_to_expiry"] <= 0).any():
    raise ValueError("Expired contracts found in the dataset")


df["quote_updated_utc"] = pd.to_datetime(
    df["updated"], unit="s", utc=True
)

df["expiration_utc"] = pd.to_datetime(
    df["expiration"], unit="s", utc=True
)


# ---------------------------------------------------------
# 4. INTERPOLATE RISK-FREE RATE
# ---------------------------------------------------------

df["risk_free_rate"] = df["days_to_expiry_exact"].apply(
    interpolate_risk_free_rate
)


# ---------------------------------------------------------
# 5. MATCH CALLS AND PUTS
# ---------------------------------------------------------

mid_wide = (
    df.pivot_table(
        index=["expiration", "strike"],
        columns="side",
        values="market_mid",
        aggfunc="first",
    )
    .rename_axis(columns=None)
    .reset_index()
)

mid_wide = mid_wide.rename(
    columns={
        "call": "call_mid",
        "put": "put_mid",
    }
)

update_wide = (
    df.pivot_table(
        index=["expiration", "strike"],
        columns="side",
        values="updated",
        aggfunc="first",
    )
    .rename_axis(columns=None)
    .reset_index()
)

update_wide = update_wide.rename(
    columns={
        "call": "call_updated",
        "put": "put_updated",
    }
)

pairs = mid_wide.merge(
    update_wide,
    on=["expiration", "strike"],
)

pairs = pairs.dropna(
    subset=[
        "call_mid",
        "put_mid",
        "call_updated",
        "put_updated",
    ]
).copy()

if pairs.empty:
    raise ValueError("No matched call-put strike pairs found")


# Check quote synchronization.
pairs["quote_gap_seconds"] = (
    pairs["call_updated"] - pairs["put_updated"]
).abs()

pairs = pairs[
    pairs["quote_gap_seconds"] <= 300
].copy()

if pairs.empty:
    raise ValueError("No sufficiently synchronized call-put pairs")


# ---------------------------------------------------------
# 6. ADD MATURITY-SPECIFIC MARKET INPUTS
# ---------------------------------------------------------

expiry_inputs = (
    df.groupby("expiration")
    .agg(
        time_to_expiry=("time_to_expiry", "median"),
        spot=("underlyingPrice", "median"),
        risk_free_rate=("risk_free_rate", "median"),
    )
    .reset_index()
)

pairs = pairs.merge(
    expiry_inputs,
    on="expiration",
    how="left",
)


# ---------------------------------------------------------
# 7. ESTIMATE IMPLIED CARRY FOR EACH STRIKE PAIR
# ---------------------------------------------------------

pairs["implied_carry_yield"] = pairs.apply(
    lambda row: estimate_implied_carry(
        call_mid=row["call_mid"],
        put_mid=row["put_mid"],
        spot=row["spot"],
        strike=row["strike"],
        time_to_expiry=row["time_to_expiry"],
        risk_free_rate=row["risk_free_rate"],
    ),
    axis=1,
)


# Robust median carry estimate for each expiry.
carry_table = (
    pairs.groupby("expiration")
    .agg(
        implied_carry_yield=("implied_carry_yield", "median"),
        carry_min=("implied_carry_yield", "min"),
        carry_max=("implied_carry_yield", "max"),
        matched_pairs=("implied_carry_yield", "count"),
    )
    .reset_index()
)

df = df.merge(
    carry_table[
        ["expiration", "implied_carry_yield"]
    ],
    on="expiration",
    how="left",
)

if df["implied_carry_yield"].isna().any():
    raise ValueError("Could not estimate carry for every expiry")


# ---------------------------------------------------------
# 8. CALCULATE FORWARD PRICE AND MONEYnESS
# ---------------------------------------------------------

df["forward_price"] = (
    df["underlyingPrice"]
    * np.exp(
        (
            df["risk_free_rate"]
            - df["implied_carry_yield"]
        )
        * df["time_to_expiry"]
    )
)

df["log_forward_moneyness"] = np.log(
    df["strike"] / df["forward_price"]
)


# ---------------------------------------------------------
# 9. CALCULATE MARKET IMPLIED VOLATILITY
# ---------------------------------------------------------

def solve_iv(row, price):
    return implied_volatility(
        market_price=float(price),
        spot=float(row["underlyingPrice"]),
        strike=float(row["strike"]),
        time_to_expiry=float(row["time_to_expiry"]),
        rate=float(row["risk_free_rate"]),
        dividend_yield=float(row["implied_carry_yield"]),
        option_type=row["side"],
    )


# Midpoint IV is our primary estimate.
df["iv_mid"] = [
    solve_iv(row, row["market_mid"])
    for _, row in df.iterrows()
]


# Bid and ask IV provide an indication of quote uncertainty.
def optional_iv(row, column):
    try:
        return solve_iv(row, row[column])
    except ValueError:
        return np.nan


df["iv_bid"] = [
    optional_iv(row, "bid")
    for _, row in df.iterrows()
]

df["iv_ask"] = [
    optional_iv(row, "ask")
    for _, row in df.iterrows()
]


# Vendor IV is already supplied as a decimal.
df["vendor_iv"] = df["iv"]

df["iv_difference_bps"] = (
    df["iv_mid"] - df["vendor_iv"]
) * 10000

df["iv_mid_pct"] = df["iv_mid"] * 100
df["iv_bid_pct"] = df["iv_bid"] * 100
df["iv_ask_pct"] = df["iv_ask"] * 100
df["vendor_iv_pct"] = df["vendor_iv"] * 100


# ---------------------------------------------------------
# 10. SAVE OUTPUTS
# ---------------------------------------------------------

asof_date = (
    df["quote_updated_utc"]
    .dt.strftime("%Y%m%d")
    .mode()
    .iloc[0]
)

iv_file = OUTPUT_DIR / f"spx_iv_surface_{asof_date}.csv"
carry_file = OUTPUT_DIR / f"spx_implied_carry_{asof_date}.csv"
pairs_file = OUTPUT_DIR / f"spx_parity_pairs_{asof_date}.csv"

df.to_csv(iv_file, index=False)

carry_table.to_csv(carry_file, index=False)

pairs.to_csv(pairs_file, index=False)


# ---------------------------------------------------------
# 11. DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("SPX MARKET IMPLIED VOLATILITY ANALYSIS")
print("=" * 80)

print(f"Input file: {INPUT_FILE.name}")
print(f"Valid option contracts: {len(df)}")
print(f"Matched call-put pairs: {len(pairs)}")

print("\nIMPLIED CARRY BY EXPIRATION")
print("-" * 80)

carry_display = carry_table.copy()

for col in [
    "implied_carry_yield",
    "carry_min",
    "carry_max",
]:
    carry_display[col] *= 100

print(
    carry_display.to_string(index=False)
)

print("\nCALCULATED OPTION IMPLIED VOLATILITIES")
print("-" * 100)

display_columns = [
    "expiration",
    "optionSymbol",
    "side",
    "strike",
    "days_to_expiry_exact",
    "risk_free_rate",
    "implied_carry_yield",
    "market_mid",
    "iv_mid_pct",
    "vendor_iv_pct",
    "iv_difference_bps",
]

display_df = df.sort_values(
    ["expiration", "strike", "side"]
)

print(
    display_df[display_columns].to_string(index=False)
)

print("\nOUTPUT FILES")
print("-" * 80)

print(iv_file)
print(carry_file)
print(pairs_file)

print("\nPipeline completed successfully.")
