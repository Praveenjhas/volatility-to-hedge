
from pathlib import Path
import pandas as pd
import numpy as np

from src.derivatives.greeks import black_scholes_greeks


# ---------------------------------------------------------
# 1. PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "processed" / "options"
OUTPUT_DIR = INPUT_DIR

files = sorted(
    INPUT_DIR.glob("spx_iv_surface_*.csv")
)

if not files:
    raise FileNotFoundError(
        "SPX IV surface CSV not found. Run the IV pipeline first."
    )

INPUT_FILE = files[-1]

df = pd.read_csv(INPUT_FILE)

print(f"Reading: {INPUT_FILE.name}")


# ---------------------------------------------------------
# 2. VALIDATE INPUTS
# ---------------------------------------------------------

required = [
    "optionSymbol",
    "side",
    "strike",
    "underlyingPrice",
    "time_to_expiry",
    "risk_free_rate",
    "implied_carry_yield",
    "iv_mid",
    "vendor_iv",
    "delta",
    "gamma",
    "theta",
    "vega",
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")


# ---------------------------------------------------------
# 3. GREEKS USING OUR INDEPENDENT IV
# ---------------------------------------------------------

def calculate_row_greeks(row, volatility):

    return black_scholes_greeks(
        spot=float(row["underlyingPrice"]),
        strike=float(row["strike"]),
        time_to_expiry=float(row["time_to_expiry"]),
        rate=float(row["risk_free_rate"]),
        dividend_yield=float(row["implied_carry_yield"]),
        volatility=float(volatility),
        option_type=row["side"],
    )


our_greeks = [
    calculate_row_greeks(row, row["iv_mid"])
    for _, row in df.iterrows()
]

our_greeks_df = pd.DataFrame(our_greeks)

our_greeks_df = our_greeks_df.add_prefix("model_")


# ---------------------------------------------------------
# 4. GREEKS USING VENDOR IV
# ---------------------------------------------------------

vendor_iv_greeks = [
    calculate_row_greeks(row, row["vendor_iv"])
    for _, row in df.iterrows()
]

vendor_iv_greeks_df = pd.DataFrame(
    vendor_iv_greeks
)

vendor_iv_greeks_df = vendor_iv_greeks_df.add_prefix(
    "model_vendor_iv_"
)


# ---------------------------------------------------------
# 5. COMBINE OUTPUTS
# ---------------------------------------------------------

df = pd.concat(
    [
        df.reset_index(drop=True),
        our_greeks_df.reset_index(drop=True),
        vendor_iv_greeks_df.reset_index(drop=True),
    ],
    axis=1,
)


# ---------------------------------------------------------
# 6. COMPARE VENDOR GREEKS WITH MODEL GREEKS
# ---------------------------------------------------------

# Vendor Greeks are compared against model Greeks
# calculated using vendor-provided volatility.

df["delta_difference"] = (
    df["model_vendor_iv_delta"] - df["delta"]
)

df["gamma_difference"] = (
    df["model_vendor_iv_gamma"] - df["gamma"]
)

# Compare daily calendar theta.
df["theta_difference"] = (
    df["model_vendor_iv_theta_daily"] - df["theta"]
)

# Test both possible Vega reporting conventions.
df["vega_difference_per_1vol"] = (
    df["model_vendor_iv_vega"] - df["vega"]
)

df["vega_difference_per_1pct"] = (
    df["model_vendor_iv_vega_per_1pct"] - df["vega"]
)


# ---------------------------------------------------------
# 7. DISPLAY CONVENTION COMPARISON
# ---------------------------------------------------------

comparison_columns = [
    "optionSymbol",
    "side",
    "strike",
    "iv_mid",
    "vendor_iv",
    "model_delta",
    "model_gamma",
    "model_vega",
    "model_vega_per_1pct",
    "model_theta_daily",
    "model_rho",
    "delta",
    "gamma",
    "theta",
    "vega",
    "delta_difference",
    "gamma_difference",
    "theta_difference",
    "vega_difference_per_1vol",
    "vega_difference_per_1pct",
]

print("\n" + "=" * 110)
print("SPX GREEKS CALCULATION AND VENDOR COMPARISON")
print("=" * 110)

print(
    df[comparison_columns]
    .to_string(index=False)
)


# ---------------------------------------------------------
# 8. SUMMARY STATISTICS
# ---------------------------------------------------------

comparison = {
    "Delta": "delta_difference",
    "Gamma": "gamma_difference",
    "Theta daily": "theta_difference",
    "Vega per 1.00": "vega_difference_per_1vol",
    "Vega per 1%": "vega_difference_per_1pct",
}

print("\nVENDOR GREEKS COMPARISON")
print("-" * 75)

for name, column in comparison.items():

    errors = df[column].dropna()

    print(
        f"{name:20s} | "
        f"MAE = {errors.abs().mean():.8f} | "
        f"Max abs error = {errors.abs().max():.8f}"
    )


# ---------------------------------------------------------
# 9. SAVE OUTPUT
# ---------------------------------------------------------

asof_date = (
    pd.to_datetime(
        df["quote_updated_utc"],
        utc=True
    )
    .dt.strftime("%Y%m%d")
    .mode()
    .iloc[0]
)

output_file = (
    OUTPUT_DIR / f"spx_greeks_{asof_date}.csv"
)

df.to_csv(output_file, index=False)

print("\nOutput saved:")
print(output_file)

print("\nSPX Greeks pipeline completed.")
