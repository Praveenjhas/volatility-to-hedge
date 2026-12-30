
from pathlib import Path
import re

import pandas as pd

from src.risk.scenario_engine import calculate_option_scenario


# ---------------------------------------------------------
# 1. Locate and load the latest SPX IV surface
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OPTIONS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "options"
)

files = sorted(
    OPTIONS_DIR.glob("spx_iv_surface_*.csv")
)

if not files:
    raise FileNotFoundError(
        f"No SPX IV surface CSV found in {OPTIONS_DIR}"
    )

input_file = files[-1]

print(f"Loading: {input_file.name}")

df = pd.read_csv(input_file)


# ---------------------------------------------------------
# 2. Extract the snapshot date from the filename
# ---------------------------------------------------------

date_match = re.search(
    r"(\d{8})$",
    input_file.stem,
)

if date_match:
    snapshot_date = date_match.group(1)
else:
    snapshot_date = "latest"


# ---------------------------------------------------------
# 3. Select one representative option contract
# ---------------------------------------------------------

TARGET_SYMBOL = "SPXW270122C07370000"

if "optionSymbol" not in df.columns:
    raise ValueError(
        "The input CSV does not contain optionSymbol."
    )

contract = df.loc[
    df["optionSymbol"] == TARGET_SYMBOL
]

if len(contract) != 1:
    raise ValueError(
        f"Expected exactly one row for {TARGET_SYMBOL}; "
        f"found {len(contract)}."
    )

contract = contract.iloc[0]


# ---------------------------------------------------------
# 4. Extract base market/model inputs
# ---------------------------------------------------------

spot = float(contract["underlyingPrice"])

strike = float(contract["strike"])

time_to_expiry = float(
    contract["time_to_expiry"]
)

rate = float(
    contract["risk_free_rate"]
)

dividend_yield = float(
    contract["implied_carry_yield"]
)

volatility = float(
    contract["iv_mid"]
)

option_type = str(
    contract["side"]
).lower()

# Standard SPX option contract multiplier.
contract_multiplier = 100.0

# One long option contract.
position_quantity = 1.0


# ---------------------------------------------------------
# 5. Define controlled market scenarios
# ---------------------------------------------------------

scenarios = [
    {
        "scenario_name": "Base market state",
        "spot_shock_pct": 0.0,
        "volatility_shock_pp": 0.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "Spot down 1%",
        "spot_shock_pct": -1.0,
        "volatility_shock_pp": 0.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "Spot up 1%",
        "spot_shock_pct": 1.0,
        "volatility_shock_pp": 0.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "Volatility up 2 points",
        "spot_shock_pct": 0.0,
        "volatility_shock_pp": 2.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "Volatility down 2 points",
        "spot_shock_pct": 0.0,
        "volatility_shock_pp": -2.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "One day theta decay",
        "spot_shock_pct": 0.0,
        "volatility_shock_pp": 0.0,
        "days_elapsed": 1.0,
        "rate_shock_bp": 0.0,
    },

    {
        "scenario_name": "Rates up 25 basis points",
        "spot_shock_pct": 0.0,
        "volatility_shock_pp": 0.0,
        "days_elapsed": 0.0,
        "rate_shock_bp": 25.0,
    },

    {
        "scenario_name": "Combined downside stress",
        "spot_shock_pct": -2.0,
        "volatility_shock_pp": 4.0,
        "days_elapsed": 1.0,
        "rate_shock_bp": 25.0,
    },
]


# ---------------------------------------------------------
# 6. Run the scenario engine
# ---------------------------------------------------------

results = []

for scenario in scenarios:

    result = calculate_option_scenario(
        **scenario,

        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        option_type=option_type,

        contract_multiplier=contract_multiplier,
        position_quantity=position_quantity,
    )

    results.append(result)


results_df = pd.DataFrame(results)


# ---------------------------------------------------------
# 7. Print selected contract information
# ---------------------------------------------------------

print("\nSELECTED OPTION CONTRACT")
print("=" * 75)

print(f"Option symbol       : {TARGET_SYMBOL}")
print(f"Option type         : {option_type.upper()}")
print(f"Snapshot date       : {snapshot_date}")
print(f"Spot                : {spot:.4f}")
print(f"Strike              : {strike:.4f}")
print(f"Time to expiry      : {time_to_expiry:.6f} years")
print(f"Risk-free rate      : {rate:.6%}")
print(f"Carry yield         : {dividend_yield:.6%}")
print(f"Model implied vol   : {volatility:.6%}")
print(f"Contract multiplier : {contract_multiplier:.0f}")
print(f"Position quantity   : {position_quantity:.0f}")


# ---------------------------------------------------------
# 8. Print scenario P&L comparison
# ---------------------------------------------------------

print("\nSCENARIO P&L COMPARISON")
print("=" * 160)

comparison_columns = [
    "scenario",
    "full_revaluation_pnl_points",
    "greek_approximation_pnl_points",
    "higher_order_greek_approximation_pnl_points",
    "unexplained_residual_points",
    "higher_order_residual_points",
    "full_revaluation_pnl_currency",
]

print(
    results_df[comparison_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}",
    )
)


# ---------------------------------------------------------
# 9. Print complete Greek P&L attribution
# ---------------------------------------------------------

print("\nGREEK P&L ATTRIBUTION")
print("=" * 160)

attribution_columns = [
    "scenario",
    "delta_pnl_points",
    "gamma_pnl_points",
    "vega_pnl_points",
    "theta_pnl_points",
    "rho_pnl_points",
    "vanna_pnl_points",
    "volga_pnl_points",
]

print(
    results_df[attribution_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}",
    )
)


# ---------------------------------------------------------
# 10. Print initial Greek values
# ---------------------------------------------------------

print("\nINITIAL OPTION GREEKS")
print("=" * 75)

greek_columns = [
    "base_delta",
    "base_gamma",
    "base_vega",
    "base_theta_annual",
    "base_rho",
    "base_vanna",
    "base_volga",
]

initial_greeks = results_df.iloc[0][greek_columns]

for greek_name, value in initial_greeks.items():
    print(f"{greek_name:25s}: {value:.10f}")


# ---------------------------------------------------------
# 11. Measure residual improvement
# ---------------------------------------------------------

combined = results_df.loc[
    results_df["scenario"] == "Combined downside stress"
]

if not combined.empty:

    combined = combined.iloc[0]

    basic_error = abs(
        combined["unexplained_residual_points"]
    )

    enhanced_error = abs(
        combined["higher_order_residual_points"]
    )

    print("\nCOMBINED STRESS RESIDUAL ANALYSIS")
    print("=" * 75)

    print(f"Basic residual         : {basic_error:.8f} points")
    print(f"Enhanced residual      : {enhanced_error:.8f} points")

    if basic_error > 1e-12:

        residual_reduction_pct = (
            (basic_error - enhanced_error)
            / basic_error
            * 100
        )

        print(
            f"Residual reduction    : "
            f"{residual_reduction_pct:.4f}%"
        )

        if residual_reduction_pct > 0:
            print(
                "Interpretation        : "
                "Vanna and Volga reduce the absolute residual."
            )
        elif residual_reduction_pct < 0:
            print(
                "Interpretation        : "
                "Vanna and Volga increase the absolute residual."
            )
        else:
            print(
                "Interpretation        : "
                "No change in absolute residual."
            )


# ---------------------------------------------------------
# 12. Save scenario output
# ---------------------------------------------------------

output_file = (
    OPTIONS_DIR
    / f"spx_scenario_analysis_{snapshot_date}.csv"
)

results_df.to_csv(
    output_file,
    index=False,
)

print("\nOUTPUT SAVED")
print("=" * 75)
print(output_file)

print("\nSPX SCENARIO ANALYSIS COMPLETED.")
