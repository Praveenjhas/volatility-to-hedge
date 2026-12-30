
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.hedging.delta_hedging import simulate_delta_hedge


# ---------------------------------------------------------
# 1. Locate and load the SPX implied-volatility snapshot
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
# 2. Identify the snapshot date and selected contract
# ---------------------------------------------------------

date_match = re.search(
    r"(\d{8})$",
    input_file.stem,
)

if not date_match:
    raise ValueError(
        "Could not extract snapshot date from input filename."
    )

snapshot_date = date_match.group(1)

start_date = pd.to_datetime(
    snapshot_date,
    format="%Y%m%d",
)

TARGET_SYMBOL = "SPXW270122C07370000"

contract = df.loc[
    df["optionSymbol"] == TARGET_SYMBOL
]

if len(contract) != 1:
    raise ValueError(
        f"Expected one row for {TARGET_SYMBOL}; "
        f"found {len(contract)}."
    )

contract = contract.iloc[0]


# ---------------------------------------------------------
# 3. Extract option market/model inputs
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

implied_volatility = float(
    contract["iv_mid"]
)

option_type = str(
    contract["side"]
).lower()

contract_multiplier = 100.0
option_position_quantity = 1.0

# Baseline experiment:
# Keep realized volatility equal to initial implied volatility.
#
# Later, we will test realized volatility above and below IV.

realized_volatility = implied_volatility


# ---------------------------------------------------------
# 4. Determine expiry and construct trading calendar
# ---------------------------------------------------------

expiry_timestamp = int(
    round(float(contract["expiration"]))
)

expiry_date = pd.Timestamp(
    expiry_timestamp,
    unit="s",
    tz="UTC",
).tz_localize(None).normalize()

# Business days between snapshot and expiry.
trading_dates = pd.bdate_range(
    start=start_date,
    end=expiry_date,
)

# Exchange holidays falling in this particular simulation window.
# These dates are excluded from the synthetic trading calendar.
market_holidays = pd.to_datetime(
    [
        "2026-12-25",
        "2027-01-01",
    ]
)

trading_dates = trading_dates[
    ~trading_dates.normalize().isin(market_holidays)
]

if len(trading_dates) < 2:
    raise ValueError(
        "Not enough trading observations to simulate."
    )

if trading_dates[0] != start_date:
    raise ValueError(
        "Trading calendar does not start at snapshot date."
    )

if trading_dates[-1] != expiry_date:
    raise ValueError(
        "Trading calendar does not end at expiry."
    )

# ACT/365 elapsed calendar time.
elapsed_days = (
    trading_dates - trading_dates[0]
).days.to_numpy(dtype=float)

elapsed_years = elapsed_days / 365.0

if not np.isclose(
    elapsed_years[-1],
    time_to_expiry,
    atol=1e-9,
):
    raise ValueError(
        "Snapshot-to-expiry calendar does not match "
        "the option's time_to_expiry."
    )

dt = np.diff(elapsed_years)


# ---------------------------------------------------------
# 5. Generate one reproducible GBM price path
# ---------------------------------------------------------

RANDOM_SEED = 42

rng = np.random.default_rng(
    RANDOM_SEED
)

# Risk-neutral drift under continuous dividend yield.
mu = rate - dividend_yield

# Independent standard normal innovations.
z = rng.standard_normal(
    len(trading_dates) - 1
)

# GBM:
#
# S(t+dt) = S(t) *
# exp[(mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z]

log_returns = (
    (mu - 0.5 * realized_volatility**2) * dt
    + realized_volatility * np.sqrt(dt) * z
)

spot_path = np.empty(
    len(trading_dates),
    dtype=float,
)

spot_path[0] = spot

spot_path[1:] = (
    spot
    * np.exp(np.cumsum(log_returns))
)


# ---------------------------------------------------------
# 6. Save the generated underlying price path
# ---------------------------------------------------------

path_df = pd.DataFrame(
    {
        "date": trading_dates.strftime("%Y-%m-%d"),
        "elapsed_days": elapsed_days,
        "elapsed_years": elapsed_years,
        "spot": spot_path,
    }
)

path_df["log_return"] = np.log(
    path_df["spot"] / path_df["spot"].shift(1)
)

path_output_file = (
    OPTIONS_DIR
    / f"spx_synthetic_path_{snapshot_date}.csv"
)

path_df.to_csv(
    path_output_file,
    index=False,
)


# ---------------------------------------------------------
# 7. Define hedge-frequency configurations
# ---------------------------------------------------------

hedge_frequencies = [
    {
        "strategy": "Daily",
        "steps": 1,
    },
    {
        "strategy": "Weekly",
        "steps": 5,
    },
    {
        "strategy": "Fortnightly",
        "steps": 10,
    },
]

# Same transaction cost for all strategies.
transaction_cost_bps = 1.0


# ---------------------------------------------------------
# 8. Run each strategy on exactly the same path
# ---------------------------------------------------------

summary_rows = []

for config in hedge_frequencies:

    strategy = config["strategy"]
    frequency = config["steps"]

    print(
        f"\nRunning {strategy} hedging "
        f"(every {frequency} trading observations)..."
    )

    common_inputs = {
        "spot_path": spot_path,
        "elapsed_years": elapsed_years,
        "strike": strike,
        "time_to_expiry": time_to_expiry,
        "rate": rate,
        "dividend_yield": dividend_yield,
        "volatility": implied_volatility,
        "option_type": option_type,
        "option_position_quantity": option_position_quantity,
        "contract_multiplier": contract_multiplier,
        "hedge_every_n_steps": frequency,
    }

    # -----------------------------------------------------
    # Run without transaction costs.
    # This isolates the discrete hedging result.
    # -----------------------------------------------------

    gross_result = simulate_delta_hedge(
        **common_inputs,
        transaction_cost_bps=0.0,
    )

    # -----------------------------------------------------
    # Run with transaction costs.
    # This measures net hedging P&L.
    # -----------------------------------------------------

    net_result = simulate_delta_hedge(
        **common_inputs,
        transaction_cost_bps=transaction_cost_bps,
    )

    # -----------------------------------------------------
    # Calculate net Delta exposure at each observation.
    # -----------------------------------------------------

    option_delta_exposure = (
        option_position_quantity
        * contract_multiplier
        * net_result["option_delta"].fillna(0.0)
    )

    net_delta_exposure = (
        option_delta_exposure
        + net_result["hedge_units"]
    )

    net_result["option_delta_exposure"] = (
        option_delta_exposure
    )

    net_result["net_delta_units"] = (
        net_delta_exposure
    )

    net_result["date"] = (
        trading_dates.strftime("%Y-%m-%d")
    )

    # -----------------------------------------------------
    # Hedging and transaction-cost statistics.
    # -----------------------------------------------------

    final_gross_pnl = float(
        gross_result.iloc[-1]["portfolio_value"]
    )

    final_net_pnl = float(
        net_result.iloc[-1]["portfolio_value"]
    )

    total_transaction_costs = float(
        net_result.iloc[-1]["cumulative_transaction_cost"]
    )

    # Exclude the initial hedge opening and expiry liquidation
    # when counting intermediate hedge rebalances.
    intermediate = net_result.iloc[1:-1]

    rebalance_count = int(
        (
            intermediate["hedge_trade_units"].abs()
            > 1e-12
        ).sum()
    )

    # Include opening, intermediate trades and expiry closure.
    total_hedge_turnover = float(
        net_result["hedge_trade_notional"].sum()
    )

    # Measure residual delta exposure between rebalancing dates.
    exposure_values = net_result[
        "net_delta_units"
    ].iloc[:-1].abs()

    mean_absolute_net_delta = float(
        exposure_values.mean()
    )

    max_absolute_net_delta = float(
        exposure_values.max()
    )

    # Difference between gross and net P&L includes the
    # transaction costs and their cash-financing effect.
    transaction_cost_and_financing_impact = (
        final_gross_pnl - final_net_pnl
    )

    summary_rows.append(
        {
            "strategy": strategy,

            "hedge_every_n_steps": frequency,

            "number_of_intermediate_rebalances": (
                rebalance_count
            ),

            "gross_hedging_pnl": final_gross_pnl,

            "net_hedging_pnl": final_net_pnl,

            "total_transaction_costs": (
                total_transaction_costs
            ),

            "transaction_cost_and_financing_impact": (
                transaction_cost_and_financing_impact
            ),

            "total_hedge_turnover": (
                total_hedge_turnover
            ),

            "mean_absolute_net_delta": (
                mean_absolute_net_delta
            ),

            "max_absolute_net_delta": (
                max_absolute_net_delta
            ),
        }
    )

    # Save full pathwise results for each strategy.
    strategy_file = (
        OPTIONS_DIR
        / f"spx_delta_hedging_{strategy.lower()}_{snapshot_date}.csv"
    )

    net_result.to_csv(
        strategy_file,
        index=False,
    )

    print(f"Saved: {strategy_file.name}")


# ---------------------------------------------------------
# 9. Build frequency comparison table
# ---------------------------------------------------------

summary_df = pd.DataFrame(
    summary_rows
)

summary_output_file = (
    OPTIONS_DIR
    / f"spx_delta_hedging_comparison_{snapshot_date}.csv"
)

summary_df.to_csv(
    summary_output_file,
    index=False,
)


# ---------------------------------------------------------
# 10. Print experiment configuration
# ---------------------------------------------------------

print("\nDELTA HEDGING EXPERIMENT")
print("=" * 85)

print(f"Option symbol             : {TARGET_SYMBOL}")
print(f"Snapshot date             : {snapshot_date}")
print(f"Expiry date               : {expiry_date.date()}")
print(f"Initial spot              : {spot:.4f}")
print(f"Strike                    : {strike:.4f}")
print(f"Implied volatility        : {implied_volatility:.6%}")
print(f"Realized volatility       : {realized_volatility:.6%}")
print(f"Risk-neutral drift        : {mu:.6%}")
print(f"Number of observations    : {len(trading_dates)}")
print(f"Calendar days             : {elapsed_days[-1]:.0f}")
print(f"Random seed               : {RANDOM_SEED}")
print(f"Transaction costs         : {transaction_cost_bps:.2f} bps")


# ---------------------------------------------------------
# 11. Print synthetic price-path summary
# ---------------------------------------------------------

print("\nSYNTHETIC SPX PRICE PATH")
print("=" * 85)

print(
    path_df[
        ["date", "spot", "log_return"]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}",
    )
)


# ---------------------------------------------------------
# 12. Print hedging-frequency comparison
# ---------------------------------------------------------

print("\nHEDGING FREQUENCY COMPARISON")
print("=" * 145)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.6f}",
    )
)


# ---------------------------------------------------------
# 13. Print output locations
# ---------------------------------------------------------

print("\nOUTPUT FILES")
print("=" * 85)

print(path_output_file)
print(summary_output_file)

for config in hedge_frequencies:
    strategy_file = (
        OPTIONS_DIR
        / f"spx_delta_hedging_{config['strategy'].lower()}_{snapshot_date}.csv"
    )

    print(strategy_file)

print("\nDELTA HEDGING FREQUENCY EXPERIMENT COMPLETED.")
