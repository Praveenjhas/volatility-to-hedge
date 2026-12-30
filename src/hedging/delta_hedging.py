
import math
from typing import Sequence

import numpy as np
import pandas as pd

from src.derivatives.black_scholes import black_scholes_price
from src.derivatives.greeks import black_scholes_greeks


def simulate_delta_hedge(
    *,
    spot_path: Sequence[float],
    elapsed_years: Sequence[float],
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    option_type: str,
    option_position_quantity: float = 1.0,
    contract_multiplier: float = 100.0,
    hedge_every_n_steps: int = 1,
    transaction_cost_bps: float = 0.0,
) -> pd.DataFrame:
    """
    Simulate a discretely delta-hedged European option.

    Parameters
    ----------
    spot_path:
        Underlying spot values, including initial spot and
        final spot at option expiry.

    elapsed_years:
        Elapsed time from inception in ACT/365 year fractions.
        Must start at zero and end at time_to_expiry.

    strike:
        Option strike.

    time_to_expiry:
        Initial time to expiry in years.

    rate:
        Continuously compounded risk-free rate.

    dividend_yield:
        Continuous dividend yield.

    volatility:
        Constant decimal implied volatility.

    option_type:
        "call" or "put".

    option_position_quantity:
        Positive means long option.
        Negative means short option.

    contract_multiplier:
        Option contract multiplier. Standard SPX options use 100.

    hedge_every_n_steps:
        Rebalance the hedge every n observations.
        1 means rebalance at every available observation.

    transaction_cost_bps:
        Transaction cost in basis points of hedge notional.
        Example: 1.0 means one basis point.

    Accounting conventions
    ----------------------
    1. Option is marked using Black-Scholes before expiry.
    2. Underlying hedge uses theoretical index units.
    3. Cash earns/pays interest at the risk-free rate.
    4. Underlying holdings receive/pay continuous dividends.
    5. Transaction costs apply to initial, subsequent and
       final hedge trades.
    6. At expiry, the option is settled at intrinsic value.
    7. The remaining underlying hedge is liquidated at expiry.

    The initial portfolio is set up with zero value before
    transaction costs.

    Returns
    -------
    pd.DataFrame
        Pathwise option, hedge, cash-account and P&L details.
    """

    # -----------------------------------------------------
    # 1. Validate scalar inputs
    # -----------------------------------------------------

    scalar_inputs = {
        "strike": strike,
        "time_to_expiry": time_to_expiry,
        "rate": rate,
        "dividend_yield": dividend_yield,
        "volatility": volatility,
        "option_position_quantity": option_position_quantity,
        "contract_multiplier": contract_multiplier,
        "transaction_cost_bps": transaction_cost_bps,
    }

    for name, value in scalar_inputs.items():
        if not math.isfinite(value):
            raise ValueError(
                f"{name} must be finite."
            )

    if strike <= 0:
        raise ValueError("Strike must be positive.")

    if time_to_expiry <= 0:
        raise ValueError(
            "Time to expiry must be positive."
        )

    if volatility <= 0:
        raise ValueError(
            "Volatility must be positive."
        )

    if contract_multiplier <= 0:
        raise ValueError(
            "Contract multiplier must be positive."
        )

    if transaction_cost_bps < 0:
        raise ValueError(
            "Transaction costs cannot be negative."
        )

    if days_elapsed_invalid := False:
        # Placeholder deliberately unused.
        pass

    if (
        not isinstance(hedge_every_n_steps, int)
        or isinstance(hedge_every_n_steps, bool)
        or hedge_every_n_steps < 1
    ):
        raise ValueError(
            "hedge_every_n_steps must be a positive integer."
        )

    if not isinstance(option_type, str):
        raise TypeError(
            "option_type must be a string."
        )

    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError(
            "option_type must be call or put."
        )

    # -----------------------------------------------------
    # 2. Validate the underlying price path and time grid
    # -----------------------------------------------------

    spots = np.asarray(
        spot_path,
        dtype=float,
    )

    elapsed = np.asarray(
        elapsed_years,
        dtype=float,
    )

    if spots.ndim != 1 or elapsed.ndim != 1:
        raise ValueError(
            "Spot path and time grid must be one-dimensional."
        )

    if len(spots) != len(elapsed):
        raise ValueError(
            "Spot path and time grid must have equal lengths."
        )

    if len(spots) < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.all(np.isfinite(spots)):
        raise ValueError(
            "Spot path contains non-finite values."
        )

    if not np.all(np.isfinite(elapsed)):
        raise ValueError(
            "Time grid contains non-finite values."
        )

    if np.any(spots <= 0):
        raise ValueError(
            "All underlying spot values must be positive."
        )

    if not np.isclose(
        elapsed[0],
        0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "The first elapsed time must be zero."
        )

    if np.any(np.diff(elapsed) <= 0):
        raise ValueError(
            "Elapsed time must be strictly increasing."
        )

    if not np.isclose(
        elapsed[-1],
        time_to_expiry,
        atol=1e-10,
        rtol=1e-8,
    ):
        raise ValueError(
            "The last time-grid observation must coincide "
            "with option expiry."
        )

    # -----------------------------------------------------
    # 3. Initialise option and hedge position
    # -----------------------------------------------------

    initial_spot = float(spots[0])

    initial_option_price = black_scholes_price(
        spot=initial_spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        option_type=option_type,
    )

    initial_greeks = black_scholes_greeks(
        spot=initial_spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        option_type=option_type,
    )

    initial_delta = float(
        initial_greeks["delta"]
    )

    # Target hedge:
    # H = - option quantity * multiplier * Delta

    hedge_units = (
        -option_position_quantity
        * contract_multiplier
        * initial_delta )

    # Initial hedge trade, starting with zero units.
    initial_hedge_trade = hedge_units

    initial_trade_notional = abs(
        initial_hedge_trade * initial_spot)

    cost_rate = transaction_cost_bps / 10000.0

    initial_transaction_cost = (
        initial_trade_notional * cost_rate
    )

    initial_option_market_value = (
        option_position_quantity
        * contract_multiplier
        * initial_option_price
    )

    initial_hedge_market_value = (
        hedge_units * initial_spot
    )

    # Cash balances the initial option and hedge values.
    # Thus the initial portfolio value is zero before costs.

    cash_balance = -(
        initial_option_market_value
        + initial_hedge_market_value
    )

    cash_balance -= initial_transaction_cost

    cumulative_transaction_cost = (
        initial_transaction_cost
    )

    initial_portfolio_value = (
        initial_option_market_value
        + initial_hedge_market_value
        + cash_balance
    )

    # -----------------------------------------------------
    # 4. Record initial portfolio state
    # -----------------------------------------------------

    records = [
        {
            "step": 0,
            "elapsed_years": 0.0,
            "time_to_expiry": time_to_expiry,
            "spot": initial_spot,

            "option_price": initial_option_price,
            "option_delta": initial_delta,

            "target_hedge_units": hedge_units,
            "hedge_units": hedge_units,

            "hedge_trade_units": initial_hedge_trade,
            "hedge_trade_notional": initial_trade_notional,

            "dividend_cashflow": 0.0,
            "cash_interest": 0.0,

            "transaction_cost": initial_transaction_cost,
            "cumulative_transaction_cost": (
                cumulative_transaction_cost
            ),

            "option_market_value": initial_option_market_value,
            "hedge_market_value": initial_hedge_market_value,
            "cash_balance": cash_balance,

            "portfolio_value": initial_portfolio_value,
        }
    ]

    # -----------------------------------------------------
    # 5. Simulate each subsequent observation
    # -----------------------------------------------------

    n_steps = len(spots) - 1

    for i in range(1, len(spots)):

        previous_spot = float(
            spots[i - 1]
        )

        current_spot = float(
            spots[i]
        )

        dt = float(
            elapsed[i] - elapsed[i - 1]
        )

        remaining_time = float(
            time_to_expiry - elapsed[i]
        )

        # -------------------------------------------------
        # 5A. Accrue interest on the cash account
        # -------------------------------------------------

        cash_before_interest = cash_balance

        cash_balance *= math.exp(
            rate * dt
        )

        cash_interest = (
            cash_balance - cash_before_interest
        )

        # -------------------------------------------------
        # 5B. Account for dividends on hedge holdings
        # -------------------------------------------------

        # Positive underlying holdings receive dividends.
        # Negative underlying holdings pay dividends.

        dividend_cashflow = (
            hedge_units
            * previous_spot
            * math.expm1(dividend_yield * dt)
        )

        cash_balance += dividend_cashflow

        # -------------------------------------------------
        # 5C. Revalue option and adjust hedge
        # -------------------------------------------------

        if i == n_steps:

            # At expiry, option value equals intrinsic payoff.
            if option_type == "call":
                option_price = max(
                    current_spot - strike,
                    0.0,
                )
            else:
                option_price = max(
                    strike - current_spot,
                    0.0,
                )

            current_delta = math.nan

            # Desired hedge after expiry is zero.
            target_hedge_units = 0.0

            # Close the entire remaining underlying position.
            hedge_trade_units = -hedge_units

            hedge_trade_notional = abs(
                hedge_trade_units * current_spot
            )

            transaction_cost = (
                hedge_trade_notional * cost_rate
            )

            # Execute hedge liquidation.
            cash_balance -= (
                hedge_trade_units * current_spot
            )

            cash_balance -= transaction_cost

            cumulative_transaction_cost += (
                transaction_cost
            )

            # No underlying position remains.
            hedge_units = 0.0

        else:

            option_price = black_scholes_price(
                spot=current_spot,
                strike=strike,
                time_to_expiry=remaining_time,
                rate=rate,
                dividend_yield=dividend_yield,
                volatility=volatility,
                option_type=option_type,
            )

            current_greeks = black_scholes_greeks(
                spot=current_spot,
                strike=strike,
                time_to_expiry=remaining_time,
                rate=rate,
                dividend_yield=dividend_yield,
                volatility=volatility,
                option_type=option_type,
            )

            current_delta = float(
                current_greeks["delta"]
            )

            target_hedge_units = (
                -option_position_quantity
                * contract_multiplier
                * current_delta
            )

            hedge_trade_units = 0.0
            hedge_trade_notional = 0.0
            transaction_cost = 0.0

            # Rebalance at the specified frequency.
            if i % hedge_every_n_steps == 0:

                hedge_trade_units = (
                    target_hedge_units - hedge_units
                )

                hedge_trade_notional = abs(
                    hedge_trade_units * current_spot
                )

                transaction_cost = (
                    hedge_trade_notional * cost_rate
                )

                # Buying underlying consumes cash;
                # selling underlying generates cash.
                cash_balance -= (
                    hedge_trade_units * current_spot
                )

                cash_balance -= transaction_cost

                hedge_units = target_hedge_units

                cumulative_transaction_cost += (
                    transaction_cost
                )

        # -------------------------------------------------
        # 5D. Calculate portfolio market value
        # -------------------------------------------------

        option_market_value = (
            option_position_quantity
            * contract_multiplier
            * option_price
        )

        hedge_market_value = (
            hedge_units * current_spot
        )

        portfolio_value = (
            option_market_value
            + hedge_market_value
            + cash_balance
        )

        # -------------------------------------------------
        # 5E. Save observation
        # -------------------------------------------------

        records.append(
            {
                "step": i,
                "elapsed_years": float(elapsed[i]),
                "time_to_expiry": remaining_time,
                "spot": current_spot,

                "option_price": option_price,
                "option_delta": current_delta,

                "target_hedge_units": target_hedge_units,
                "hedge_units": hedge_units,

                "hedge_trade_units": hedge_trade_units,
                "hedge_trade_notional": hedge_trade_notional,

                "dividend_cashflow": dividend_cashflow,
                "cash_interest": cash_interest,

                "transaction_cost": transaction_cost,
                "cumulative_transaction_cost": (
                    cumulative_transaction_cost
                ),

                "option_market_value": option_market_value,
                "hedge_market_value": hedge_market_value,
                "cash_balance": cash_balance,

                "portfolio_value": portfolio_value,
            }
        )

    # -----------------------------------------------------
    # 6. Return complete hedge simulation
    # -----------------------------------------------------

    results = pd.DataFrame(records)

    results["hedge_every_n_steps"] = (
        hedge_every_n_steps
    )

    results["transaction_cost_bps"] = (
        transaction_cost_bps
    )

    return results
