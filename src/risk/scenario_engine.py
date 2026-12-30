
import math
from typing import Any

from src.derivatives.black_scholes import black_scholes_price
from src.derivatives.greeks import black_scholes_greeks


def calculate_option_scenario(
    *,
    scenario_name: str,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    option_type: str,
    spot_shock_pct: float = 0.0,
    volatility_shock_pp: float = 0.0,
    days_elapsed: float = 0.0,
    rate_shock_bp: float = 0.0,
    contract_multiplier: float = 100.0,
    position_quantity: float = 1.0,
) -> dict[str, Any]:
    """
    Calculate option P&L under a market scenario.

    Shock conventions
    -----------------
    spot_shock_pct:
        Percentage change in spot.
        Example: -1.0 means spot falls by 1%.

    volatility_shock_pp:
        Change in implied volatility in percentage points.
        Example: +2.0 means volatility rises by 0.02.

    days_elapsed:
        Number of calendar days passing.

    rate_shock_bp:
        Change in continuously compounded interest rate
        in basis points.
        Example: +25 means the rate rises by 0.0025.

    Greek conventions
    -----------------
    Delta:
        Price change per one spot point.

    Gamma:
        Change in delta per one spot point.

    Vega:
        Price change per 1.00 change in decimal volatility.

    Theta:
        Price change per year of calendar time passing.

    Rho:
        Price change per 1.00 change in decimal interest rate.

    Vanna:
        Change in delta per 1.00 change in decimal volatility.

    Volga:
        Change in vega per 1.00 change in decimal volatility.

    Position convention
    -------------------
    Positive quantity = long option.
    Negative quantity = short option.

    All Greek P&L components are initially expressed in
    option-price points for one option.

    Currency P&L is calculated using:
        contract_multiplier * position_quantity
    """

    # -----------------------------------------------------
    # 1. Validate base inputs
    # -----------------------------------------------------

    numeric_inputs = {
        "spot": spot,
        "strike": strike,
        "time_to_expiry": time_to_expiry,
        "rate": rate,
        "dividend_yield": dividend_yield,
        "volatility": volatility,
        "spot_shock_pct": spot_shock_pct,
        "volatility_shock_pp": volatility_shock_pp,
        "days_elapsed": days_elapsed,
        "rate_shock_bp": rate_shock_bp,
        "contract_multiplier": contract_multiplier,
        "position_quantity": position_quantity,
    }

    for name, value in numeric_inputs.items():
        if not math.isfinite(value):
            raise ValueError(
                f"{name} must be a finite number."
            )

    if spot <= 0 or strike <= 0:
        raise ValueError(
            "Spot and strike must be positive."
        )

    if time_to_expiry <= 0:
        raise ValueError(
            "Time to expiry must be positive."
        )

    if volatility <= 0:
        raise ValueError(
            "Volatility must be positive."
        )

    if days_elapsed < 0:
        raise ValueError(
            "Days elapsed cannot be negative."
        )

    if contract_multiplier <= 0:
        raise ValueError(
            "Contract multiplier must be positive."
        )

    if not isinstance(option_type, str):
        raise TypeError(
            "Option type must be a string."
        )

    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError(
            "Option type must be call or put."
        )

    if not isinstance(scenario_name, str) or not scenario_name.strip():
        raise ValueError(
            "Scenario name must be a non-empty string."
        )

    # -----------------------------------------------------
    # 2. Calculate base option price
    # -----------------------------------------------------

    base_price = black_scholes_price(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        option_type=option_type,
    )

    # -----------------------------------------------------
    # 3. Calculate base Greeks
    # -----------------------------------------------------

    greeks = black_scholes_greeks(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        option_type=option_type,
    )

    required_greeks = [
        "delta",
        "gamma",
        "vega",
        "theta_annual",
        "rho",
        "vanna",
        "volga",
    ]

    missing_greeks = [
        greek
        for greek in required_greeks
        if greek not in greeks
    ]

    if missing_greeks:
        raise KeyError(
            f"Greeks function is missing: {missing_greeks}"
        )

    # -----------------------------------------------------
    # 4. Apply market shocks
    # -----------------------------------------------------

    # Example: -1% means multiply spot by 0.99.
    scenario_spot = spot * (
        1.0 + spot_shock_pct / 100.0
    )

    # Example: +2 percentage points means add 0.02.
    scenario_volatility = (
        volatility + volatility_shock_pp / 100.0
    )

    # Convert elapsed calendar days into year fraction.
    elapsed_time = days_elapsed / 365.0

    # Time to expiry decreases as calendar time passes.
    scenario_time = time_to_expiry - elapsed_time

    # Example: +25 basis points means add 0.0025.
    scenario_rate = (
        rate + rate_shock_bp / 10000.0
    )

    if scenario_spot <= 0:
        raise ValueError(
            "Scenario spot must remain positive."
        )

    if scenario_volatility <= 0:
        raise ValueError(
            "Scenario volatility must remain positive."
        )

    if scenario_time <= 0:
        raise ValueError(
            "Scenario crosses expiry. "
            "Expiry and post-expiry pricing require "
            "separate handling."
        )

    # -----------------------------------------------------
    # 5. Full Black-Scholes revaluation
    # -----------------------------------------------------

    scenario_price = black_scholes_price(
        spot=scenario_spot,
        strike=strike,
        time_to_expiry=scenario_time,
        rate=scenario_rate,
        dividend_yield=dividend_yield,
        volatility=scenario_volatility,
        option_type=option_type,
    )

    # -----------------------------------------------------
    # 6. Calculate changes in risk factors
    # -----------------------------------------------------

    spot_change = scenario_spot - spot

    volatility_change = (
        scenario_volatility - volatility
    )

    rate_change = scenario_rate - rate

    # -----------------------------------------------------
    # 7. Basic Greek P&L attribution
    # -----------------------------------------------------

    # First-order spot exposure.
    delta_pnl = (
        greeks["delta"] * spot_change
    )

    # Second-order spot exposure.
    gamma_pnl = (
        0.5
        * greeks["gamma"]
        * spot_change**2
    )

    # First-order volatility exposure.
    # Vega is per 1.00 decimal volatility change.
    vega_pnl = (
        greeks["vega"] * volatility_change
    )

    # Theta is the price change per year of
    # calendar time passing.
    theta_pnl = (
        greeks["theta_annual"] * elapsed_time
    )

    # First-order interest-rate exposure.
    # Rho is per 1.00 decimal rate change.
    rho_pnl = (
        greeks["rho"] * rate_change
    )

    # Basic Taylor approximation.
    basic_greek_approximation = (
        delta_pnl
        + gamma_pnl
        + vega_pnl
        + theta_pnl
        + rho_pnl
    )

    # -----------------------------------------------------
    # 8. Higher-order Greek P&L attribution
    # -----------------------------------------------------

    # Vanna captures the spot-volatility interaction.
    #
    # Vanna P&L = Vanna * dS * dSigma

    vanna_pnl = (
        greeks["vanna"]
        * spot_change
        * volatility_change
    )

    # Volga captures volatility curvature.
    #
    # Volga P&L = 0.5 * Volga * (dSigma)^2

    volga_pnl = (
        0.5
        * greeks["volga"]
        * volatility_change**2
    )

    # Enhanced approximation.
    enhanced_greek_approximation = (
        basic_greek_approximation
        + vanna_pnl
        + volga_pnl
    )

    # -----------------------------------------------------
    # 9. Full-revaluation P&L and residuals
    # -----------------------------------------------------

    full_revaluation_pnl = (
        scenario_price - base_price
    )

    # Residual before Vanna and Volga.
    basic_residual = (
        full_revaluation_pnl
        - basic_greek_approximation
    )

    # Residual after Vanna and Volga.
    enhanced_residual = (
        full_revaluation_pnl
        - enhanced_greek_approximation
    )

    # -----------------------------------------------------
    # 10. Convert option P&L into currency P&L
    # -----------------------------------------------------

    position_multiplier = (
        contract_multiplier * position_quantity
    )

    # -----------------------------------------------------
    # 11. Return scenario results
    # -----------------------------------------------------

    return {
        "scenario": scenario_name,

        # Market shocks.
        "spot_shock_pct": spot_shock_pct,
        "volatility_shock_pp": volatility_shock_pp,
        "days_elapsed": days_elapsed,
        "rate_shock_bp": rate_shock_bp,

        # Shocked market state.
        "scenario_spot": scenario_spot,
        "scenario_volatility": scenario_volatility,
        "scenario_time_to_expiry": scenario_time,
        "scenario_rate": scenario_rate,

        # Base and shocked option prices.
        "base_option_price": base_price,
        "scenario_option_price": scenario_price,

        # Base Greeks.
        "base_delta": greeks["delta"],
        "base_gamma": greeks["gamma"],
        "base_vega": greeks["vega"],
        "base_theta_annual": greeks["theta_annual"],
        "base_rho": greeks["rho"],
        "base_vanna": greeks["vanna"],
        "base_volga": greeks["volga"],

        # Exact full-revaluation P&L.
        "full_revaluation_pnl_points": (
            full_revaluation_pnl
        ),

        # Basic Greek attribution.
        "delta_pnl_points": delta_pnl,
        "gamma_pnl_points": gamma_pnl,
        "vega_pnl_points": vega_pnl,
        "theta_pnl_points": theta_pnl,
        "rho_pnl_points": rho_pnl,

        "greek_approximation_pnl_points": (
            basic_greek_approximation
        ),

        "unexplained_residual_points": (
            basic_residual
        ),

        # Higher-order Greek attribution.
        "vanna_pnl_points": vanna_pnl,
        "volga_pnl_points": volga_pnl,

        "higher_order_greek_approximation_pnl_points": (
            enhanced_greek_approximation
        ),

        "higher_order_residual_points": (
            enhanced_residual
        ),

        # Full revaluation in currency.
        "full_revaluation_pnl_currency": (
            full_revaluation_pnl * position_multiplier
        ),

        # Basic approximation in currency.
        "greek_approximation_pnl_currency": (
            basic_greek_approximation * position_multiplier
        ),

        # Enhanced approximation in currency.
        "higher_order_greek_approximation_pnl_currency": (
            enhanced_greek_approximation * position_multiplier
        ),

        # Residuals in currency.
        "residual_currency": (
            basic_residual * position_multiplier
        ),

        "higher_order_residual_currency": (
            enhanced_residual * position_multiplier
        ),
    }
