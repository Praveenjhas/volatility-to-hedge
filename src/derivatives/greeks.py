
import math

from scipy.stats import norm

from src.derivatives.black_scholes import calculate_d1_d2


def black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    option_type: str,
) -> dict:
    """
    Calculate analytical Black-Scholes Greeks for a
    European option with continuous dividend yield.

    Conventions:
        delta: change in option price per one spot point
        gamma: change in delta per one spot point
        vega: change in price per 1.00 volatility change
        vega_per_1pct: change in price per 1 vol percentage point
        theta_annual: change in price per year of calendar time
        theta_daily: change in price per calendar day
        rho: change in price per 1.00 interest-rate change
        rho_per_1pct: change in price per 1 percentage point
    """

    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    inputs = [
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility,
    ]

    if not all(math.isfinite(x) for x in inputs):
        raise ValueError("All inputs must be finite")

    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")

    if time_to_expiry <= 0:
        raise ValueError("Greeks require positive time to expiry")

    if volatility <= 0:
        raise ValueError("Volatility must be positive")

    # -------------------------------------------------
    # 1. Calculate d1 and d2
    # -------------------------------------------------

    d1, d2 = calculate_d1_d2(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
    )

    # -------------------------------------------------
    # 2. Common intermediate values
    # -------------------------------------------------

    sqrt_t = math.sqrt(time_to_expiry)

    discount_spot = math.exp(
        -dividend_yield * time_to_expiry
    )

    discount_strike = math.exp(
        -rate * time_to_expiry
    )

    density_d1 = norm.pdf(d1)

    n_d1 = norm.cdf(d1)
    n_d2 = norm.cdf(d2)

    # -------------------------------------------------
    # 3. Delta
    # -------------------------------------------------

    if option_type == "call":
        delta = discount_spot * n_d1

    else:
        delta = discount_spot * (n_d1 - 1.0)

    # -------------------------------------------------
    # 4. Gamma
    # -------------------------------------------------

    gamma = (
        discount_spot
        * density_d1
        / (spot * volatility * sqrt_t)
    )

    # -------------------------------------------------
    # 5. Vega
    # -------------------------------------------------

    vega = (
        spot
        * discount_spot
        * density_d1
        * sqrt_t
    )

    vega_per_1pct = vega / 100.0

    # -------------------------------------------------
    # 6. Theta
    # -------------------------------------------------

    common_theta = (
        -spot
        * discount_spot
        * density_d1
        * volatility
        / (2.0 * sqrt_t)
    )

    if option_type == "call":

        theta_annual = (
            common_theta
            - rate * strike * discount_strike * n_d2
            + dividend_yield
            * spot
            * discount_spot
            * n_d1
        )

    else:

        theta_annual = (
            common_theta
            + rate
            * strike
            * discount_strike
            * norm.cdf(-d2)
            - dividend_yield
            * spot
            * discount_spot
            * norm.cdf(-d1)
        )

    theta_daily = theta_annual / 365.0


    
    # -----------------------------------------------------
    # Higher-order Greeks
    # -----------------------------------------------------

    # Vanna = d(Delta) / d(Volatility)
    #
    # It measures the interaction between spot and volatility.

    vanna = (
        -discount_spot
        * density_d1
        * d2
        / volatility
    )

    # Volga (also called Vomma) =
    # d(Vega) / d(Volatility)
    #
    # It measures the curvature of option value
    # with respect to implied volatility.

    volga = (
        vega
        * d1
        * d2
        / volatility
    )

    # -------------------------------------------------
    # 7. Rho
    # -------------------------------------------------

    if option_type == "call":

        rho = (
            strike
            * time_to_expiry
            * discount_strike
            * n_d2
        )

    else:

        rho = (
            -strike
            * time_to_expiry
            * discount_strike
            * norm.cdf(-d2)
        )

    rho_per_1pct = rho / 100.0

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vega_per_1pct": vega_per_1pct,
        "theta_annual": theta_annual,
        "theta_daily": theta_daily,
        "vanna": vanna,
        "volga": volga,
        "rho": rho,
        "rho_per_1pct": rho_per_1pct,
        "d1": d1,
        "d2": d2,
    }
