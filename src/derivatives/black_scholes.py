
import numpy as np
from scipy.stats import norm


# ==========================================================
# 1. CALCULATE D1 AND D2
# ==========================================================
#let me just think that how i can actually solve this problem right here because i think that is something which is very very important right here
def calculate_d1_d2(
    spot,
    strike,
    time_to_expiry,
    rate,
    dividend_yield,
    volatility
):
    """
    Calculate d1 and d2 for dividend-adjusted
    Black-Scholes-Merton.

    All rates and volatility are annualized decimals.

    Example:
        rate = 0.04 means 4%.
        volatility = 0.20 means 20%.
        T = 30/365 means 30 calendar days.
    """

    inputs = [
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility
    ]

    if not np.isfinite(inputs).all():
        raise ValueError("All inputs must be finite.")

    if spot <= 0:
        raise ValueError("Spot must be positive.")

    if strike <= 0:
        raise ValueError("Strike must be positive.")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    numerator = (
        np.log(spot / strike)
        +
        (
            rate
            - dividend_yield
            + 0.5 * volatility**2
        ) * time_to_expiry
    )

    denominator = (
        volatility
        * np.sqrt(time_to_expiry)
    )

    d1 = numerator / denominator

    d2 = (
        d1
        - denominator
    )

    return d1, d2


# ==========================================================
# 2. BLACK-SCHOLES CALL AND PUT PRICING
# ==========================================================

def black_scholes_price(
    spot,
    strike,
    time_to_expiry,
    rate,
    dividend_yield,
    volatility,
    option_type
):
    """
    Calculate European call or put price using
    dividend-adjusted Black-Scholes-Merton.

    Output is expressed in underlying index points,
    not contract dollar value.
    """

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError(
            "Option type must be 'call' or 'put'."
        )

    inputs = [
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility
    ]

    if not np.isfinite(inputs).all():
        raise ValueError("All inputs must be finite.")

    if spot <= 0 or strike <= 0:
        raise ValueError(
            "Spot and strike must be positive."
        )

    if time_to_expiry < 0:
        raise ValueError(
            "Time to expiry cannot be negative."
        )

    if volatility < 0:
        raise ValueError(
            "Volatility cannot be negative."
        )

    # ------------------------------------------------------
    # Expiration boundary
    # ------------------------------------------------------

    if time_to_expiry == 0:

        if option_type == "call":
            return max(spot - strike, 0.0)

        return max(strike - spot, 0.0)

    # ------------------------------------------------------
    # Zero-volatility boundary
    # ------------------------------------------------------

    if volatility == 0:

        discounted_spot = (
            spot * np.exp(
                -dividend_yield * time_to_expiry
            )
        )

        discounted_strike = (
            strike * np.exp(
                -rate * time_to_expiry
            )
        )

        if option_type == "call":

            return max(
                discounted_spot
                - discounted_strike,
                0.0
            )

        return max(
            discounted_strike
            - discounted_spot,
            0.0
        )

    # ------------------------------------------------------
    # Standard Black-Scholes calculation
    # ------------------------------------------------------

    d1, d2 = calculate_d1_d2(
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility
    )

    discounted_spot = (
        spot
        * np.exp(-dividend_yield * time_to_expiry)
    )

    discounted_strike = (
        strike
        * np.exp(-rate * time_to_expiry)
    )

    if option_type == "call":

        price = (
            discounted_spot * norm.cdf(d1)
            -
            discounted_strike * norm.cdf(d2)
        )

    else:

        price = (
            discounted_strike * norm.cdf(-d2)
            -
            discounted_spot * norm.cdf(-d1)
        )

    return float(price)


# ==========================================================
# 3. CALL-AND-PUT CONVENIENCE FUNCTIONS
# ==========================================================

def call_price(
    spot,
    strike,
    time_to_expiry,
    rate,
    dividend_yield,
    volatility
):
    return black_scholes_price(
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility,
        "call"
    )


def put_price(
    spot,
    strike,
    time_to_expiry,
    rate,
    dividend_yield,
    volatility
):
    return black_scholes_price(
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
        volatility,
        "put"
    )


# ==========================================================
# 4. PUT-CALL PARITY
# ==========================================================

def put_call_parity_residual(
    call,
    put,
    spot,
    strike,
    time_to_expiry,
    rate,
    dividend_yield
):
    """
    Calculate the residual in European put-call parity.

    C - P = S*exp(-qT) - K*exp(-rT)
    """

    theoretical_difference = (

        spot * np.exp(
            -dividend_yield * time_to_expiry
        )

        -

        strike * np.exp(
            -rate * time_to_expiry
        )

    )

    actual_difference = call - put

    return (
        actual_difference
        - theoretical_difference
    )
