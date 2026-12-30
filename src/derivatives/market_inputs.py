
import numpy as np


# U.S. Treasury par yield curve nodes for December 10, 2026.
# These are approximate short-tenor rate proxies, not zero rates.
TENOR_DAYS = np.array([30.0, 45.0, 60.0, 90.0])

TREASURY_PAR_YIELDS = np.array([
    4.35,
    4.44,
    4.48,
    4.46,
]) / 100.0


def interpolate_risk_free_rate(days_to_expiry: float) -> float:
    """
    Interpolate the approximate annualized short-term rate.

    Returns a decimal rate suitable for our continuously
    compounded Black-Scholes implementation.
    """

    if days_to_expiry <= 0:
        raise ValueError("Days to expiry must be positive")

    return float(
        np.interp(
            days_to_expiry,
            TENOR_DAYS,
            TREASURY_PAR_YIELDS,
        )
    )


def estimate_implied_carry(
    call_mid: float,
    put_mid: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
) -> float:
    """
    Estimate the continuous implied carry yield using
    European put-call parity.

    C - P = S*exp(-q*T) - K*exp(-r*T)
    """

    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive")

    if call_mid < 0 or put_mid < 0:
        raise ValueError("Option prices cannot be negative")

    discounted_spot = (
        call_mid
        - put_mid
        + strike * np.exp(-risk_free_rate * time_to_expiry)
    )

    carry_factor = discounted_spot / spot

    if not np.isfinite(carry_factor) or carry_factor <= 0:
        raise ValueError("Invalid carry factor from put-call parity")

    return float(-np.log(carry_factor) / time_to_expiry)
