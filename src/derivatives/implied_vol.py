
import math

from scipy.optimize import brentq

from src.derivatives.black_scholes import black_scholes_price


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float,
    option_type: str,
    price_tolerance: float = 1e-8,
) -> float:
    """
    Calculate Black-Scholes implied volatility using Brent's method.

    Returns:
        Annualized implied volatility as a decimal.
        For example, 0.22 means 22%.

    Raises:
        ValueError if the inputs or market price violate
        the conditions required for a finite implied volatility.
    """

    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    inputs = [
        market_price,
        spot,
        strike,
        time_to_expiry,
        rate,
        dividend_yield,
    ]

    if not all(math.isfinite(x) for x in inputs):
        raise ValueError("All inputs must be finite")

    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")

    if market_price < 0:
        raise ValueError("Market option price cannot be negative")

    if time_to_expiry <= 0:
        raise ValueError(
            "Implied volatility is undefined at or after expiry"
        )

    # Calculate theoretical no-arbitrage price bounds.
    discounted_spot = spot * math.exp(-dividend_yield * time_to_expiry)
    discounted_strike = strike * math.exp(-rate * time_to_expiry)

    if option_type == "call":
        lower_bound = max(discounted_spot - discounted_strike, 0.0)
        upper_bound = discounted_spot
    else:
        lower_bound = max(discounted_strike - discounted_spot, 0.0)
        upper_bound = discounted_strike

    # Reject prices outside the theoretical bounds.
    if market_price < lower_bound - price_tolerance:
        raise ValueError("Market price is below the no-arbitrage lower bound")

    if market_price > upper_bound + price_tolerance:
        raise ValueError("Market price exceeds the no-arbitrage upper bound")

    # At the lower bound, the limiting implied volatility is zero.
    if market_price <= lower_bound + price_tolerance:
        return 0.0

    # At the upper bound, no finite volatility generally produces
    # that exact price.
    if market_price >= upper_bound - price_tolerance:
        raise ValueError("No finite implied volatility at the upper bound")

    def objective(volatility: float) -> float:
        theoretical_price = black_scholes_price(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            rate=rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
            option_type=option_type,
        )

        return theoretical_price - market_price

    # Start with a high-volatility bracket and expand if necessary.
    low_vol = 0.0
    high_vol = 0.50

    while objective(high_vol) < 0 and high_vol < 100.0:
        high_vol *= 2.0

    if objective(high_vol) < 0:
        raise ValueError(
            "Could not bracket implied volatility below 10000%"
        )

    return brentq(
        objective,
        low_vol,
        high_vol,
        xtol=1e-12,
        rtol=1e-12,
        maxiter=200,
    )
