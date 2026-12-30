
import pytest

from src.derivatives.black_scholes import black_scholes_price
from src.derivatives.greeks import black_scholes_greeks


# ---------------------------------------------------------
# Market inputs: January SPX 7050 call snapshot
# ---------------------------------------------------------

S = 7046.27
K = 7050.0
T = 29 / 365
R = 0.0429
Q = 0.012463112
SIGMA = 0.21952229


def price(spot, volatility, option_type):
    """Return Black-Scholes option price."""

    return black_scholes_price(
        spot=spot,
        strike=K,
        time_to_expiry=T,
        rate=R,
        dividend_yield=Q,
        volatility=volatility,
        option_type=option_type,
    )


# ---------------------------------------------------------
# Vanna: mixed finite-difference validation
# ---------------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
def test_vanna_finite_difference(option_type):

    h_s = 1.0
    h_sigma = 0.001

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["vanna"]

    numerical = (
        price(S + h_s, SIGMA + h_sigma, option_type)
        - price(S + h_s, SIGMA - h_sigma, option_type)
        - price(S - h_s, SIGMA + h_sigma, option_type)
        + price(S - h_s, SIGMA - h_sigma, option_type)
    ) / (4 * h_s * h_sigma)

    assert analytical == pytest.approx(
        numerical,
        rel=1e-3,
        abs=1e-5,
    )


# ---------------------------------------------------------
# Volga: second finite difference in volatility
# ---------------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
def test_volga_finite_difference(option_type):

    h_sigma = 0.001

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["volga"]

    numerical = (
        price(S, SIGMA + h_sigma, option_type)
        - 2 * price(S, SIGMA, option_type)
        + price(S, SIGMA - h_sigma, option_type)
    ) / (h_sigma ** 2)

    assert analytical == pytest.approx(
        numerical,
        rel=1e-3,
        abs=1e-4,
    )
