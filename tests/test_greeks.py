
import pytest

from src.derivatives.black_scholes import black_scholes_price
from src.derivatives.greeks import black_scholes_greeks


S = 7046.27
K = 7050.0
T = 29 / 365
R = 0.0429
Q = 0.012463
SIGMA = 0.22


def price(spot=S, volatility=SIGMA, time=T, rate=R,
          option_type="call"):

    return black_scholes_price(
        spot=spot,
        strike=K,
        time_to_expiry=time,
        rate=rate,
        dividend_yield=Q,
        volatility=volatility,
        option_type=option_type,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_delta_finite_difference(option_type):

    h = 0.01

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["delta"]

    numerical = (
        price(spot=S + h, option_type=option_type)
        - price(spot=S - h, option_type=option_type)
    ) / (2 * h)

    assert analytical == pytest.approx(
        numerical, rel=1e-5
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_gamma_finite_difference(option_type):

    h = 0.1

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["gamma"]

    numerical = (
        price(spot=S + h, option_type=option_type)
        - 2 * price(option_type=option_type)
        + price(spot=S - h, option_type=option_type)
    ) / (h ** 2)

    assert analytical == pytest.approx(
        numerical, rel=1e-4
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_vega_finite_difference(option_type):

    h = 0.0001

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["vega"]

    numerical = (
        price(volatility=SIGMA + h, option_type=option_type)
        - price(volatility=SIGMA - h, option_type=option_type)
    ) / (2 * h)

    assert analytical == pytest.approx(
        numerical, rel=1e-5
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_rho_finite_difference(option_type):

    h = 0.0001

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["rho"]

    numerical = (
        price(rate=R + h, option_type=option_type)
        - price(rate=R - h, option_type=option_type)
    ) / (2 * h)

    assert analytical == pytest.approx(
        numerical, rel=1e-5
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_theta_finite_difference(option_type):

    h = 1 / 365

    analytical = black_scholes_greeks(
        S, K, T, R, Q, SIGMA, option_type
    )["theta_daily"]

    numerical = (
        price(time=T - h, option_type=option_type)
        - price(time=T + h, option_type=option_type)
    ) / 2

    assert analytical == pytest.approx(
        numerical, rel=5e-4, abs=1e-5
    )
