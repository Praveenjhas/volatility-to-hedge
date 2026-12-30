import pytest

from src.derivatives.black_scholes import (
    black_scholes_price,
)


SPOT = 7046.27
STRIKE = 7050.00
RATE = 0.04
DIVIDEND_YIELD = 0.015
TIME = 29 / 365
VOLATILITY = 0.22


def price(option_type, volatility=VOLATILITY, time=TIME):
    return black_scholes_price(
        spot=SPOT,
        strike=STRIKE,
        time_to_expiry=time,
        rate=RATE,
        dividend_yield=DIVIDEND_YIELD,
        volatility=volatility,
        option_type=option_type,
    )


def test_call_price_is_positive():
    assert price("call") >= 0


def test_put_price_is_positive():
    assert price("put") >= 0


def test_put_call_parity():
    call = price("call")
    put = price("put")

    expected_difference = (
        SPOT * __import__("math").exp(-DIVIDEND_YIELD * TIME)
        - STRIKE * __import__("math").exp(-RATE * TIME)
    )

    assert call - put == pytest.approx(
        expected_difference,
        abs=1e-8,
    )


def test_call_price_increases_with_volatility():
    low_vol = price("call", volatility=0.15)
    high_vol = price("call", volatility=0.35)

    assert high_vol > low_vol


def test_put_price_increases_with_volatility():
    low_vol = price("put", volatility=0.15)
    high_vol = price("put", volatility=0.35)

    assert high_vol > low_vol


def test_call_expiry_payoff():
    call = price("call", time=0.0)

    assert call == max(SPOT - STRIKE, 0.0)


def test_put_expiry_payoff():
    put = price("put", time=0.0)

    assert put == max(STRIKE - SPOT, 0.0)