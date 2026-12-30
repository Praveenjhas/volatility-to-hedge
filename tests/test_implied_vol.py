
import pytest

from src.derivatives.black_scholes import black_scholes_price
from src.derivatives.implied_vol import implied_volatility


SPOT = 7046.27
STRIKE = 7050.00
RATE = 0.04
DIVIDEND_YIELD = 0.015
TIME = 29 / 365


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("known_vol", [0.10, 0.22, 0.35, 0.60])
def test_implied_volatility_round_trip(option_type, known_vol):

    market_price = black_scholes_price(
        spot=SPOT,
        strike=STRIKE,
        time_to_expiry=TIME,
        rate=RATE,
        dividend_yield=DIVIDEND_YIELD,
        volatility=known_vol,
        option_type=option_type,
    )

    recovered_vol = implied_volatility(
        market_price=market_price,
        spot=SPOT,
        strike=STRIKE,
        time_to_expiry=TIME,
        rate=RATE,
        dividend_yield=DIVIDEND_YIELD,
        option_type=option_type,
    )

    assert recovered_vol == pytest.approx(
        known_vol,
        abs=1e-8,
    )


def test_rejects_invalid_option_type():

    with pytest.raises(ValueError):
        implied_volatility(
            market_price=100,
            spot=SPOT,
            strike=STRIKE,
            time_to_expiry=TIME,
            rate=RATE,
            dividend_yield=DIVIDEND_YIELD,
            option_type="invalid",
        )


def test_rejects_price_below_lower_bound():

    with pytest.raises(ValueError):
        implied_volatility(
            market_price=0,
            spot=SPOT,
            strike=STRIKE,
            time_to_expiry=TIME,
            rate=RATE,
            dividend_yield=DIVIDEND_YIELD,
            option_type="call",
        )


def test_rejects_expired_option():

    with pytest.raises(ValueError):
        implied_volatility(
            market_price=100,
            spot=SPOT,
            strike=STRIKE,
            time_to_expiry=0,
            rate=RATE,
            dividend_yield=DIVIDEND_YIELD,
            option_type="call",
        )
