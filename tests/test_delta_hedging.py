
import numpy as np
import pytest

from src.hedging.delta_hedging import simulate_delta_hedge


# ---------------------------------------------------------
# Common test inputs
# ---------------------------------------------------------

S0 = 100.0
K = 100.0
T = 0.10
R = 0.04
Q = 0.01
SIGMA = 0.20

SPOT_PATH = [
    100.0,
    101.0,
    99.0,
    102.0,
]

TIME_GRID = np.linspace(
    0.0,
    T,
    len(SPOT_PATH),
)


def run_simulation(**overrides):
    """Run a small reproducible hedge simulation."""

    params = {
        "spot_path": SPOT_PATH,
        "elapsed_years": TIME_GRID,
        "strike": K,
        "time_to_expiry": T,
        "rate": R,
        "dividend_yield": Q,
        "volatility": SIGMA,
        "option_type": "call",
        "option_position_quantity": 1.0,
        "contract_multiplier": 100.0,
        "hedge_every_n_steps": 1,
        "transaction_cost_bps": 0.0,
    }

    params.update(overrides)

    return simulate_delta_hedge(**params)


# ---------------------------------------------------------
# Test 1: Initial portfolio value is zero without costs
# ---------------------------------------------------------

def test_initial_portfolio_value_is_zero_without_costs():

    result = run_simulation()

    assert result.iloc[0]["portfolio_value"] == pytest.approx(
        0.0,
        abs=1e-8,
    )


# ---------------------------------------------------------
# Test 2: A long call requires a short underlying hedge
# ---------------------------------------------------------

def test_long_call_has_negative_initial_hedge():

    result = run_simulation()

    assert result.iloc[0]["hedge_units"] < 0


# ---------------------------------------------------------
# Test 3: A short call requires a long underlying hedge
# ---------------------------------------------------------

def test_short_call_has_positive_initial_hedge():

    result = run_simulation(
        option_position_quantity=-1.0,
    )

    assert result.iloc[0]["hedge_units"] > 0


# ---------------------------------------------------------
# Test 4: Expiry option value equals intrinsic payoff
# ---------------------------------------------------------

def test_final_option_value_is_intrinsic_payoff():

    result = run_simulation()

    final_spot = SPOT_PATH[-1]

    expected_payoff = max(
        final_spot - K,
        0.0,
    )

    assert result.iloc[-1]["option_price"] == pytest.approx(
        expected_payoff
    )


# ---------------------------------------------------------
# Test 5: Transaction costs reduce portfolio value
# ---------------------------------------------------------

def test_transaction_costs_reduce_final_portfolio_value():

    without_costs = run_simulation(
        transaction_cost_bps=0.0,
    )

    with_costs = run_simulation(
        transaction_cost_bps=1.0,
    )

    assert (
        with_costs.iloc[-1]["portfolio_value"]
        <
        without_costs.iloc[-1]["portfolio_value"]
    )


# ---------------------------------------------------------
# Test 6: More frequent hedging generates at least
# as many hedge trades on the same path
# ---------------------------------------------------------

def test_daily_rebalancing_generates_more_trades():

    daily = run_simulation(
        hedge_every_n_steps=1,
    )

    less_frequent = run_simulation(
        hedge_every_n_steps=2,
    )

    daily_trades = (
        daily["hedge_trade_units"].abs() > 1e-12
    ).sum()

    less_frequent_trades = (
        less_frequent["hedge_trade_units"].abs() > 1e-12
    ).sum()

    assert daily_trades >= less_frequent_trades


# ---------------------------------------------------------
# Test 7: Reject a time grid that does not reach expiry
# ---------------------------------------------------------

def test_rejects_time_grid_that_does_not_reach_expiry():

    with pytest.raises(ValueError):

        run_simulation(
            elapsed_years=[
                0.0,
                0.02,
                0.04,
                0.06,
            ]
        )


# ---------------------------------------------------------
# Test 8: Reject invalid hedge frequency
# ---------------------------------------------------------

def test_rejects_invalid_hedge_frequency():

    with pytest.raises(ValueError):

        run_simulation(
            hedge_every_n_steps=0,
        )


# ---------------------------------------------------------
# Test 9: Underlying hedge must be liquidated at expiry
# ---------------------------------------------------------

def test_underlying_hedge_is_closed_at_expiry():

    result = run_simulation(
        hedge_every_n_steps=2,
        transaction_cost_bps=1.0,
    )

    previous = result.iloc[-2]
    final = result.iloc[-1]

    # No underlying units should remain after expiry.
    assert final["hedge_units"] == pytest.approx(0.0)

    # The final target hedge should also be zero.
    assert final["target_hedge_units"] == pytest.approx(0.0)

    # The closing trade must be the negative of
    # the hedge position held before expiry.
    assert final["hedge_trade_units"] == pytest.approx(
        -previous["hedge_units"]
    )

    # The final liquidation must incur transaction costs.
    assert final["transaction_cost"] > 0

    # Cumulative costs must include the closing trade.
    assert (
        final["cumulative_transaction_cost"]
        >
        previous["cumulative_transaction_cost"]
    )
