
from src.derivatives.black_scholes import (
    call_price,
    put_price,
    calculate_d1_d2,
    put_call_parity_residual
)


# ==================================================
# ILLUSTRATIVE MODEL INPUTS
# ==================================================

# These assumptions are for a mathematical test only.
# They are NOT claimed to be the market rates
# prevailing on December 10, 2026.

SPOT = 7046.27

STRIKE = 7050.0

TIME_TO_EXPIRY = 29 / 365

RISK_FREE_RATE = 0.04

DIVIDEND_YIELD = 0.015

VOLATILITY = 0.22


# ==================================================
# 1. CALCULATE D1 AND D2
# ==================================================

d1, d2 = calculate_d1_d2(
    SPOT,
    STRIKE,
    TIME_TO_EXPIRY,
    RISK_FREE_RATE,
    DIVIDEND_YIELD,
    VOLATILITY
)


# ==================================================
# 2. CALCULATE CALL PRICE
# ==================================================

call = call_price(
    SPOT,
    STRIKE,
    TIME_TO_EXPIRY,
    RISK_FREE_RATE,
    DIVIDEND_YIELD,
    VOLATILITY
)


# ==================================================
# 3. CALCULATE PUT PRICE
# ==================================================

put = put_price(
    SPOT,
    STRIKE,
    TIME_TO_EXPIRY,
    RISK_FREE_RATE,
    DIVIDEND_YIELD,
    VOLATILITY
)


# ==================================================
# 4. VERIFY PUT-CALL PARITY
# ==================================================

parity_error = put_call_parity_residual(
    call,
    put,
    SPOT,
    STRIKE,
    TIME_TO_EXPIRY,
    RISK_FREE_RATE,
    DIVIDEND_YIELD
)


# ==================================================
# 5. PRINT RESULTS
# ==================================================

print("\n" + "=" * 55)

print("BLACK-SCHOLES ENGINE VALIDATION")

print("=" * 55)

print(f"Spot: {SPOT:.4f}")

print(f"Strike: {STRIKE:.4f}")

print(f"Time to expiry: {TIME_TO_EXPIRY:.6f}")

print(f"d1: {d1:.8f}")

print(f"d2: {d2:.8f}")

print(f"Call price: {call:.6f}")

print(f"Put price: {put:.6f}")

print(f"Put-call parity residual: {parity_error:.12f}")

# A correct implementation should satisfy parity.
assert abs(parity_error) < 1e-8

# Basic positivity.
assert call >= 0

assert put >= 0

print("\nAll Black-Scholes validation checks passed!")
