
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. Locate the project and latest implied-volatility file
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OPTIONS_DIR = PROJECT_ROOT / "data" / "processed" / "options"
PLOT_DIR = OPTIONS_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(OPTIONS_DIR.glob("spx_iv_surface_*.csv"))

if not files:
    raise FileNotFoundError(
        "No SPX implied-volatility surface CSV found."
    )

input_file = files[-1]

print(f"Loading: {input_file.name}")

df = pd.read_csv(input_file)


# ---------------------------------------------------------
# 2. Validate required columns
# ---------------------------------------------------------

required_columns = [
    "expiration",
    "strike",
    "side",
    "iv_mid",
    "time_to_expiry",
    "underlyingPrice",
    "risk_free_rate",
    "implied_carry_yield",
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

df = df.dropna(subset=required_columns).copy()

df["side"] = df["side"].str.lower()

df = df[
    df["side"].isin(["call", "put"])
    & (df["iv_mid"] > 0)
    & (df["time_to_expiry"] > 0)
].copy()


# ---------------------------------------------------------
# 3. Calculate forward price and log-forward moneyness
# ---------------------------------------------------------

# F = S * exp((r-q)*T)

df["forward_price"] = (
    df["underlyingPrice"]
    * np.exp(
        (df["risk_free_rate"] - df["implied_carry_yield"])
        * df["time_to_expiry"]
    )
)

# k = ln(K/F)

df["log_forward_moneyness"] = np.log(
    df["strike"] / df["forward_price"]
)

# Convert implied volatility from decimal to percentage
df["iv_pct"] = df["iv_mid"] * 100


# ---------------------------------------------------------
# 4. Create expiry labels
# ---------------------------------------------------------

# The expiration column in this dataset is a Unix timestamp.

df["expiry_date"] = pd.to_datetime(
    pd.to_numeric(df["expiration"]),
    unit="s",
    utc=True,
).dt.strftime("%Y-%m-%d")


# ---------------------------------------------------------
# 5. Plot 1: Implied volatility smile against strike
# ---------------------------------------------------------

expiries = sorted(df["expiry_date"].unique())

fig, axes = plt.subplots(
    1,
    len(expiries),
    figsize=(16, 5),
    squeeze=False,
)

for i, expiry in enumerate(expiries):

    ax = axes[0, i]

    subset = df[df["expiry_date"] == expiry]

    for side in ["call", "put"]:

        side_data = subset[
            subset["side"] == side
        ].sort_values("strike")

        ax.plot(
            side_data["strike"],
            side_data["iv_pct"],
            marker="o",
            label=side.capitalize(),
        )

    ax.set_title(f"Expiry: {expiry}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Volatility (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle(
    "SPX Implied Volatility Smile by Expiration",
    fontsize=14,
)

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "spx_iv_smile_by_strike.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# 6. Plot 2: Implied volatility against log-forward moneyness
# ---------------------------------------------------------

fig, axes = plt.subplots(
    1,
    len(expiries),
    figsize=(16, 5),
    squeeze=False,
)

for i, expiry in enumerate(expiries):

    ax = axes[0, i]

    subset = df[df["expiry_date"] == expiry]

    for side in ["call", "put"]:

        side_data = subset[
            subset["side"] == side
        ].sort_values("log_forward_moneyness")

        ax.plot(
            side_data["log_forward_moneyness"],
            side_data["iv_pct"],
            marker="o",
            label=side.capitalize(),
        )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
        label="ATM forward",
    )

    ax.set_title(f"Expiry: {expiry}")
    ax.set_xlabel("Log-forward moneyness ln(K/F)")
    ax.set_ylabel("Implied Volatility (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle(
    "SPX Implied Volatility vs Log-Forward Moneyness",
    fontsize=14,
)

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "spx_iv_smile_forward_moneyness.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# 7. Plot 3: ATM implied volatility term structure
# ---------------------------------------------------------

# First average call and put IVs at the same strike.
# This avoids treating call and put observations as
# separate maturity points.

atm_data = (
    df.groupby(
        [
            "expiry_date",
            "strike",
            "time_to_expiry",
            "forward_price",
        ],
        as_index=False,
    )
    .agg(
        iv_pct=("iv_pct", "mean")
    )
)

# Find the strike closest to the forward for each expiry.

atm_data["forward_distance"] = np.abs(
    np.log(atm_data["strike"] / atm_data["forward_price"])
)

atm_points = (
    atm_data.sort_values("forward_distance")
    .groupby("expiry_date", as_index=False)
    .first()
    .sort_values("time_to_expiry")
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    atm_points["time_to_expiry"] * 365,
    atm_points["iv_pct"],
    marker="o",
)

for _, row in atm_points.iterrows():

    ax.annotate(
        row["expiry_date"],
        (
            row["time_to_expiry"] * 365,
            row["iv_pct"],
        ),
        xytext=(5, 8),
        textcoords="offset points",
    )

ax.set_title("SPX ATM Implied Volatility Term Structure")
ax.set_xlabel("Time to Expiry (Days)")
ax.set_ylabel("ATM Implied Volatility (%)")
ax.grid(True, alpha=0.3)

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "spx_atm_iv_term_structure.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------
# 8. Print ATM term structure data
# ---------------------------------------------------------

print("\nATM IMPLIED VOLATILITY TERM STRUCTURE")
print("-" * 60)

print(
    atm_points[
        [
            "expiry_date",
            "time_to_expiry",
            "strike",
            "forward_price",
            "iv_pct",
        ]
    ].to_string(index=False)
)

print("\nCharts saved in:")
print(PLOT_DIR)

print("\nVolatility visualization pipeline completed.")
