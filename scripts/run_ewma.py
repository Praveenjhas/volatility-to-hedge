
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import src
from src.volatility.ewma import (
    calculate_ewma_variance,
    forecast_next_variance
)


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RETURNS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "log_returns.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
)

DECAY_FACTORS = [0.90, 0.94, 0.97]

INITIAL_WINDOW = 60

TRADING_DAYS = 252


# ==================================================
# LOAD DATA
# ==================================================

def load_returns():

    if not RETURNS_FILE.exists():
        raise FileNotFoundError(
            f"Returns file not found: {RETURNS_FILE}"
        )

    returns = pd.read_csv(
        RETURNS_FILE,
        index_col="Date",
        parse_dates=True
    )

    returns = returns.apply(
        pd.to_numeric,
        errors="coerce"
    )

    return returns


# ==================================================
# RUN EWMA EXPERIMENT
# ==================================================

def run_ewma_experiment():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    returns = load_returns()

    combined_results = pd.DataFrame(
        index=returns.index
    )

    summary = []

    for ticker in returns.columns:

        print(f"\nProcessing {ticker}...")

        figure, ax = plt.subplots(
            figsize=(13, 6)
        )

        for decay in DECAY_FACTORS:

            result = calculate_ewma_variance(
                returns=returns[ticker],
                decay=decay,
                initial_window=INITIAL_WINDOW
            )

            # Save forecast variance.
            variance_column = (
                f"{ticker}_variance_lambda_{decay:.2f}"
            )

            combined_results[variance_column] = (
                result["ewma_variance_forecast"]
            )

            # Annualized volatility in percentage terms.
            volatility_column = (
                f"{ticker}_annualized_vol_lambda_{decay:.2f}"
            )

            combined_results[volatility_column] = (
                result["ewma_annualized_volatility"] * 100
            )

            # Calculate next-observation forecast.
            next_variance = forecast_next_variance(
                result,
                decay
            )

            next_annualized_volatility = (
                np.sqrt(next_variance)
                * np.sqrt(TRADING_DAYS)
                * 100
            )

            # Plot annualized conditional volatility.
            ax.plot(
                result.index,
                result["ewma_annualized_volatility"] * 100,
                label=f"Lambda = {decay:.2f}",
                linewidth=1.1
            )

            half_life = (
                np.log(0.5) / np.log(decay)
            )

            summary.append({

                "ticker": ticker,

                "decay": decay,

                "half_life_days": half_life,

                "next_observation_annualized_volatility_pct":
                    next_annualized_volatility

            })

            print(
                f"Lambda {decay:.2f}: "
                f"Next-observation annualized volatility = "
                f"{next_annualized_volatility:.4f}%"
            )

        # Plot formatting.
        ax.set_title(
            f"{ticker}: EWMA Annualized Volatility"
        )

        ax.set_xlabel("Date")

        ax.set_ylabel(
            "Annualized volatility (%)"
        )

        ax.legend()

        ax.grid(alpha=0.25)

        figure.tight_layout()

        figure.savefig(
            FIGURE_DIR / f"{ticker}_ewma_volatility.png",
            dpi=150
        )

        plt.close(figure)

    # Save all filtered forecasts.
    combined_results.index.name = "Date"

    combined_results.to_csv(
        OUTPUT_DIR / "ewma_filtered_estimates.csv"
    )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "ewma_next_observation_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print("EWMA NEXT-OBSERVATION FORECAST SUMMARY")

    print("=" * 65)

    print(
        summary_df.round(5).to_string(index=False)
    )

    print("\nEWMA experiment completed successfully!")

    print(
        f"\nSaved forecasts: "
        f"{OUTPUT_DIR / 'ewma_filtered_estimates.csv'}"
    )

    print(f"\nSaved charts: {FIGURE_DIR}")


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_ewma_experiment()
