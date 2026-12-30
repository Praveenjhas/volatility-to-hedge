
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.volatility.garch import fit_garch11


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


# ==================================================
# LOAD DATA
# ==================================================

def load_returns():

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
# RUN GARCH EXPERIMENT
# ==================================================

def run_garch_experiment():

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

        print("\n" + "=" * 65)

        print(f"FITTING GARCH(1,1): {ticker}")

        print("=" * 65)

        result, parameters = fit_garch11(
            returns[ticker]
        )

        # Save conditional volatility.
        combined_results[
            f"{ticker}_garch_variance_pct2"
        ] = result[
            "conditional_variance_pct2"
        ]

        combined_results[
            f"{ticker}_garch_annualized_vol_pct"
        ] = result[
            "annualized_volatility_pct"
        ]

        # Store estimated parameters.
        summary.append({
            "ticker": ticker,
            **parameters
        })

        # Display parameters.
        for name, value in parameters.items():

            print(f"{name}: {value:.8f}")

        # Plot conditional volatility.
        figure, ax = plt.subplots(
            figsize=(13, 6)
        )

        ax.plot(
            result.index,
            result["annualized_volatility_pct"],
            linewidth=1.1,
            label="GARCH(1,1)"
        )

        ax.set_title(
            f"{ticker}: GARCH(1,1) Annualized Volatility"
        )

        ax.set_xlabel("Date")

        ax.set_ylabel(
            "Annualized volatility (%)"
        )

        ax.legend()

        ax.grid(alpha=0.25)

        figure.tight_layout()

        figure.savefig(
            FIGURE_DIR
            / f"{ticker}_garch_volatility.png",
            dpi=150
        )

        plt.close(figure)

    # Save outputs.
    combined_results.index.name = "Date"

    combined_results.to_csv(
        OUTPUT_DIR / "garch_filtered_estimates.csv"
    )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "garch_parameter_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print("GARCH PARAMETER SUMMARY")

    print("=" * 65)

    print(
        summary_df.round(6).to_string(index=False)
    )

    print("\nGARCH experiment completed successfully!")

    print(
        f"\nFiltered estimates: "
        f"{OUTPUT_DIR / 'garch_filtered_estimates.csv'}"
    )

    print(f"\nFigures: {FIGURE_DIR}")


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_garch_experiment()
