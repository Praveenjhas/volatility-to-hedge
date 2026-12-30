
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.volatility.rolling_forecast import (
    forecast_one_asset,
    calculate_forecast_metrics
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

ASSETS = ["SPY", "QQQ", "NVDA"]


# ==================================================
# LOAD DATA
# ==================================================

def load_returns():

    if not RETURNS_FILE.exists():
        raise FileNotFoundError(
            f"Missing return data: {RETURNS_FILE}"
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
# PLOT OUT-OF-SAMPLE VOLATILITY FORECASTS
# ==================================================

def plot_forecasts(
    forecasts,
    ticker
):

    figure, ax = plt.subplots(
        figsize=(14, 6)
    )

    # Convert percentage-squared variance forecasts
    # into annualized volatility percentages.

    models = {

        "Historical 60D":
            "historical_60d_variance_pct2",

        "EWMA":
            "ewma_variance_pct2",

        "GARCH(1,1)":
            "garch_variance_pct2"

    }

    for label, column in models.items():

        annualized_volatility = (
            np.sqrt(forecasts[column])
            * np.sqrt(252)
        )

        ax.plot(
            forecasts["date"],
            annualized_volatility,
            label=label,
            linewidth=1.0
        )

    # One-day absolute return is a very noisy
    # realized-volatility proxy, shown only for context.

    absolute_return = (
        forecasts["realized_residual_pct"].abs()
        * np.sqrt(252)
    )

    ax.plot(
        forecasts["date"],
        absolute_return,
        color="grey",
        alpha=0.18,
        linewidth=0.6,
        label="Annualized absolute daily shock (noisy proxy)"
    )

    ax.set_title(
        f"{ticker}: Rolling Out-of-Sample Volatility Forecasts"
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
        / f"{ticker}_oos_volatility_comparison.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# RUN COMPLETE BACKTEST
# ==================================================

def run_backtest():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    returns = load_returns()

    missing = [
        ticker for ticker in ASSETS
        if ticker not in returns.columns
    ]

    if missing:
        raise ValueError(
            f"Missing assets: {missing}"
        )

    all_forecasts = []

    all_metrics = []

    for ticker in ASSETS:

        print("\n" + "=" * 70)

        print(
            f"ROLLING OUT-OF-SAMPLE BACKTEST: {ticker}"
        )

        print("=" * 70)

        forecast = forecast_one_asset(
            returns=returns[ticker],
            ticker=ticker,
            estimation_window=750,
            rolling_window=60,
            refit_frequency=20,
            decay=0.94
        )

        # Generate model performance metrics.
        metrics = calculate_forecast_metrics(
            forecast
        )

        metrics.insert(
            0,
            "ticker",
            ticker
        )

        # Print results.
        print("\nForecast evaluation:")

        print(
            metrics.round(6).to_string(index=False)
        )

        print("\nTest observations:", len(forecast))

        print("Test start:", forecast["date"].min())

        print("Test end:", forecast["date"].max())

        # Plot results.
        plot_forecasts(
            forecast,
            ticker
        )

        all_forecasts.append(forecast)

        all_metrics.append(metrics)

    # --------------------------------------------------
    # Save combined forecasts and evaluation metrics
    # --------------------------------------------------

    combined_forecasts = pd.concat(
        all_forecasts,
        ignore_index=True
    )

    combined_metrics = pd.concat(
        all_metrics,
        ignore_index=True
    )

    combined_forecasts.to_csv(
        OUTPUT_DIR / "rolling_oos_forecasts.csv",
        index=False
    )

    combined_metrics.to_csv(
        OUTPUT_DIR / "rolling_oos_metrics.csv",
        index=False
    )

    print("\n" + "=" * 70)

    print("FINAL MODEL COMPARISON")

    print("=" * 70)

    print(
        combined_metrics.round(6).to_string(index=False)
    )

    print("\nRolling backtest completed successfully!")

    print(
        f"\nForecasts: "
        f"{OUTPUT_DIR / 'rolling_oos_forecasts.csv'}"
    )

    print(
        f"\nMetrics: "
        f"{OUTPUT_DIR / 'rolling_oos_metrics.csv'}"
    )

    print(
        f"\nCharts: {FIGURE_DIR}"
    )


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_backtest()
