
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import jarque_bera, skew, kurtosis, norm

from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch
)

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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

TRADING_DAYS = 252

LJUNG_BOX_LAGS = [5, 10, 20]

ARCH_LAGS = 10


# ==================================================
# 2. LOAD LOG RETURNS
# ==================================================

def load_returns():

    if not RETURNS_FILE.exists():
        raise FileNotFoundError(
            f"Returns file not found: {RETURNS_FILE}. "
            "Run preprocessing.py first."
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

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    )

    returns = returns.dropna(how="all")

    if returns.empty:
        raise ValueError("No valid return data found.")

    print("\nLoaded return dataset successfully.")
    print("Shape:", returns.shape)

    return returns


# ==================================================
# 3. DISTRIBUTION STATISTICS
# ==================================================

def calculate_distribution_statistics(returns):

    results = []

    for ticker in returns.columns:

        x = returns[ticker].dropna().to_numpy(
            dtype=float
        )

        if len(x) < 30:
            raise ValueError(
                f"Insufficient observations for {ticker}"
            )

        daily_mean = np.mean(x)

        daily_std = np.std(
            x,
            ddof=1
        )

        # Annualized volatility assumes
        # 252 trading days per year.
        annualized_volatility = (
            daily_std * np.sqrt(TRADING_DAYS)
        )

        # Sample skewness.
        skewness = skew(
            x,
            bias=False
        )

        # Fisher excess kurtosis:
        # Normal distribution has excess kurtosis = 0.
        excess_kurtosis = kurtosis(
            x,
            fisher=True,
            bias=False
        )

        # Jarque-Bera normality test.
        jb_result = jarque_bera(x)

        results.append({

            "ticker": ticker,

            "observations": len(x),

            "mean_daily_return_pct": daily_mean * 100,

            "daily_volatility_pct": daily_std * 100,

            "annualized_volatility_pct":
                annualized_volatility * 100,

            "skewness": skewness,

            "excess_kurtosis": excess_kurtosis,

            "jarque_bera_statistic":
                float(jb_result.statistic),

            "jarque_bera_pvalue":
                float(jb_result.pvalue)

        })

    return pd.DataFrame(results)


# ==================================================
# 4. LJUNG-BOX AUTOCORRELATION TESTS
# ==================================================

def calculate_ljung_box_tests(returns):

    results = []

    for ticker in returns.columns:

        x = returns[ticker].dropna()

        # Test both raw returns and squared returns.
        series_to_test = {

            "returns": x,

            "squared_returns": x ** 2

        }

        for series_name, series in series_to_test.items():

            test_result = acorr_ljungbox(
                series,
                lags=LJUNG_BOX_LAGS,
                return_df=True
            )

            for lag, row in test_result.iterrows():

                results.append({

                    "ticker": ticker,

                    "series": series_name,

                    "lag": lag,

                    "ljung_box_statistic":
                        row["lb_stat"],

                    "pvalue":
                        row["lb_pvalue"]

                })

    return pd.DataFrame(results)


# ==================================================
# 5. ARCH-LM TEST
# ==================================================

def calculate_arch_tests(returns):

    results = []

    for ticker in returns.columns:

        x = returns[ticker].dropna()

        # The ARCH test is applied to demeaned returns.
        residuals = x - x.mean()

        lm_stat, lm_pvalue, f_stat, f_pvalue = (
            het_arch(
                residuals,
                nlags=ARCH_LAGS
            )
        )

        results.append({

            "ticker": ticker,

            "arch_lags": ARCH_LAGS,

            "lm_statistic": lm_stat,

            "lm_pvalue": lm_pvalue,

            "f_statistic": f_stat,

            "f_pvalue": f_pvalue

        })

    return pd.DataFrame(results)


# ==================================================
# 6. PLOT RETURN DISTRIBUTION
# ==================================================

def plot_return_distribution(returns, ticker):

    x = returns[ticker].dropna().to_numpy() * 100

    mean = np.mean(x)
    std = np.std(x, ddof=1)

    figure, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        x,
        bins=60,
        density=True,
        alpha=0.65,
        label="Empirical returns"
    )

    grid = np.linspace(
        np.min(x),
        np.max(x),
        500
    )

    normal_density = norm.pdf(
        grid,
        loc=mean,
        scale=std
    )

    ax.plot(
        grid,
        normal_density,
        linewidth=2,
        label="Fitted normal distribution"
    )

    ax.set_title(
        f"{ticker}: Daily Return Distribution"
    )

    ax.set_xlabel("Daily log return (%)")
    ax.set_ylabel("Probability density")

    ax.legend()
    ax.grid(alpha=0.2)

    figure.tight_layout()

    figure.savefig(
        FIGURE_DIR / f"{ticker}_return_distribution.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# 7. PLOT NORMAL Q-Q PLOT
# ==================================================

def plot_qq(returns, ticker):

    x = returns[ticker].dropna().to_numpy()

    figure, ax = plt.subplots(figsize=(8, 6))

    qqplot(
        x,
        line="s",
        ax=ax
    )

    ax.set_title(
        f"{ticker}: Normal Q-Q Plot"
    )

    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Observed return quantiles")

    ax.grid(alpha=0.2)

    figure.tight_layout()

    figure.savefig(
        FIGURE_DIR / f"{ticker}_qq_plot.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# 8. PLOT RETURN AUTOCORRELATION
# ==================================================

def plot_return_acf(returns, ticker):

    x = returns[ticker].dropna()

    figure, ax = plt.subplots(figsize=(9, 5))

    plot_acf(
        x,
        lags=40,
        zero=False,
        alpha=0.05,
        ax=ax
    )

    ax.set_title(
        f"{ticker}: Return Autocorrelation"
    )

    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")

    figure.tight_layout()

    figure.savefig(
        FIGURE_DIR / f"{ticker}_return_acf.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# 9. PLOT SQUARED RETURN AUTOCORRELATION
# ==================================================

def plot_squared_return_acf(returns, ticker):

    x = returns[ticker].dropna() ** 2

    figure, ax = plt.subplots(figsize=(9, 5))

    plot_acf(
        x,
        lags=40,
        zero=False,
        alpha=0.05,
        ax=ax
    )

    ax.set_title(
        f"{ticker}: Squared Return Autocorrelation"
    )

    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")

    figure.tight_layout()

    figure.savefig(
        FIGURE_DIR / f"{ticker}_squared_return_acf.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# 10. RUN COMPLETE DIAGNOSTIC ANALYSIS
# ==================================================

def run_diagnostics():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    returns = load_returns()

    print("\nCalculating distribution statistics...")

    distribution_stats = (
        calculate_distribution_statistics(returns)
    )

    print("\nRunning Ljung-Box tests...")

    ljung_box_results = (
        calculate_ljung_box_tests(returns)
    )

    print("\nRunning ARCH-LM tests...")

    arch_results = (
        calculate_arch_tests(returns)
    )

    # Save numerical reports.
    distribution_stats.to_csv(
        OUTPUT_DIR / "distribution_statistics.csv",
        index=False
    )

    ljung_box_results.to_csv(
        OUTPUT_DIR / "ljung_box_results.csv",
        index=False
    )

    arch_results.to_csv(
        OUTPUT_DIR / "arch_test_results.csv",
        index=False
    )

    # Generate five plots for each asset.
    for ticker in returns.columns:

        print(f"\nGenerating charts for {ticker}...")

        plot_return_distribution(returns, ticker)

        plot_qq(returns, ticker)

        plot_return_acf(returns, ticker)

        plot_squared_return_acf(returns, ticker)

        # Fifth chart: time-series of daily returns.
        figure, ax = plt.subplots(figsize=(12, 5))

        (returns[ticker] * 100).plot(
            ax=ax,
            linewidth=0.7
        )

        ax.set_title(
            f"{ticker}: Historical Daily Log Returns"
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Daily return (%)")
        ax.grid(alpha=0.2)

        figure.tight_layout()

        figure.savefig(
            FIGURE_DIR / f"{ticker}_return_series.png",
            dpi=150
        )

        plt.close(figure)

    # Print final numerical reports.
    print("\n" + "=" * 65)
    print("DISTRIBUTION STATISTICS")
    print("=" * 65)

    print(
        distribution_stats.round(5).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("LJUNG-BOX TEST RESULTS")
    print("=" * 65)

    print(
        ljung_box_results.round(6).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("ARCH-LM TEST RESULTS")
    print("=" * 65)

    print(
        arch_results.round(6).to_string(index=False)
    )

    print("\nAnalysis completed successfully!")

    print(f"\nNumerical reports: {OUTPUT_DIR}")

    print(f"\nCharts: {FIGURE_DIR}")


# ==================================================
# 11. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_diagnostics()
