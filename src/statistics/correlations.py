
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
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

ROLLING_WINDOWS = [60, 120]


# ==================================================
# 2. LOAD RETURNS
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

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    )

    returns = returns.sort_index()

    returns = returns.loc[
        ~returns.index.duplicated(keep="last")
    ]

    required_assets = ["SPY", "QQQ", "NVDA"]

    missing_assets = [
        asset for asset in required_assets
        if asset not in returns.columns
    ]

    if missing_assets:
        raise ValueError(
            f"Missing assets: {missing_assets}"
        )

    if returns.empty:
        raise ValueError("No valid return data.")

    return returns[required_assets]


# ==================================================
# 3. FULL-SAMPLE CORRELATION MATRIX
# ==================================================

def calculate_full_sample_correlation(returns):

    """
    Calculate Pearson correlation between
    the complete return series.

    Pandas uses pairwise complete observations.
    """

    correlation_matrix = returns.corr(
        method="pearson"
    )

    return correlation_matrix


# ==================================================
# 4. CALCULATE ROLLING CORRELATIONS
# ==================================================

def calculate_rolling_correlations(
    returns,
    windows=ROLLING_WINDOWS
):

    """
    Calculate rolling Pearson correlations
    for every pair of assets.

    Example:
    SPY-NVDA: 60-day rolling correlation
    SPY-NVDA: 120-day rolling correlation
    """

    assets = returns.columns.tolist()

    asset_pairs = list(
        combinations(assets, 2)
    )

    rolling_results = pd.DataFrame(
        index=returns.index
    )

    for asset_x, asset_y in asset_pairs:

        # Ensure pairwise observations are aligned.
        pair_returns = returns[
            [asset_x, asset_y]
        ].dropna()

        for window in windows:

            column_name = (
                f"{asset_x}_{asset_y}_{window}D"
            )

            rolling_corr = (
                pair_returns[asset_x]
                .rolling(
                    window=window,
                    min_periods=window
                )
                .corr(pair_returns[asset_y])
            )

            rolling_results[column_name] = (
                rolling_corr
            )

    return rolling_results


# ==================================================
# 5. CREATE PAIRWISE SUMMARY
# ==================================================

def create_correlation_summary(
    full_sample_corr,
    rolling_results
):

    pairs = [
        ("SPY", "QQQ"),
        ("SPY", "NVDA"),
        ("QQQ", "NVDA")
    ]

    summary = []

    for asset_x, asset_y in pairs:

        name_60 = f"{asset_x}_{asset_y}_60D"
        name_120 = f"{asset_x}_{asset_y}_120D"

        summary.append({

            "asset_pair": f"{asset_x}-{asset_y}",

            "full_sample_correlation":
                full_sample_corr.loc[
                    asset_x, asset_y
                ],

            "latest_60d_correlation":
                rolling_results[name_60].iloc[-1],

            "latest_120d_correlation":
                rolling_results[name_120].iloc[-1]

        })

    return pd.DataFrame(summary)


# ==================================================
# 6. PLOT ROLLING CORRELATIONS
# ==================================================

def plot_rolling_correlations(rolling_results):

    asset_pairs = [
        ("SPY", "QQQ"),
        ("SPY", "NVDA"),
        ("QQQ", "NVDA")
    ]

    for asset_x, asset_y in asset_pairs:

        col_60 = f"{asset_x}_{asset_y}_60D"
        col_120 = f"{asset_x}_{asset_y}_120D"

        figure, ax = plt.subplots(
            figsize=(13, 6)
        )

        ax.plot(
            rolling_results.index,
            rolling_results[col_60],
            label="60-day correlation",
            linewidth=1.1
        )

        ax.plot(
            rolling_results.index,
            rolling_results[col_120],
            label="120-day correlation",
            linewidth=1.5
        )

        # Zero correlation reference.
        ax.axhline(
            y=0,
            linestyle="--",
            linewidth=0.8
        )

        ax.set_ylim(-1.05, 1.05)

        ax.set_title(
            f"Dynamic Correlation: {asset_x} vs {asset_y}"
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Pearson correlation")

        ax.legend()
        ax.grid(alpha=0.2)

        figure.tight_layout()

        figure.savefig(
            FIGURE_DIR
            / f"rolling_correlation_{asset_x}_{asset_y}.png",
            dpi=150
        )

        plt.close(figure)


# ==================================================
# 7. PLOT FULL-SAMPLE CORRELATION HEATMAP
# ==================================================

def plot_correlation_heatmap(correlation_matrix):

    figure, ax = plt.subplots(
        figsize=(8, 6)
    )

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    assets = correlation_matrix.columns

    ax.set_xticks(range(len(assets)))
    ax.set_yticks(range(len(assets)))

    ax.set_xticklabels(assets)
    ax.set_yticklabels(assets)

    # Display actual correlation values.
    for i in range(len(assets)):

        for j in range(len(assets)):

            value = correlation_matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="black"
            )

    ax.set_title(
        "Full-Sample Equity Return Correlation"
    )

    figure.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    figure.tight_layout()

    figure.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=150
    )

    plt.close(figure)


# ==================================================
# 8. MAIN RESEARCH PIPELINE
# ==================================================

def run_correlation_analysis():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading equity returns...")

    returns = load_returns()

    print("\nDataset shape:")
    print(returns.shape)

    # Full sample correlations.
    print("\nCalculating full-sample correlations...")

    full_sample_corr = (
        calculate_full_sample_correlation(returns)
    )

    print("\nFull-sample correlation matrix:")
    print(full_sample_corr.round(4))

    # Rolling correlations.
    print("\nCalculating rolling correlations...")

    rolling_results = (
        calculate_rolling_correlations(returns)
    )

    print("\nRolling correlation data:")
    print(rolling_results.tail())

    # Summary.
    summary = create_correlation_summary(
        full_sample_corr,
        rolling_results
    )

    print("\nCorrelation summary:")
    print(summary.round(4).to_string(index=False))

    # Save numerical outputs.
    full_sample_corr.to_csv(
        OUTPUT_DIR / "full_sample_correlation.csv"
    )

    rolling_results.to_csv(
        OUTPUT_DIR / "rolling_correlations.csv"
    )

    summary.to_csv(
        OUTPUT_DIR / "correlation_summary.csv",
        index=False
    )

    # Generate plots.
    plot_rolling_correlations(rolling_results)

    plot_correlation_heatmap(full_sample_corr)

    print("\nCorrelation analysis completed!")

    print(f"\nReports: {OUTPUT_DIR}")

    print(f"\nCharts: {FIGURE_DIR}")


# ==================================================
# 9. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_correlation_analysis()
