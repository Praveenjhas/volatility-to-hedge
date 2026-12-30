
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "adjusted_close_prices.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

RETURNS_FILE = PROCESSED_DIR / "log_returns.csv"


# --------------------------------------------------
# Load and validate adjusted prices
# --------------------------------------------------

def load_adjusted_prices(file_path=RAW_DATA_FILE):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Price data not found: {file_path}"
        )

    prices = pd.read_csv(
        file_path,
        index_col="Date",
        parse_dates=True
    )

    if prices.empty:
        raise ValueError("Price dataset is empty.")

    # Ensure datetime index and chronological order.
    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    prices = prices.loc[prices.index.notna()]

    prices.index.name = "Date"

    # Standardize ticker names.
    prices.columns = [
        str(column).strip().upper()
        for column in prices.columns
    ]

    if prices.columns.has_duplicates:
        raise ValueError("Duplicate ticker columns found.")

    # Convert all observations to numeric values.
    prices = prices.apply(
        pd.to_numeric,
        errors="coerce"
    )

    prices = prices.sort_index()

    # Remove duplicate dates.
    prices = prices.loc[
        ~prices.index.duplicated(keep="last")
    ]

    # Prices must be strictly positive.
    prices = prices.mask(prices <= 0)

    # Remove rows where every asset is missing.
    # Never forward-fill prices.
    prices = prices.dropna(how="all")

    if prices.empty:
        raise ValueError("No valid prices available.")

    return prices


# --------------------------------------------------
# Calculate logarithmic returns
# --------------------------------------------------

def calculate_log_returns(prices):

    if not isinstance(prices, pd.DataFrame):
        raise TypeError(
            "Prices must be a pandas DataFrame."
        )

    if prices.empty:
        raise ValueError("Price dataset is empty.")

    invalid_prices = (
        prices.notna() & (prices <= 0)
    )

    if invalid_prices.any().any():
        raise ValueError(
            "Non-positive prices found."
        )

    # Log return:
    # r_t = ln(P_t / P_(t-1))
    #     = ln(P_t) - ln(P_(t-1))

    log_returns = np.log(prices).diff()

    # Replace infinite values, if any.
    log_returns = log_returns.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Preserve rows where at least one asset has a valid return.
    log_returns = log_returns.dropna(how="all")

    return log_returns


# --------------------------------------------------
# Save processed returns
# --------------------------------------------------

def save_log_returns(log_returns):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log_returns.to_csv(RETURNS_FILE)

    print(f"\nLog returns saved to: {RETURNS_FILE}")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("Loading adjusted equity prices...")

    prices = load_adjusted_prices()

    print("\nPrice dataset shape:")
    print(prices.shape)

    print("\nCalculating logarithmic returns...")

    returns = calculate_log_returns(prices)

    print("\nReturn dataset shape:")
    print(returns.shape)

    print("\nFirst five observations:")
    print(returns.head())

    print("\nLast five observations:")
    print(returns.tail())

    print("\nMissing return observations:")
    print(returns.isna().sum())

    print("\nBasic return statistics:")
    print(returns.describe())

    save_log_returns(returns)

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
