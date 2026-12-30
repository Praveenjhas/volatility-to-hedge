
from pathlib import Path

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TICKERS = ["SPY", "QQQ", "NVDA"]

START_DATE = "2015-01-01"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_FILE = RAW_DATA_DIR / "adjusted_close_prices.csv"


# --------------------------------------------------
# Download historical market data
# --------------------------------------------------

def download_adjusted_prices(
    tickers=TICKERS,
    start_date=START_DATE,
    end_date=None
):
    """
    Download daily adjusted equity prices.

    Parameters
    ----------
    tickers : list
        Stock/ETF ticker symbols.

    start_date : str
        Inclusive beginning of historical data.

    end_date : str or None
        Exclusive end date. Defaults to tomorrow.

    Returns
    -------
    pd.DataFrame
        Adjusted closing prices indexed by trading date.
    """

    if end_date is None:
        end_date = (
            pd.Timestamp.today().normalize()
            + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")

    print("Downloading historical market data...")
    print(f"Tickers: {tickers}")
    print(f"Start date: {start_date}")
    print(f"End date (exclusive): {end_date}")

    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        group_by="column",
        progress=True,
        threads=True,
        multi_level_index=True
    )

    if data is None or data.empty:
        raise RuntimeError(
            "No market data received. Check internet "
            "connectivity and ticker symbols."
        )

    # Extract adjusted closing prices.
    # auto_adjust=True adjusts OHLC prices for
    # dividends and stock splits.

    if isinstance(data.columns, pd.MultiIndex):

        if "Close" in data.columns.get_level_values(0):
            prices = data.xs(
                "Close",
                axis=1,
                level=0
            )

        elif "Close" in data.columns.get_level_values(1):
            prices = data.xs(
                "Close",
                axis=1,
                level=1
            )

        else:
            raise ValueError(
                "Could not locate Close prices."
            )

    else:

        if "Close" not in data.columns:
            raise ValueError(
                "Close price column not found."
            )

        prices = data[["Close"]].copy()
        prices.columns = tickers

    # Data cleaning
    prices = prices.copy()

    prices.index = pd.to_datetime(prices.index)

    prices = prices.sort_index()

    prices = prices[~prices.index.duplicated(
        keep="last"
    )]

    prices = prices.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Invalid prices cannot be used for log returns.
    prices = prices.mask(prices <= 0)

    # Remove rows where every instrument is missing.
    # Do NOT forward-fill missing prices.
    prices = prices.dropna(how="all")

    if prices.empty:
        raise RuntimeError(
            "No valid closing prices after cleaning."
        )

    # Save raw historical price data.
    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prices.index.name = "Date"

    prices.to_csv(OUTPUT_FILE)

    # Download summary
    print("\nDownload successful!")

    print("\nDataset shape:")
    print(prices.shape)

    print("\nFirst observations:")
    print(prices.head())

    print("\nLast observations:")
    print(prices.tail())

    print("\nMissing values:")
    print(prices.isna().sum())

    print(f"\nSaved to: {OUTPUT_FILE}")

    return prices


# --------------------------------------------------
# Execute directly
# --------------------------------------------------

if __name__ == "__main__":

    prices = download_adjusted_prices()
