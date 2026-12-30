
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RETURNS_FILE = (
    ROOT / "data" / "processed" / "log_returns.csv"
)

EWMA_FILE = (
    ROOT / "data" / "processed"
    / "ewma_filtered_estimates.csv"
)


returns = pd.read_csv(
    RETURNS_FILE,
    index_col="Date",
    parse_dates=True
)

ewma = pd.read_csv(
    EWMA_FILE,
    index_col="Date",
    parse_dates=True
)


for ticker in ["NVDA", "QQQ", "SPY"]:

    print("\n" + "=" * 65)
    print(f"ASSET: {ticker}")
    print("=" * 65)

    print("\nLAST 15 DAILY LOG RETURNS (%)")

    print(
        (returns[ticker].tail(15) * 100)
        .round(3)
        .to_string()
    )

    print("\n10 LARGEST ABSOLUTE DAILY RETURNS (%)")

    largest = (
        returns[ticker]
        .abs()
        .nlargest(10)
        * 100
    )

    print(largest.round(3).to_string())

    col = f"{ticker}_annualized_vol_lambda_0.94"

    print("\nLAST 15 EWMA VOLATILITY ESTIMATES (%)")

    print(
        ewma[col].tail(15)
        .round(3)
        .to_string()
    )
