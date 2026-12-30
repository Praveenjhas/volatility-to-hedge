
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json

import numpy as np
import pandas as pd
import yfinance as yf


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "options"

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed" / "options"
)

# European-style S&P 500 index options.
TICKER = "^SPX"

TARGET_DTE = [30, 60, 90]

MIN_DTE = 7
MAX_DTE = 180

# Provisional quote-quality filter.
MAX_RELATIVE_SPREAD = 0.25

CONTRACT_MULTIPLIER = 100

EXERCISE_STYLE = "European"
SETTLEMENT_STYLE = "Cash"


# ==================================================
# 1. SELECT OPTION EXPIRATIONS
# ==================================================

def select_expirations(available_expirations):

    today_ny = datetime.now(
        ZoneInfo("America/New_York")
    ).date()

    candidates = []

    for expiry in available_expirations:

        expiry_date = pd.Timestamp(
            expiry
        ).date()

        dte = (
            expiry_date - today_ny
        ).days

        if MIN_DTE <= dte <= MAX_DTE:

            candidates.append({
                "expiration": expiry_date.strftime("%Y-%m-%d"),
                "dte": dte
            })

    if not candidates:
        raise RuntimeError(
            "No suitable future SPX expirations found."
        )

    selected = []

    for target in TARGET_DTE:

        remaining = [
            item for item in candidates
            if item["expiration"] not in [
                selected_item["expiration"]
                for selected_item in selected
            ]
        ]

        if not remaining:
            break

        nearest = min(
            remaining,
            key=lambda item: abs(
                item["dte"] - target
            )
        )

        selected.append(nearest)

    return selected


# ==================================================
# 2. GET UNDERLYING SPOT PRICE
# ==================================================

def get_underlying_spot(chain, ticker):

    underlying = chain.underlying or {}

    # Prefer the market price included with the
    # option-chain response.

    for key in [
        "regularMarketPrice",
        "postMarketPrice",
        "preMarketPrice"
    ]:

        value = underlying.get(key)

        if value is not None:

            value = float(value)

            if np.isfinite(value) and value > 0:

                return value, f"chain.{key}"

    # Fallback: latest available daily close.
    history = ticker.history(
        period="5d",
        interval="1d"
    )

    if history.empty:
        raise RuntimeError(
            "Could not obtain underlying spot price."
        )

    spot = float(
        history["Close"].dropna().iloc[-1]
    )

    if not np.isfinite(spot) or spot <= 0:
        raise RuntimeError("Invalid underlying price.")

    return spot, "latest_available_daily_close"


# ==================================================
# 3. PREPARE OPTION CONTRACT RECORDS
# ==================================================

def prepare_option_data(
    option_frame,
    option_type,
    expiration,
    dte,
    snapshot_time,
    spot,
    spot_source
):

    if option_frame is None or option_frame.empty:
        return pd.DataFrame()

    frame = option_frame.copy()

    required_columns = [
        "contractSymbol",
        "lastTradeDate",
        "strike",
        "lastPrice",
        "bid",
        "ask",
        "volume",
        "openInterest",
        "impliedVolatility",
        "inTheMoney",
        "contractSize",
        "currency"
    ]

    for column in required_columns:

        if column not in frame.columns:
            frame[column] = np.nan

    # Numeric conversion.
    numeric_columns = [
        "strike",
        "lastPrice",
        "bid",
        "ask",
        "volume",
        "openInterest",
        "impliedVolatility"
    ]

    for column in numeric_columns:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

    # Option metadata.
    frame["option_type"] = option_type

    frame["expiration_date"] = expiration

    frame["days_to_expiry"] = dte

    frame["snapshot_timestamp_utc"] = (
        snapshot_time.isoformat()
    )

    frame["underlying_ticker"] = TICKER

    frame["underlying_spot"] = spot

    frame["spot_source"] = spot_source

    frame["exercise_style"] = EXERCISE_STYLE

    frame["settlement_style"] = SETTLEMENT_STYLE

    frame["contract_multiplier"] = CONTRACT_MULTIPLIER

    # Calculate midpoint.
    valid_two_sided = (
        frame["bid"].notna()
        & frame["ask"].notna()
        & (frame["bid"] > 0)
        & (frame["ask"] > 0)
        & (frame["ask"] >= frame["bid"])
        & (frame["strike"] > 0)
    )

    frame["mid_price"] = np.where(
        valid_two_sided,
        (frame["bid"] + frame["ask"]) / 2,
        np.nan
    )

    frame["absolute_spread"] = np.where(
        valid_two_sided,
        frame["ask"] - frame["bid"],
        np.nan
    )

    frame["relative_spread"] = (
        frame["absolute_spread"]
        / frame["mid_price"]
    )

    frame["valid_two_sided_quote"] = (
        valid_two_sided
    )

    frame["passes_spread_filter"] = (
        valid_two_sided
        & (
            frame["relative_spread"]
            <= MAX_RELATIVE_SPREAD
        )
    )

    return frame


# ==================================================
# 4. DOWNLOAD OPTIONS DATA
# ==================================================

def download_options_chain():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot_time = datetime.now(
        timezone.utc
    )

    snapshot_id = snapshot_time.strftime(
        "%Y%m%dT%H%M%SZ"
    )

    print("\nDownloading SPX options chain...")

    ticker = yf.Ticker(TICKER)

    available_expirations = ticker.options

    if not available_expirations:
        raise RuntimeError(
            "Yahoo Finance returned no option expirations."
        )

    selected = select_expirations(
        available_expirations
    )

    print("\nSelected expiration dates:")

    for item in selected:
        print(
            item["expiration"],
            f"({item['dte']} DTE)"
        )

    all_options = []

    underlying_spot = None

    spot_source = None

    for item in selected:

        expiration = item["expiration"]

        dte = item["dte"]

        print(
            f"\nDownloading expiration: "
            f"{expiration}"
        )

        chain = ticker.option_chain(
            date=expiration
        )

        spot, source = get_underlying_spot(
            chain,
            ticker
        )

        if underlying_spot is None:
            underlying_spot = spot
            spot_source = source

        for option_type, option_frame in [
            ("call", chain.calls),
            ("put", chain.puts)
        ]:

            processed = prepare_option_data(
                option_frame=option_frame,
                option_type=option_type,
                expiration=expiration,
                dte=dte,
                snapshot_time=snapshot_time,
                spot=spot,
                spot_source=source
            )

            if not processed.empty:

                all_options.append(processed)

                print(
                    f"{option_type.upper()}: "
                    f"{len(processed)} contracts"
                )

    if not all_options:
        raise RuntimeError(
            "No option contracts were returned."
        )

    raw = pd.concat(
        all_options,
        ignore_index=True
    )

    raw["ticker"] = TICKER

    # --------------------------------------------------
    # Quote validation
    # --------------------------------------------------

    clean = raw[
        raw["passes_spread_filter"]
    ].copy()

    # --------------------------------------------------
    # Save timestamped snapshots
    # --------------------------------------------------

    raw_file = (
        RAW_DIR
        / f"spx_options_raw_{snapshot_id}.csv"
    )

    clean_file = (
        PROCESSED_DIR
        / f"spx_options_clean_{snapshot_id}.csv"
    )

    metadata_file = (
        RAW_DIR
        / f"spx_options_metadata_{snapshot_id}.json"
    )

    raw.to_csv(
        raw_file,
        index=False
    )

    clean.to_csv(
        clean_file,
        index=False
    )

    metadata = {

        "ticker": TICKER,

        "snapshot_timestamp_utc":
            snapshot_time.isoformat(),

        "underlying_spot": underlying_spot,

        "spot_source": spot_source,

        "exercise_style": EXERCISE_STYLE,

        "settlement_style": SETTLEMENT_STYLE,

        "contract_multiplier": CONTRACT_MULTIPLIER,

        "selected_expirations": selected,

        "raw_contract_count": len(raw),

        "clean_contract_count": len(clean),

        "max_relative_spread":
            MAX_RELATIVE_SPREAD,

        "data_provider": "Yahoo Finance via yfinance",

        "model_note":
            "SPX options are European-style index options. "
            "Black-Scholes-Merton is an appropriate "
            "European pricing benchmark, subject to "
            "market input and model assumptions."

    }

    with open(
        metadata_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # --------------------------------------------------
    # Print summary
    # --------------------------------------------------

    print("\n" + "=" * 65)

    print("OPTIONS DATA COLLECTION SUMMARY")

    print("=" * 65)

    print("Underlying:", TICKER)

    print("Spot:", underlying_spot)

    print("Spot source:", spot_source)

    print("Total raw contracts:", len(raw))

    print("Valid two-sided quotes:",
          raw["valid_two_sided_quote"].sum())

    print("Quotes passing spread filter:", len(clean))

    print("\nContracts by expiration and type:")

    if not clean.empty:

        print(
            clean.groupby(
                ["expiration_date", "option_type"]
            ).size()
        )

    else:

        print(
            "No quotes passed the spread filter. "
            "Try collecting during regular US market hours."
        )

    print("\nRaw file:", raw_file)

    print("Clean file:", clean_file)

    print("Metadata:", metadata_file)

    print("\nOptions download completed.")

    return raw, clean, metadata


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    download_options_chain()
