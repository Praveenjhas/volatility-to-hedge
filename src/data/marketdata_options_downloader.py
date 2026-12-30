
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

API_TOKEN = os.getenv("MARKETDATA_API_TOKEN")

BASE_URL = (
    "https://api.marketdata.app/v1/options/chain/SPX/"
)

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "options"

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed" / "options"
)

TARGET_DTE = "30,60,90"

STRIKE_LIMIT = 5

MAX_RELATIVE_SPREAD = 0.15

MAX_QUOTE_AGE_HOURS = 72

MAX_ABSOLUTE_LOG_MONEYNESS = 0.10

REQUEST_TIMEOUT = 30


# ==========================================================
# API RESPONSE FIELDS
# ==========================================================

RESPONSE_FIELDS = [
    "optionSymbol",
    "underlying",
    "expiration",
    "side",
    "strike",
    "firstTraded",
    "dte",
    "ask",
    "askSize",
    "bid",
    "bidSize",
    "mid",
    "last",
    "volume",
    "openInterest",
    "underlyingPrice",
    "inTheMoney",
    "intrinsicValue",
    "extrinsicValue",
    "updated",
    "iv",
    "delta",
    "gamma",
    "theta",
    "vega"
]


# ==========================================================
# 1. VALIDATE API TOKEN
# ==========================================================

def validate_configuration():

    if not API_TOKEN:

        raise RuntimeError(
            "MARKETDATA_API_TOKEN was not found. "
            "Check your project's .env file."
        )

    if len(API_TOKEN.strip()) < 10:

        raise RuntimeError(
            "API token appears invalid."
        )


# ==========================================================
# 2. REQUEST OPTIONS CHAIN
# ==========================================================

def request_spx_chain():

    validate_configuration()

    headers = {

        "Authorization": f"Bearer {API_TOKEN}",

        "Accept": "application/json"

    }

    params = {

        "dte": TARGET_DTE,

        "strikeLimit": STRIKE_LIMIT,

        "range": "all",

        "pm": "true",

        "nonstandard": "false"

    }

    print("\nRequesting filtered SPX options chain...")

    print("Underlying: SPX")

    print("Target DTE:", TARGET_DTE)

    print("Strike limit:", STRIKE_LIMIT)

    print("Settlement: PM")

    response = requests.get(

        BASE_URL,

        headers=headers,

        params=params,

        timeout=REQUEST_TIMEOUT

    )

    # HTTP 203 is also a successful response.
    if response.status_code not in (200, 203):

        if response.status_code == 401:

            raise RuntimeError(
                "Authentication failed. "
                "Check your MarketData API token."
            )

        if response.status_code == 402:

            raise RuntimeError(
                "The requested endpoint or feature "
                "requires a different subscription."
            )

        if response.status_code == 429:

            raise RuntimeError(
                "API credit limit or request limit reached. "
                "Check your MarketData dashboard."
            )

        raise RuntimeError(
            f"MarketData API error: "
            f"HTTP {response.status_code}\n"
            f"{response.text[:1000]}"
        )

    try:

        payload = response.json()

    except ValueError as error:

        raise RuntimeError(
            "API response was not valid JSON."
        ) from error

    status = payload.get("s")

    if status != "ok":

        message = payload.get(
            "errmsg",
            f"API returned status: {status}"
        )

        raise RuntimeError(
            f"Options-chain request unsuccessful: {message}"
        )

    return payload, response.status_code


# ==========================================================
# 3. CONVERT RESPONSE ARRAYS TO DATAFRAME
# ==========================================================

def convert_response_to_dataframe(payload):

    if "optionSymbol" not in payload:

        raise ValueError(
            "Option symbols are missing from the response."
        )

    number_of_contracts = len(
        payload["optionSymbol"]
    )

    if number_of_contracts == 0:

        raise RuntimeError(
            "No SPX option contracts returned."
        )

    data = {}

    for field in RESPONSE_FIELDS:

        values = payload.get(field)

        if values is None:

            values = [np.nan] * number_of_contracts

        if not isinstance(values, list):

            raise ValueError(
                f"Expected array for API field: {field}"
            )

        if len(values) != number_of_contracts:

            raise ValueError(
                f"Array length mismatch for {field}: "
                f"{len(values)} versus "
                f"{number_of_contracts}"
            )

        data[field] = values

    frame = pd.DataFrame(data)

    return frame


# ==========================================================
# 4. PREPROCESS AND VALIDATE MARKET DATA
# ==========================================================

def validate_options_data(
    frame,
    snapshot_time
):

    result = frame.copy()

    numeric_columns = [

        "strike",
        "dte",
        "bid",
        "ask",
        "bidSize",
        "askSize",
        "mid",
        "last",
        "volume",
        "openInterest",
        "underlyingPrice",
        "intrinsicValue",
        "extrinsicValue",
        "updated",
        "iv",
        "delta",
        "gamma",
        "theta",
        "vega"

    ]

    for column in numeric_columns:

        result[column] = pd.to_numeric(

            result[column],

            errors="coerce"

        )

    # ------------------------------------------------------
    # Parse timestamps
    # ------------------------------------------------------

    result["expiration_utc"] = pd.to_datetime(

        pd.to_numeric(
            result["expiration"],
            errors="coerce"
        ),

        unit="s",

        utc=True,

        errors="coerce"

    )

    result["quote_updated_utc"] = pd.to_datetime(

        result["updated"],

        unit="s",

        utc=True,

        errors="coerce"

    )

    result["quote_updated_et"] = (
        result["quote_updated_utc"]
        .dt.tz_convert("America/New_York")
    )

    result["expiration_et"] = (
        result["expiration_utc"]
        .dt.tz_convert("America/New_York")
    )

    # ------------------------------------------------------
    # Quote age
    # ------------------------------------------------------

    result["snapshot_retrieved_at_utc"] = (
        snapshot_time.isoformat()
    )

    result["quote_age_hours"] = (

        snapshot_time
        - result["quote_updated_utc"]

    ).dt.total_seconds() / 3600

    # ------------------------------------------------------
    # Market moneyness
    # ------------------------------------------------------

    result["strike_spot_ratio"] = (

        result["strike"]
        / result["underlyingPrice"]

    )

    result["log_moneyness"] = np.log(
        result["strike_spot_ratio"]
    )

    # ------------------------------------------------------
    # Recalculate midpoint ourselves
    # ------------------------------------------------------

    valid_bid_ask = (

        result["bid"].notna()

        & result["ask"].notna()

        & (result["bid"] > 0)

        & (result["ask"] > 0)

        & (result["ask"] >= result["bid"])

    )

    result["valid_bid_ask"] = valid_bid_ask

    result["calculated_mid"] = np.where(

        valid_bid_ask,

        (
            result["bid"]
            + result["ask"]
        ) / 2,

        np.nan

    )

    result["absolute_spread"] = (

        result["ask"]
        - result["bid"]

    ).where(valid_bid_ask)

    result["relative_spread_mid"] = (

        result["absolute_spread"]
        / result["calculated_mid"]

    )

    # ------------------------------------------------------
    # Quote timestamp validation
    # ------------------------------------------------------

    result["valid_quote_timestamp"] = (

        result["quote_updated_utc"].notna()

        & result["quote_age_hours"].notna()

        & (result["quote_age_hours"] >= -0.01)

        & (
            result["quote_age_hours"]
            <= MAX_QUOTE_AGE_HOURS
        )

    )

    # ------------------------------------------------------
    # Moneyness and price validation
    # ------------------------------------------------------

    result["valid_underlying"] = (

        result["underlyingPrice"].notna()

        & (result["underlyingPrice"] > 0)

    )

    result["valid_strike"] = (

        result["strike"].notna()

        & (result["strike"] > 0)

    )

    result["near_atm"] = (

        result["log_moneyness"].abs()

        <= MAX_ABSOLUTE_LOG_MONEYNESS

    )

    result["acceptable_spread"] = (

        result["relative_spread_mid"]

        <= MAX_RELATIVE_SPREAD

    )

    # ------------------------------------------------------
    # Final eligibility flag
    # ------------------------------------------------------

    result["eligible_for_iv_analysis"] = (

        result["valid_bid_ask"]

        & result["valid_quote_timestamp"]

        & result["valid_underlying"]

        & result["valid_strike"]

        & result["near_atm"]

        & result["acceptable_spread"]

    )

    return result


# ==========================================================
# 5. DOWNLOAD AND SAVE DATA
# ==========================================================

def download_spx_options():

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

    payload, http_status = request_spx_chain()

    raw = convert_response_to_dataframe(
        payload
    )

    validated = validate_options_data(
        raw,
        snapshot_time
    )

    # Raw record and research-eligible record.
    eligible = validated[
        validated["eligible_for_iv_analysis"]
    ].copy()

    raw_file = (

        RAW_DIR
        / f"marketdata_spx_raw_{snapshot_id}.csv"

    )

    validated_file = (

        PROCESSED_DIR
        / f"marketdata_spx_validated_{snapshot_id}.csv"

    )

    eligible_file = (

        PROCESSED_DIR
        / f"marketdata_spx_iv_ready_{snapshot_id}.csv"

    )

    metadata_file = (

        RAW_DIR
        / f"marketdata_spx_metadata_{snapshot_id}.json"

    )

    raw.to_csv(
        raw_file,
        index=False
    )

    validated.to_csv(
        validated_file,
        index=False
    )

    eligible.to_csv(
        eligible_file,
        index=False
    )

    # ------------------------------------------------------
    # Metadata
    # ------------------------------------------------------

    metadata = {

        "underlying": "SPX",

        "data_provider": "MarketData.app",

        "http_status": http_status,

        "api_status": payload.get("s"),

        "feed_plan": "Free/delayed unless upgraded",

        "snapshot_timestamp_utc":
            snapshot_time.isoformat(),

        "filters": {

            "dte": TARGET_DTE,

            "strikeLimit": STRIKE_LIMIT,

            "range": "all",

            "pm": True,

            "nonstandard": False

        },

        "raw_contract_count": len(raw),

        "eligible_contract_count": len(eligible),

        "expiration_dates": [

            str(date)

            for date in sorted(
                eligible["expiration_et"]
                .dropna()
                .dt.date
                .unique()
            )

        ],

        "median_quote_age_hours": (

            float(
                eligible["quote_age_hours"].median()
            )

            if not eligible.empty else None

        )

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

    # ------------------------------------------------------
    # Print diagnostic summary
    # ------------------------------------------------------

    print("\n" + "=" * 65)

    print("MARKETDATA SPX OPTIONS SUMMARY")

    print("=" * 65)

    print("HTTP status:", http_status)

    print("Underlying: SPX")

    print("Retrieved contracts:", len(raw))

    print("Valid bid/ask:",
          int(validated["valid_bid_ask"].sum()))

    print("Valid quote timestamps:",
          int(validated["valid_quote_timestamp"].sum()))

    print("Near-ATM contracts:",
          int(validated["near_atm"].sum()))

    print("Acceptable spreads:",
          int(validated["acceptable_spread"].sum()))

    print("Eligible IV contracts:", len(eligible))

    if not eligible.empty:

        print("\nContracts by expiration and option type:")

        print(
            eligible.groupby(
                [
                    "expiration_et",
                    "side"
                ]
            ).size()
        )

        print("\nEligible strike range:")

        print(
            eligible.groupby("side")["strike"]
            .agg(["min", "max", "count"])
        )

        print("\nMedian relative spread:")

        print(
            eligible["relative_spread_mid"].median()
        )

        print("\nMedian quote age (hours):")

        print(
            eligible["quote_age_hours"].median()
        )

    else:

        print(
            "\nNo contracts passed all validation criteria."
        )

        print(
            "Inspect the validated CSV before changing filters."
        )

    print("\nSaved raw data:", raw_file)

    print("Saved validated data:", validated_file)

    print("Saved IV-ready data:", eligible_file)

    print("Saved metadata:", metadata_file)

    return raw, validated, eligible


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    download_spx_options()
