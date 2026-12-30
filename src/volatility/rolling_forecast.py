
import numpy as np
import pandas as pd

from src.volatility.garch import fit_garch11


# ==================================================
# CONFIGURATION
# ==================================================

TRADING_DAYS = 252

EWMA_LAMBDA = 0.94

INITIAL_WINDOW = 750

ROLLING_WINDOW = 60

REFIT_FREQUENCY = 20


# ==================================================
# 1. EWMA INITIALIZATION
# ==================================================

def initialize_ewma(
    residuals,
    decay=EWMA_LAMBDA,
    initial_window=ROLLING_WINDOW
):
    """
    Use training observations to calculate the
    next-observation EWMA variance forecast.

    All returns are in percentage units.
    """

    residuals = np.asarray(
        residuals,
        dtype=float
    )

    if len(residuals) < initial_window:
        raise ValueError(
            "Insufficient observations for EWMA initialization."
        )

    variance = np.var(
        residuals[:initial_window],
        ddof=1
    )

    for shock in residuals[initial_window:]:

        variance = (
            decay * variance
            + (1 - decay) * shock**2
        )

    return float(variance)


# ==================================================
# 2. GARCH NEXT-OBSERVATION FORECAST
# ==================================================

def initialize_garch_forecast(
    fitted_result,
    parameters
):
    """
    Calculate next-observation GARCH variance
    using the final training observation.
    """

    omega = parameters["omega_pct2"]

    alpha = parameters["alpha"]

    beta = parameters["beta"]

    previous_residual = (
        fitted_result["residual_pct"].iloc[-1]
    )

    previous_variance = (
        fitted_result[
            "conditional_variance_pct2"
        ].iloc[-1]
    )

    next_variance = (
        omega
        + alpha * previous_residual**2
        + beta * previous_variance
    )

    return float(next_variance)


# ==================================================
# 3. ROLLING OUT-OF-SAMPLE FORECASTING
# ==================================================

def forecast_one_asset(
    returns: pd.Series,
    ticker: str,
    estimation_window=INITIAL_WINDOW,
    rolling_window=ROLLING_WINDOW,
    refit_frequency=REFIT_FREQUENCY,
    decay=EWMA_LAMBDA
):
    """
    Generate chronological one-step-ahead
    volatility forecasts.

    Models:
        1. Historical rolling variance
        2. EWMA
        3. GARCH(1,1)

    GARCH parameters are re-estimated every
    refit_frequency trading observations.

    Between parameter refits, conditional
    variance is updated every trading day.

    All three models use the same estimated
    conditional mean during each refit period.
    """

    x = pd.to_numeric(
        returns,
        errors="coerce"
    ).dropna().astype(float)

    if len(x) <= estimation_window:
        raise ValueError(
            "Not enough observations for the "
            "initial training and testing periods."
        )

    if estimation_window < rolling_window:
        raise ValueError(
            "Estimation window must exceed rolling window."
        )

    if refit_frequency < 1:
        raise ValueError(
            "Refit frequency must be positive."
        )

    # GARCH internally uses percentage returns.
    returns_pct = x.to_numpy() * 100

    dates = x.index

    n = len(x)

    forecasts = []

    refit_count = 0

    # --------------------------------------------------
    # Rolling parameter estimation
    # --------------------------------------------------

    for refit_start in range(
        estimation_window,
        n,
        refit_frequency
    ):

        refit_count += 1

        block_end = min(
            refit_start + refit_frequency,
            n
        )

        train_start = (
            refit_start - estimation_window
        )

        # Only observations before the first
        # forecast date are included.
        training_returns = x.iloc[
            train_start:refit_start
        ]

        # --------------------------------------------------
        # Fit GARCH using the training window only
        # --------------------------------------------------

        fitted_result, parameters = fit_garch11(
            training_returns
        )

        omega = parameters["omega_pct2"]

        alpha = parameters["alpha"]

        beta = parameters["beta"]

        mean_pct = parameters["mean_pct"]

        persistence = parameters["persistence"]

        # Shared mean across all three variance models.
        # This makes the residual series consistent.
        train_residuals = (
            returns_pct[train_start:refit_start]
            - mean_pct
        )

        # Include all training residuals in history.
        residual_history = list(
            train_residuals
        )

        # --------------------------------------------------
        # Initialize EWMA
        # --------------------------------------------------

        ewma_variance = initialize_ewma(
            train_residuals,
            decay=decay,
            initial_window=rolling_window
        )

        # --------------------------------------------------
        # Initialize GARCH
        # --------------------------------------------------

        garch_variance = initialize_garch_forecast(
            fitted_result,
            parameters
        )

        if refit_count == 1 or refit_count % 10 == 0:

            print(
                f"{ticker}: GARCH refit "
                f"{refit_count} | "
                f"Forecast date: {dates[refit_start].date()}"
            )

        # --------------------------------------------------
        # Daily forecasting inside this block
        # --------------------------------------------------

        for t in range(
            refit_start,
            block_end
        ):

            # Historical rolling variance.
            previous_residuals = np.asarray(
                residual_history[-rolling_window:]
            )

            rolling_variance = np.var(
                previous_residuals,
                ddof=1
            )

            # Forecasts must be available BEFORE
            # the actual return at date t is observed.
            historical_forecast = max(
                float(rolling_variance),
                1e-10
            )

            ewma_forecast = max(
                float(ewma_variance),
                1e-10
            )

            garch_forecast = max(
                float(garch_variance),
                1e-10
            )

            # Actual return is observed only after
            # generating all three forecasts.
            actual_return = returns_pct[t]

            actual_residual = (
                actual_return - mean_pct
            )

            realized_variance_proxy = (
                actual_residual**2
            )

            # Store predictions and realized outcomes.
            forecasts.append({

                "date": dates[t],

                "ticker": ticker,

                "actual_return_pct": actual_return,

                "estimated_mean_pct": mean_pct,

                "realized_residual_pct":
                    actual_residual,

                "realized_variance_proxy_pct2":
                    realized_variance_proxy,

                "historical_60d_variance_pct2":
                    historical_forecast,

                "ewma_variance_pct2":
                    ewma_forecast,

                "garch_variance_pct2":
                    garch_forecast,

                "garch_alpha": alpha,

                "garch_beta": beta,

                "garch_persistence": persistence,

                "refit_date": dates[refit_start]

            })

            # --------------------------------------------------
            # After observing today's return,
            # update forecasts for tomorrow.
            # --------------------------------------------------

            residual_history.append(
                actual_residual
            )

            # GARCH recursion.
            garch_variance = (
                omega
                + alpha * actual_residual**2
                + beta * garch_forecast
            )

            # EWMA recursion.
            ewma_variance = (
                decay * ewma_forecast
                + (1 - decay) * actual_residual**2
            )

    result = pd.DataFrame(forecasts)

    if result.empty:
        raise RuntimeError(
            f"No forecasts generated for {ticker}."
        )

    if result.isna().any().any():
        raise ValueError(
            f"Missing forecasts generated for {ticker}."
        )

    return result


# ==================================================
# 4. FORECAST EVALUATION METRICS
# ==================================================

def calculate_forecast_metrics(
    forecasts: pd.DataFrame
):
    """
    Evaluate conditional variance forecasts
    against squared return innovations.

    RMSE and MAE are calculated on variance.
    QLIKE is scale-independent.
    """

    realized = forecasts[
        "realized_variance_proxy_pct2"
    ].to_numpy(dtype=float)

    model_columns = {

        "Historical_Rolling_60D":
            "historical_60d_variance_pct2",

        "EWMA":
            "ewma_variance_pct2",

        "GARCH_11":
            "garch_variance_pct2"

    }

    results = []

    for model_name, column in model_columns.items():

        predicted = forecasts[
            column
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(predicted).all()
            or np.any(predicted <= 0)
        ):
            raise ValueError(
                f"Invalid variance forecasts for {model_name}."
            )

        errors = realized - predicted

        rmse = np.sqrt(
            np.mean(errors**2)
        )

        mae = np.mean(
            np.abs(errors)
        )

        # Standard QLIKE form:
        # RV / forecast - log(RV / forecast) - 1
        #
        # Small floor avoids log(0) if a daily
        # realized variance proxy is exactly zero.

        realized_safe = np.maximum(
            realized,
            1e-12
        )

        ratio = realized_safe / predicted

        qlike = np.mean(
            ratio - np.log(ratio) - 1
        )

        results.append({

            "model": model_name,

            "observations": len(realized),

            "RMSE_variance_pct2": rmse,

            "MAE_variance_pct2": mae,

            "QLIKE": qlike

        })

    return pd.DataFrame(results)
