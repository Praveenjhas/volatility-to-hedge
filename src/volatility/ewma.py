import numpy as np
import pandas as pd


TRADING_DAYS = 252


def calculate_ewma_variance(
    returns: pd.Series,
    decay: float = 0.94,
    initial_window: int = 60
) -> pd.DataFrame:
    """
    Calculate one-step-ahead EWMA variance forecasts.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns stored as decimals.

    decay : float
        EWMA decay parameter lambda, between 0 and 1.

    initial_window : int
        Number of initial observations used to estimate
        the initial mean and variance.

    Returns
    -------
    pd.DataFrame
        Returns, residuals, forecast variance,
        daily volatility and annualized volatility.

    Timing convention
    -----------------
    The forecast variance at date t uses information
    available strictly before date t.

    The first initial_window observations are used
    to initialize the model.
    """

    # 1. Validate decay parameter.

    if not 0 < decay < 1:
        raise ValueError(
            "Decay parameter must be between 0 and 1."
        )

    # 2. Validate initial window.

    if initial_window < 2:
        raise ValueError(
            "Initial window must be at least 2."
        )

    # 3. Validate the input data.

    if not isinstance(returns, pd.Series):
        raise TypeError(
            "Returns must be a pandas Series."
        )

    x = pd.to_numeric(
        returns,
        errors="coerce"
    ).dropna().astype(float)

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(
            "Returns contain non-finite values."
        )

    if len(x) <= initial_window:
        raise ValueError(
            "Not enough observations for initial window."
        )

    # 4. Estimate a constant mean using only
    #    the initial estimation window.

    estimated_mean = x.iloc[:initial_window].mean()

    # Residuals after removing the initial-window mean.
    residuals = x - estimated_mean

    # 5. Initialize variance using the first
    #    initial_window observations.

    initial_variance = residuals.iloc[
        :initial_window
    ].var(ddof=1)

    if not np.isfinite(initial_variance):
        raise ValueError(
            "Invalid initial variance."
        )

    if initial_variance <= 0:
        raise ValueError(
            "Initial variance must be positive."
        )

    # 6. Allocate forecast array.

    forecast_variance = np.full(
        len(x),
        np.nan,
        dtype=float
    )

    # First forecast: forecast variance for the
    # observation immediately after initialization.

    forecast_variance[initial_window] = (
        initial_variance
    )

    # 7. EWMA recursive update.

    for t in range(
        initial_window + 1,
        len(x)
    ):

        previous_variance = forecast_variance[t - 1]

        previous_squared_shock = (
            residuals.iloc[t - 1] ** 2
        )

        forecast_variance[t] = (
            decay * previous_variance
            +
            (1 - decay) * previous_squared_shock
        )

    # 8. Convert variance into volatility.

    daily_volatility = np.sqrt(
        forecast_variance
    )

    annualized_volatility = (
        daily_volatility * np.sqrt(TRADING_DAYS)
    )

    # 9. Construct output.

    result = pd.DataFrame(
        {
            "return": x,

            "estimated_mean": estimated_mean,

            "residual": residuals,

            "ewma_variance_forecast":
                forecast_variance,

            "ewma_daily_volatility":
                daily_volatility,

            "ewma_annualized_volatility":
                annualized_volatility
        },
        index=x.index
    )

    return result


def forecast_next_variance(
    result: pd.DataFrame,
    decay: float
) -> float:
    """
    Forecast variance for the next observation
    after the final observed return.
    """

    valid_variance = result[
        "ewma_variance_forecast"
    ].dropna()

    if valid_variance.empty:
        raise ValueError(
            "No valid EWMA forecasts available."
        )

    last_variance = valid_variance.iloc[-1]

    last_residual = result["residual"].iloc[-1]

    next_variance = (
        decay * last_variance
        +
        (1 - decay) * last_residual**2
    )

    return float(next_variance)
