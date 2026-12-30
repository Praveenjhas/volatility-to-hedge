
import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import expit, logit


TRADING_DAYS = 252


# ==================================================
# 1. PARAMETER TRANSFORMATION
# ==================================================

def unpack_parameters(theta):
    """
    Transform unconstrained optimization variables
    into valid GARCH parameters.

    Guarantees:
        omega > 0
        alpha > 0
        beta > 0
        alpha + beta < 0.999

    """

    mu = theta[0]

    omega = np.exp(theta[1])

    # Total GARCH persistence.
    persistence = 0.999 * expit(theta[2])

    # Split persistence between alpha and beta.
    alpha_share = expit(theta[3])

    alpha = persistence * alpha_share

    beta = persistence * (1 - alpha_share)

    return mu, omega, alpha, beta


# ==================================================
# 2. CONDITIONAL VARIANCE RECURSION
# ==================================================

def calculate_conditional_variance(
    residuals,
    omega,
    alpha,
    beta,
    initial_variance
):
    """
    Calculate GARCH(1,1) conditional variance.

    h_t = omega
          + alpha * epsilon_(t-1)^2
          + beta * h_(t-1)

    h[t] is the forecast variance for observation t,
    based on information available before t.
    """

    n = len(residuals)

    variance = np.empty(n, dtype=float)

    variance[0] = initial_variance

    for t in range(1, n):

        variance[t] = (
            omega
            + alpha * residuals[t - 1] ** 2
            + beta * variance[t - 1]
        )

    return variance


# ==================================================
# 3. GAUSSIAN NEGATIVE LOG LIKELIHOOD
# ==================================================

def negative_log_likelihood(
    theta,
    returns
):
    """
    Gaussian conditional negative log likelihood.

    Returns are expressed in percentage units
    internally for better numerical scaling.
    """

    mu, omega, alpha, beta = unpack_parameters(theta)

    residuals = returns - mu

    # Initialize using the first 75 squared residuals.
    initial_size = min(75, len(residuals))

    initial_variance = np.mean(
        residuals[:initial_size] ** 2
    )

    initial_variance = max(
        initial_variance,
        1e-8
    )

    variance = calculate_conditional_variance(
        residuals,
        omega,
        alpha,
        beta,
        initial_variance
    )

    if (
        not np.all(np.isfinite(variance))
        or np.any(variance <= 0)
    ):
        return 1e100

    # Gaussian negative log likelihood.
    nll = 0.5 * np.sum(
        np.log(2 * np.pi)
        + np.log(variance)
        + residuals ** 2 / variance
    )

    if not np.isfinite(nll):
        return 1e100

    return float(nll)


# ==================================================
# 4. FIT GARCH(1,1) USING MLE
# ==================================================

def fit_garch11(
    returns: pd.Series
):
    """
    Estimate a Gaussian GARCH(1,1) model
    using maximum likelihood estimation.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns in decimal units.

    Returns
    -------
    result : pd.DataFrame
        Conditional variance and volatility estimates.

    parameters : dict
        Estimated GARCH parameters and forecasts.
    """

    if not isinstance(returns, pd.Series):
        raise TypeError(
            "Returns must be a pandas Series."
        )

    x = pd.to_numeric(
        returns,
        errors="coerce"
    ).dropna().astype(float)

    if len(x) < 200:
        raise ValueError(
            "At least 200 observations are required."
        )

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(
            "Returns contain non-finite observations."
        )

    # Rescale decimal returns into percentage units.
    # Example: 0.01 becomes 1.0.
    x_pct = x.to_numpy() * 100

    sample_mean = np.mean(x_pct)

    sample_variance = np.var(
        x_pct,
        ddof=1
    )

    # Initial parameter values.
    persistence_0 = 0.95

    alpha_0 = 0.05
    beta_0 = 0.90

    alpha_share_0 = (
        alpha_0 / (alpha_0 + beta_0)
    )

    omega_0 = max(
        sample_variance * (1 - persistence_0),
        1e-6
    )

    theta_0 = np.array([

        sample_mean,

        np.log(omega_0),

        logit(persistence_0 / 0.999),

        logit(alpha_share_0)

    ])

    # Parameter bounds after transformation.
    bounds = [

        (-100, 100),

        (-30, 20),

        (-10, 10),

        (-10, 10)

    ]

    # Maximum likelihood estimation.
    optimization = minimize(

        fun=negative_log_likelihood,

        x0=theta_0,

        args=(x_pct,),

        method="L-BFGS-B",

        bounds=bounds,

        options={
            "maxiter": 5000,
            "ftol": 1e-12,
            "maxls": 50
        }

    )

    if not optimization.success:

        raise RuntimeError(
            "GARCH optimization failed: "
            + optimization.message
        )

    mu, omega, alpha, beta = (
        unpack_parameters(optimization.x)
    )

    persistence = alpha + beta

    # Final residual series.
    residuals = x_pct - mu

    # Initialize conditional variance.
    initial_size = min(75, len(residuals))

    initial_variance = max(
        np.mean(residuals[:initial_size] ** 2),
        1e-8
    )

    # Calculate filtered conditional variance.
    variance = calculate_conditional_variance(
        residuals,
        omega,
        alpha,
        beta,
        initial_variance
    )

    # One-step-ahead variance forecast.
    next_variance = (

        omega
        + alpha * residuals[-1] ** 2
        + beta * variance[-1]

    )

    next_daily_volatility = np.sqrt(
        next_variance
    )

    next_annualized_volatility = (
        next_daily_volatility
        * np.sqrt(TRADING_DAYS)
    )

    # Long-run variance, when stationary.
    long_run_variance = (
        omega / (1 - persistence)
    )

    long_run_annualized_volatility = (
        np.sqrt(long_run_variance)
        * np.sqrt(TRADING_DAYS)
    )

    # Approximate half-life of volatility persistence.
    half_life = (
        np.log(0.5) / np.log(persistence)
    )

    # Conditional variance is in percentage-squared units.
    result = pd.DataFrame(

        {

            "return_pct": x_pct,

            "residual_pct": residuals,

            "conditional_variance_pct2": variance,

            "daily_volatility_pct": np.sqrt(variance),

            "annualized_volatility_pct": (
                np.sqrt(variance)
                * np.sqrt(TRADING_DAYS)
            )

        },

        index=x.index

    )

    parameters = {

        "mean_pct": mu,

        "omega_pct2": omega,

        "alpha": alpha,

        "beta": beta,

        "persistence": persistence,

        "half_life_days": half_life,

        "long_run_annualized_volatility_pct":
            long_run_annualized_volatility,

        "next_observation_annualized_volatility_pct":
            next_annualized_volatility,

        "negative_log_likelihood":
            optimization.fun,

        "aic":
            2 * 4 + 2 * optimization.fun,

        "bic":
            4 * np.log(len(x_pct))
            + 2 * optimization.fun

    }

    return result, parameters
