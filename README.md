# Volatility-to-Hedge

**Equity Volatility Modelling, Options Pricing and Delta-Hedging Analytics**

A quantitative finance project focused on analysing equity return dynamics, forecasting conditional volatility, pricing options using the Black–Scholes framework, and evaluating delta-hedging strategies using market options data.

## Overview

This project combines statistical time-series modelling and derivatives analytics to study equity market volatility and its impact on options valuation and hedging performance.

It covers:

- Statistical analysis of equity returns, including fat tails, autocorrelation and volatility clustering.
- Volatility forecasting using EWMA and GARCH(1,1).
- Rolling out-of-sample forecast evaluation using RMSE, MAE and QLIKE.
- Rolling correlations and dynamic dependence between equity assets.
- Black–Scholes option pricing and implied volatility estimation.
- Option Greeks and scenario-based risk analysis.
- Delta-hedging simulations with different rebalancing frequencies.

## Project Structure

```text
volatility-to-hedge/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── options/
│
├── notebooks/
│
├── reports/
│   └── figures/
│
├── scripts/
│   ├── run_ewma.py
│   ├── run_garch.py
│   ├── run_volatility_backtest.py
│   ├── run_spx_implied_volatility.py
│   ├── run_spx_greeks.py
│   ├── run_spx_scenarios.py
│   ├── run_spx_delta_hedging.py
│   └── analyze_spx_volatility_surface.py
│
├── src/
│   ├── data/
│   ├── derivatives/
│   ├── hedging/
│   ├── risk/
│   ├── statistics/
│   ├── visualization/
│   └── volatility/
│
├── tests/
│
├── requirements.txt
└── README.md
```

## Methodology

### 1. Equity Return Analysis

- Calculate daily logarithmic returns.
- Examine return distributions and fat tails.
- Analyse serial correlation and volatility clustering.
- Perform statistical diagnostics, including Jarque–Bera, Ljung–Box and ARCH-LM tests.
- Examine rolling correlations across selected equity assets and ETFs.

### 2. Volatility Modelling

Implement two conditional volatility models:

**EWMA (Exponentially Weighted Moving Average)**

**GARCH(1,1)**

Compare volatility forecasts using rolling out-of-sample evaluation and the following metrics:

- RMSE
- MAE
- QLIKE

### 3. Options Pricing and Implied Volatility

Develop a Black–Scholes pricing framework for European call and put options.

The framework includes:

- Option valuation.
- Numerical implied volatility estimation.
- Put-call parity analysis.
- Implied carry estimation.
- Volatility smile and term-structure analysis.

### 4. Greeks and Scenario Analysis

Calculate option sensitivities:

- Delta
- Gamma
- Vega
- Theta
- Rho

Study the impact of underlying equity-price movements and volatility shocks on option valuations through scenario analysis.

### 5. Delta Hedging

Implement a delta-hedging framework to study the performance of dynamic hedging strategies under different rebalancing frequencies:

- Daily rebalancing.
- Weekly rebalancing.
- Fortnightly rebalancing.

Analyse hedging P&L and compare the effects of different rebalancing policies.

## Selected Visualisations

### Volatility Forecasting

![NVDA EWMA volatility](reports/figures/NVDA_ewma_volatility.png)

![NVDA GARCH volatility](reports/figures/NVDA_garch_volatility.png)

### Out-of-Sample Forecast Comparison

![NVDA volatility forecast comparison](reports/figures/NVDA_oos_volatility_comparison.png)

### SPX Implied Volatility Analysis

![SPX implied volatility smile](data/processed/options/plots/spx_iv_smile_by_strike.png)

![SPX ATM IV term structure](data/processed/options/plots/spx_atm_iv_term_structure.png)

## Technology Stack

- **Language:** Python
- **Numerical Computing:** NumPy, Pandas, SciPy
- **Statistical Modelling:** ARCH/GARCH, Statsmodels
- **Visualisation:** Matplotlib
- **Testing:** Pytest
- **Market Data:** Yahoo Finance, MarketData API
- **Version Control:** Git and GitHub

## Installation

Clone the repository:

```bash
git clone https://github.com/Praveenjhas/volatility-to-hedge.git
cd volatility-to-hedge
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Execute the analysis scripts from the project root:

```bash
python -m scripts.run_ewma
python -m scripts.run_garch
python -m scripts.run_volatility_backtest
```

Run the options analytics:

```bash
python -m scripts.run_spx_implied_volatility
python -m scripts.run_spx_greeks
python -m scripts.run_spx_scenarios
python -m scripts.run_spx_delta_hedging
```

Run the tests:

```bash
pytest -v
```

Some data acquisition workflows require API credentials. Configure them locally using a `.env` file.
