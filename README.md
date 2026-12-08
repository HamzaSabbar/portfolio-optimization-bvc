# BVC Portfolio Optimization

An academic decision-support application for the Casablanca Stock Exchange, combining machine learning, constrained portfolio allocation and scenario simulation.

[Documentation détaillée en français](README.fr.md)

## Business problem

How can an analyst turn historical equity prices into a transparent allocation that reflects a budget and a risk profile? The application separates data quality, scoring, optimization and simulation so that each stage can be inspected.

## Pipeline

```mermaid
flowchart LR
    A[Historical prices] --> B[Data cleaning]
    B --> C[Financial features]
    C --> D[Logistic regression scoring]
    D --> E[Constrained allocation]
    E --> F[Historical bootstrap simulation]
    F --> G[Streamlit dashboard]
```

**Stack:** Python, pandas, NumPy, scikit-learn, SciPy, Streamlit, Plotly, pytest.

### Implemented
- Collection and validation of price histories, daily returns and financial features.
- Chronological train/test split, logistic regression and evaluation metrics.
- Risk-aware allocation under constraints and historical bootstrap Monte Carlo simulation.
- Interactive scores, allocations and diagnostics; unit tests for core stages.

![Allocation interface](data/outputs/streamlit_review_allocation_tab.png)

## Reproduce locally

```bash
python -m venv .venv
# Activate the virtual environment for your OS.
python -m pip install -r requirements.txt
python scripts/validate_raw_data.py
python scripts/run_pipeline.py
streamlit run app/streamlit_app.py
```

For refreshed raw prices, consult the [detailed documentation](README.fr.md); the checked-in data are historical. Run the tests with `python -m pytest`.

## Project layout

| Path | Purpose |
|---|---|
| `src/` | Collection, cleaning, features, scoring, allocation and simulation |
| `scripts/` | Pipeline and data validation |
| `app/` | Streamlit dashboard and data preview |
| `config/` | Ticker universe |
| `data/` | Historical inputs and generated results |
| `tests/` | Unit tests |

## Limitations

The model relies on historical market data. Backtesting in this version remains incomplete; transaction costs, taxes and liquidity assumptions are not fully represented. This is an educational project, not financial advice, and simulated outcomes are not forecasts.
