# Diabetes Regression Analysis Dashboard

A professional Streamlit dashboard showcasing Linear Regression analysis with regularization (Ridge and Lasso) on the diabetes dataset.

## Features

- **Dataset Overview**: View dataset statistics, preview data, and understand the structure
- **Exploratory Data Analysis**: Comprehensive visualizations including distributions, correlations, and normality tests
- **Model Results**: Detailed performance metrics and visualizations for each model
- **Model Comparison**: Side-by-side comparison of all three regression models

## Installation

```bash
pip install -r requirements.txt
```

## Running the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your default web browser at `http://localhost:8501`

## Models Included

1. **Linear Regression**: Standard linear regression model
2. **Ridge Regression**: Linear regression with L2 regularization (alpha=1.0)
3. **Lasso Regression**: Linear regression with L1 regularization (alpha=0.01)

## Metrics Displayed

- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score

## Dataset

The dashboard uses the diabetes dataset from sklearn, which contains 442 samples with 10 baseline variables for diabetes prediction.
