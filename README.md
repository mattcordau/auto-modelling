# auto-modelling

A Python library I created a few years ago to *very quickly* run a machine learning model and retrieve all the output you could possibly need. This prevents the need to extract or compute relevant attributes individually using sci-kit learn--it is all here, completely automated, saving a lot of time!

Note Hastie, Tibshirani & Friedman's excellent textbook 'The Elements of Statistical Learning' (2009, 2ed) was the main reference for the theoretical aspects of model-building. 

## Features

- Choose model type (currently, has functionality for penalised linear regression, random forest, and KNN)
- Predicted values, optimal parameters/hyperparameters, test/train MSE/R-Squared, plots, and much more returned using a single line of code!

## Directory Structure

```text
auto-modelling/
├── automodelling/
│   └── __init__.py
│   └── core.py
├── examples/
│   └── usage_example.py
├── requirements.txt
├── README.md
└── setup.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/cordmh/auto-modelling.git
cd auto-modelling
pip install -r requirements.txt
```

Install the package in editable mode:

```bash
pip install -e .
```

You can now install the package as:

```python
from automodelling import AutoModel
```

## Output Format

The run() method returns a pandas series with relevant output depending on the model. For example, if a regression model is chosen, the output includes:

- The optimal linear regression model (elastic net, lasso, ridge, or unpenalised).
- The optimal subset of explanatory variables.
- The optimal transformation of the target variable (if relevant).
- The L1 and/or L2 penalty hyperparameters (if penalised).
- The estimated intercept and slope parameters.
- Predicted values on the test data.
- Diagnostics (e.g. MSE, null MSE, R²) on both the training and test data.
- Plots (residuals vs fitted, response vs explanatory variables, qq plot, no. explanatory variables vs. CV MSE)
- A comparison of the training and test data (incl. Kolgomorov-Smirnov test) to confirm they're identically distributed.

This can *all* be returned in one line if the following inputs are provided: The type of model (e.g. regression), the training and test data frames, the name of the target variable, and the random seed.

## Requirements

    Python 3.10+

    pandas

    scikit-learn

    numpy

    matplotlib

    seaborn

You can install dependencies with:

```python
pip install -r requirements.txt
```

## Usage

Code provided for portfolio/review purposes only.