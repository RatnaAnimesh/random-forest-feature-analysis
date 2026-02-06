# Random Forest Feature Analysis for Stock Price Movement

## Overview

This project is a deep dive into feature engineering and importance analysis for predicting stock price movements. It uses a Random Forest model to evaluate the predictive power of a wide range of features, from simple moving averages to more complex, novel indicators. The analysis is performed on a variety of Indian stocks, and the features are orthogonalized using Principal Component Analysis (PCA) to handle multicollinearity. The goal is to identify which features are most important in predicting whether a stock's price will hit a profit-take or stop-loss barrier within a given time horizon.

## Table of Contents
- [Random Forest Feature Analysis for Stock Price Movement](#random-forest-feature-analysis-for-stock-price-movement)
  - [Overview](#overview)
  - [Table of Contents](#table-of-contents)
  - [Installation](#installation)
  - [Workflow](#workflow)
  - [Feature Engineering](#feature-engineering)
    - [Standard Features](#standard-features)
    - [Novel Features (First Set)](#novel-features-first-set)
    - [Novel Features (Second Set)](#novel-features-second-set)
  - [Mathematical Concepts](#mathematical-concepts)
    - [Principal Component Analysis (PCA)](#principal-component-analysis-pca)
    - [Random Forest](#random-forest)
    - [Gini Impurity](#gini-impurity)
    - [Permutation Feature Importance](#permutation-feature-importance)
    - [Feature Orthogonalization](#feature-orthogonalization)
  - [Code Structure](#code-structure)
  - [How to Run](#how-to-run)

## Installation

To run this project, you need to have Python 3 installed. You can install the required libraries using pip:

```bash
pip install -r requirements.txt
```

## Workflow

The `main.py` script orchestrates the entire workflow, which can be summarized as follows:

1.  **Data Fetching**: For a given stock ticker, historical OHLCV (Open, High, Low, Close, Volume) data is fetched from Yahoo Finance.
2.  **Feature Engineering**: A large set of features is engineered from the OHLCV data. This is the core of the project and is detailed in the [Feature Engineering](#feature-engineering) section.
3.  **Feature Orthogonalization**: The engineered features are orthogonalized using PCA. This is done to reduce multicollinearity between features, which can improve the performance and interpretability of the model.
4.  **Label Generation**: The target variable is created using the Triple-Barrier Method. This method labels each point in time as either a "profit-take" (1), "stop-loss" (-1), or "time-out" (0).
5.  **Feature Importance Analysis**: A Random Forest model is trained on the orthogonalized features and the generated labels. The importance of each feature is then calculated using permutation importance, which is a robust method for assessing feature importance.
6.  **Simulation and Aggregation**: The above steps are run in a simulation for multiple stocks and time periods. The feature importances from all simulations are then aggregated to get a final, robust measure of each feature's predictive power.
7.  **Visualization**: The results are visualized using plotly, showing the top features and their importance distributions.

## Feature Engineering

This project engineers a wide variety of features. They are broken down into three categories: standard features, and two sets of more novel, experimental features.

### Standard Features

These are well-known features commonly used in quantitative finance.

*   **Simple Moving Averages (SMA)**: The average price over a specified period. It helps to smooth out price data to identify the trend direction.
    $$
    	ext{SMA}_k = \frac{1}{k} \sum_{i=0}^{k-1} P_{n-i}
    $$
*   **Exponential Moving Averages (EMA)**: A type of moving average that places a greater weight and significance on the most recent data points.
    $$
    	ext{EMA}_t = (P_t 	imes \alpha) + (	ext{EMA}_{t-1} 	imes (1 - \alpha))
    $$
    where $\alpha = \frac{2}{k+1}$
*   **Rolling Standard Deviation**: Measures the volatility of the price over a rolling window.
*   **Lagged Returns**: The percentage change in price over a specified number of preceding periods.
*   **On-Balance Volume (OBV)**: A momentum indicator that uses volume flow to predict changes in stock price.
*   **Volume-Weighted Average Price (VWAP)**: The average price of a stock over a specific time period, weighted by volume.
*   **Rate of Change (ROC)**: The percentage change in price between the current price and the price a certain number of periods ago.
*   **Average True Range (ATR)**: A measure of market volatility.

### Novel Features (First Set)

These features are more complex and are designed to capture more nuanced market dynamics.

*   **Shock to Vol**: Measures the magnitude of the most recent return relative to the rolling volatility. It can indicate a sudden price shock.
*   **Volatility-Concentration Expansion Index (VCEI)**: The ratio of short-term volatility to long-term volatility. It can signal a regime change in volatility.
*   **Direction Change Duration**: The number of days since the price has moved by a certain percentage threshold. It can indicate how long the price has been "stuck" in a range.
*   **Volume-Price Conviction**: The product of returns and a volume ratio. It aims to measure the conviction behind a price move.
*   **Rolling Correlation with Market**: The rolling correlation between the stock's returns and the market's returns (e.g., Nifty 50).
*   **Volatility-Adjusted Time Series Slope (VATS)**: The slope of a linear regression of prices over a rolling window, adjusted for volatility.
*   **Liquidity Shock Indicator**: Measures how much the current volume deviates from the median volume over a rolling window.
*   **Entropy of Returns**: Measures the randomness or unpredictability of returns over a rolling window.
*   **Tail Risk Skew**: A measure of the skewness of the returns distribution, focusing on the tails.
*   **Momentum Reversal Intensity**: Captures the intensity of a reversal after a trend, adjusted for volatility.

### Novel Features (Second Set)

These are even more experimental features.

*   **Information Asymmetry Proxy**: Attempts to proxy for information asymmetry by looking at the relationship between returns and volume.
*   **Volatility Skew Change**: The change in the skewness of the returns distribution over a rolling window.
*   **Price-Volume Divergence**: A simple indicator that is positive if price and volume are trending in the same direction, and negative otherwise.
*   **Autocorrelation of Absolute Returns**: The autocorrelation of the absolute values of returns. This is a measure of volatility clustering.
*   **Hurst Exponent Proxy**: A proxy for the Hurst Exponent, which is a measure of long-term memory in a time series.

## Mathematical Concepts

### Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique used to transform a large set of correlated variables into a smaller set of uncorrelated variables called principal components. The first principal component accounts for the largest possible variance in the data, and each subsequent component accounts for the largest possible variance under the constraint that it is orthogonal to the preceding components.

### Random Forest

A Random Forest is an ensemble learning method that operates by constructing a multitude of decision trees at training time and outputting the class that is the mode of the classes (classification) or mean prediction (regression) of the individual trees. It is a form of bagging, but with an added layer of randomness: when splitting a node, it considers only a random subset of the features.

### Gini Impurity

Gini impurity is a measure of how often a randomly chosen element from the set would be incorrectly labeled if it was randomly labeled according to the distribution of labels in the subset. The Gini impurity of a set of items with $J$ classes is:

$$
G = \sum_{i=1}^{J} p_i (1 - p_i) = 1 - \sum_{i=1}^{J} p_i^2
$$

where $p_i$ is the fraction of items labeled with class $i$ in the set. A Gini score of 0 represents a pure split (all items belong to the same class), while a Gini score of 0.5 represents a completely impure split.

### Permutation Feature Importance

Permutation feature importance is a technique for calculating the importance of a feature by measuring the decrease in a model's score when the feature's values are randomly shuffled. This method is model-agnostic and can be more reliable than feature importances derived from tree-based models, especially when features are correlated.

### Feature Orthogonalization

Feature orthogonalization is the process of transforming a set of correlated features into a set of uncorrelated (orthogonal) features. This is important because multicollinearity (high correlation between features) can make the results of a feature importance analysis unreliable. In this project, PCA is used for orthogonalization.

## Code Structure

*   `main.py`: The main script that runs the simulation.
*   `feature_engineering.py`: Contains all the functions for creating features.
*   `rf_feature_analysis.py`: Handles data fetching, label generation, and the Random Forest analysis.
*   `data_visualization.py`: Contains functions for plotting the results.
*   `pca_analysis.py`: Contains the logic for interpreting the PCA results.
*   `orthogonalization.py`: Implements feature orthogonalization using PCA.
*   `requirements.txt`: A list of the required Python libraries.

## How to Run

To run the analysis, simply execute the `main.py` script:

```bash
python main.py
```

This will run the full simulation, which may take some time. The results, including plots of the most important features, will be printed to the console and displayed in your browser.
