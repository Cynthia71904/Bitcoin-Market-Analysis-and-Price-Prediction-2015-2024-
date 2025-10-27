# Bitcoin-Market-Analysis-and-Price-Prediction-2015-2024-

# Overview

This project analyzes Bitcoin's monthly market data from 2015 to 2024, including K-line charts, moving averages, and volatility indicators. K-Means clustering is applied to identify distinct market regimes, and LSTM neural networks are used to predict future Bitcoin prices. 

# Key Features

Monthly K-line charts for price trends.

Moving averages to highlight market momentum.

Volatility analysis to detect abnormal price fluctuations.

K-Means clustering to categorize historical market phases.

LSTM model to forecast Bitcoin prices based on historical data.

Evaluation metrics include mean squared error (MSE) and mean absolute error (MAE) on training and testing sets.

# Dependencies

Python 3.8 or higher

pandas

numpy

matplotlib

seaborn

scikit-learn

tensorflow / keras

# Usage

Install required packages using pip.

Load Bitcoin historical data (CSV format) and adjust file paths in the script.

Run the main script `BTCpredi.py`

Outputs include candlestick and moving average charts, volatility scatter plots, clustered market regime analysis, and LSTM price prediction plots with evaluation metrics.

# License

MIT License
