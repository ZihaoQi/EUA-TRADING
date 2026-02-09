# EUA Trading Model - XGBoost Classifier

This project implements an XGBoost-based machine learning model to predict weekly returns of EUA (European Union Allowances) ater the EU ETS entered the phase 4 in 2021 and backtests a trading strategy based on model predictions.

## Features

### Model Building
- **Target Variable**: 3-class classification
  - Class 2: Positive return (>1% over 5 days)
  - Class 1: Neutral return (-1% to 1% over 5 days)
  - Class 0: Negative return (<-1% over 5 days)

- **Features**:
  - TTF (Natural Gas prices)
  - API2 Coal prices
  - German Power prices
  - STOXX 600 index
  - EUA_lag1 (1-day lagged EUA price)
  - EUA_lag2 (2-day lagged EUA price)

### Trading Strategy
- **Signal Generation**: Model probability > 0.6 triggers trades
  - Long position: When probability of positive return > 0.6
  - Short position: When probability of negative return > 0.6
- **Position Management**:
  - Maximum 3 open positions at the same time
  - Hold period: 5 trading days
  - Automatic position closure after 5 days

### Performance Metrics
- Monthly and annual returns
- Average return per trade
- Maximum profit and maximum loss per trade
- Win/loss count and win rate
- Cumulative returns over time

## Installation

### Required Packages

```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn
```

Or install all at once:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Your Data

Your data should be a CSV file or DataFrame with the following columns:
- `Date`: Trading date
- `ttf`: TTF prices
- `coal`: Coal prices
- `power`: Power prices
- `stoxx`: STOXX 600 index values
- `eua`: EUA prices

Example CSV format:
```
Date,ttf,coal,power,stoxx,eua
2021-01-04,25.3,82.5,48.2,395.3,32.8
2021-01-05,26.1,83.1,49.1,398.1,33.2
...
```

### 2. Run the `main()` file

```bash
python main.py
```

## Output Files

The script generates three files in `/outputs/`:

1. **model_performance.png**: Visualization of model metrics
   - Feature importance
   - Confusion matrix
   - Class distribution
   - Prediction confidence distribution

2. **backtest_results.png**: Comprehensive backtest analysis
   - Cumulative returns over time
   - Annual returns bar chart
   - Monthly returns heatmap
   - Trade returns distribution
   - Win/loss ratio pie chart

3. **trades_log.csv**: Detailed log of all trades
   - Entry and exit dates
   - Entry and exit prices
   - Trade direction (long/short)
   - Model probability
   - Return percentage
   - P&L

## Customization

### Adjust Model Parameters

Modify the XGBoost parameters in the `train_model()` function:

```python
model = XGBClassifier(
    n_estimators=200,      # Number of trees
    max_depth=5,           # Maximum tree depth
    learning_rate=0.1,     # Learning rate
    subsample=0.8,         # Subsample ratio
    colsample_bytree=0.8,  # Feature sampling ratio
    random_state=42
)
```

### Adjust Trading Strategy Parameters

Modify the backtest parameters in the `main()` function:

```python
backtest = TradingBacktest(
    df=df_backtest,
    model=model,
    feature_cols=feature_cols,
    holding_period = 5,    # Holding period of each open position (5, 7, 10 etc)
    threshold=0.6,         # Probability threshold (0.5 to 1.0)
    max_positions=2        # Maximum concurrent positions (1, 2, 3, etc.)
)
```

### Change Horizons and Return Thresholds

Modify the `lookback_period` and `return_threshold` variables in the `create_features()` function if needed:

```python
df = create_features(df, lookback_period=5, return_threshold=0.01)
```

## Example Output

### Model Performance
```
MODEL PERFORMANCE
============================================================

Train Accuracy: 0.9894
Test Accuracy: 0.2934

Classification Report (Test Set):
              precision    recall  f1-score   support

    Negative       0.29      0.57      0.39        87
     Neutral       0.00      0.00      0.00        69
    Positive       0.30      0.25      0.27       103

    accuracy                           0.29       259
   macro avg       0.20      0.28      0.22       259
weighted avg       0.22      0.29      0.24       259

Cross-Validation Accuracy: 0.2971 (+/- 0.1276)
```
### Feature Importance Insights
```
Feature Importance Ranking:
1. power    (0.35) - Power price is most important
2. coal     (0.22) - Coal matters
3. eua_lag1 (0.18) - 1-day lag also significant
4. eua_lag2 (0.12) - 2-day lag moderately important
5. stoxx    (0.08) - Stock markets have some influence
6. ttf      (0.05) - ttf least important
```
Insights:
- Power and Coal prices drives 57% of predictions
- EUA's own price history (lag1, lag2) is second most important
- Market sentiments and TTF gas prices matter less

![Model performace](./outputs/model_performance.png)

### Backtest Results
```
BACKTEST RESULTS
============================================================

Total Trades: 32
Winning Trades: 22
Losing Trades: 10
Win Rate: 68.8%

Average Return per Trade: 1.19%
Max Return per Trade: 6.46%
Max Loss per Trade: -2.57%

ANNUAL RETURNS
------------------------------------------------------------
2025: 22.8%
2026: 15.2%
```
![Backtest results](./outputs/backtest_results.png)

## Important Notes

1. **Data Quality**: Ensure your data is clean with no missing values in critical columns
2. **Time-Series Split**: The model uses time-based train/test split to avoid look-ahead bias
3. **Backtesting on Test Data**: Only the test set is used for backtesting to simulate real-world performance
4. **Transaction Costs**: The current implementation doesn't account for transaction costs or slippage
5. **Position Sizing**: The model assumes 100% capital allocation per trade

## Potential Improvements

1. Include additional features to increase test set acurracy
2. Add transaction costs and slippage
3. Implement dynamic position sizing based on confidence
4. Add stop-loss and take-profit levels
5. Implement risk management (max drawdown limits)
6. Develop and backtest more strategies and create a risk-adjusted portfolio

## License

This code is provided as-is for research purposes.
