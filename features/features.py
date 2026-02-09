# FEATURE ENGINEERING

import numpy as np

def create_features(df, lookback_period=1, return_threshold=0.005):
    """
    Create features and target variable(s)
    """
    df = df.copy()
    
    # Create lagged features
    df['eua_lag1'] = df['eua'].shift(1)
    df['eua_lag2'] = df['eua'].shift(2)
    df['eua_lag5'] = df['eua'].shift(5)

    # Monthly realized vol (annualized)
    df['eua_rv'] = np.log(df['eua']).diff().rolling(21).std()

    # Calculate 5-day forward return
    df['eua_future'] = df['eua'].shift(-lookback_period)
    df['eua_future_return'] = ((df['eua_future'] - df['eua']) / df['eua'])

    # Past returns
    df['ttf_return'] = (df['ttf'].shift(lookback_period) - df['ttf']) / df['ttf']
    df['power_return'] = (df['power'].shift(lookback_period) - df['power']) / df['power']
    df['coal_return'] = (df['coal'].shift(lookback_period) - df['coal']) / df['coal']
    df['stoxx_return'] = (df['stoxx'].shift(lookback_period) - df['stoxx']) / df['stoxx']
    df['eua_return'] = (df['eua'].shift(lookback_period) - df['eua']) / df['eua']

    df['clean_spark'] = df['power'] - df['ttf']
    df['clean_dark'] = df['power'] - df['coal']
    
    # Create target variable based on return thresholds
    df['target'] = 1  # Default: neutral
    df.loc[df['eua_future_return'] > return_threshold, 'target'] = 2   # Positive
    df.loc[df['eua_future_return'] < -return_threshold, 'target'] = 0  # Negative
    
    # Drop rows with NaN values
    df = df.dropna()
    
    return df