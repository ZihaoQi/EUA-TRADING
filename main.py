from features.features import *
from features.data_loader import load_data
from models.xgb import *
from backtest.backtester import *
from pathlib import Path

def main():
    print("="*60)
    print("EUA TRADING MODEL - XGBoost Classifier")
    print("="*60)
    
    # 1. Load or generate data
    print("\n1. Loading data...")

    df = load_data()

    print(f"   Data shape: {df.shape}")
    print(f"   Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    # 2. Create features
    print("\n2. Creating features...")
    df = create_features(df, lookback_period=5, return_threshold=0.01)
    print(f"   Features created. Shape after feature engineering: {df.shape}")
    
    # 3. Prepare train/test split
    print("\n3. Preparing train/test split...")
    # feature_cols = ['ttf_return', 'coal_return', 'power_return', 'stoxx_return', 'eua_return', 'clean_spark', 'clean_dark', 'eua_rv']
    feature_cols = ['ttf', 'coal', 'power', 'stoxx', 'eua_lag1', 'eua_lag2']
    X = df[feature_cols]
    y = df['target']
    
    # Use time-based split (80% train, 20% test)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"   Training set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    
    # 4. Train model
    print("\n4. Training model...")
    model, y_pred_test, y_proba_test = train_model(X_train, y_train, X_test, y_test)
    
    # 5. Visualize model performance
    print("\n5. Creating model performance visualizations...")
    visualize_model_performance(model, X_train, y_train, y_test, y_pred_test, feature_cols)
    
    # 6. Run backtest
    print("\n6. Running backtest...")
    # Use only test data for backtesting to avoid look-ahead bias
    df_backtest = df.iloc[split_idx:].reset_index(drop=True)
    
    backtest = TradingBacktest(
        df=df_backtest,
        model=model,
        feature_cols=feature_cols,
        holding_period = 5,
        threshold=0.6,
        max_positions=3
    )
    
    trades = backtest.run_backtest()
    
    # 7. Calculate and visualize backtest results
    print("\n7. Calculating backtest performance...")
    results = backtest.calculate_performance()
    
    if results:
        print("\n8. Creating backtest visualizations...")
        visualize_backtest_results(results)
        
        # Save trades to CSV
        out_dir = Path.cwd() / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        results['trades_df'].to_csv(out_dir / 'trades_log.csv', index=False)
        print("\n✓ Trades log saved to CSV")
    
    print("\n" + "="*60)
    print("EXECUTION COMPLETE")
    print("="*60)
    print("\nOutput files generated:")
    print("  - model_performance.png")
    print("  - backtest_results.png")
    print("  - trades_log.csv")
    print("\n")

if __name__ == "__main__":
    main()
