import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def train_model(X_train, y_train, X_test, y_test):
    """
    Train XGBoost classifier and evaluate performance
    """
    # Initialize XGBoost Classifier
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    # Train the model
    print("Training XGBoost model...")
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Get probability predictions
    y_proba_train = model.predict_proba(X_train)
    y_proba_test = model.predict_proba(X_test)
    
    # Print performance metrics
    print("\n" + "="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    print(f"\nTrain Accuracy: {accuracy_score(y_train, y_pred_train):.4f}")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_pred_test, 
                                target_names=['Negative', 'Neutral', 'Positive']))
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\nCross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model, y_pred_test, y_proba_test

def visualize_model_performance(model, X_train, y_train, y_test, y_pred_test, feature_names):
    """
    Create visualizations for model performance
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Feature Importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    axes[0, 0].barh(feature_importance['feature'], feature_importance['importance'])
    axes[0, 0].set_xlabel('Importance')
    axes[0, 0].set_title('Feature Importance', fontsize=14, fontweight='bold')
    axes[0, 0].invert_yaxis()
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                xticklabels=['Negative', 'Neutral', 'Positive'],
                yticklabels=['Negative', 'Neutral', 'Positive'])
    axes[0, 1].set_title('Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('True Label')
    axes[0, 1].set_xlabel('Predicted Label')
    
    # 3. Class Distribution
    train_dist = pd.Series(y_train).value_counts().sort_index()
    test_dist = pd.Series(y_test).value_counts().sort_index()
    
    x = np.arange(len(train_dist))
    width = 0.35
    axes[1, 0].bar(x - width/2, train_dist.values, width, label='Train', alpha=0.8)
    axes[1, 0].bar(x + width/2, test_dist.values, width, label='Test', alpha=0.8)
    axes[1, 0].set_xlabel('Class')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Class Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(['Negative (0)', 'Neutral (1)', 'Positive (2)'])
    axes[1, 0].legend()
    
    # 4. Prediction Confidence Distribution
    y_proba_test = model.predict_proba(X_train.iloc[:len(y_test)])
    max_proba = np.max(y_proba_test, axis=1)
    axes[1, 1].hist(max_proba, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(x=0.6, color='r', linestyle='--', linewidth=2, label='Trading Threshold (0.6)')
    axes[1, 1].set_xlabel('Maximum Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    
    out_dir = Path.cwd() / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_dir / 'model_performance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Model performance visualization saved")
    
    return fig