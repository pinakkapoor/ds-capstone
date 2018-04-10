"""
03 - Model Training & Evaluation
DS 390 Capstone — Airbnb Price Prediction

comparing linear regression, random forest, and xgboost
"""

import sys
sys.path.insert(0, '..')

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.features import load_and_clean, build_features, get_target
from src.evaluate import evaluate_model, plot_predictions, feature_importance_plot


def main():
    # load data
    df = load_and_clean('data/listings.csv')
    X = build_features(df)
    y = get_target(df)

    feature_names = X.columns.tolist()

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f'train: {len(X_train)}, test: {len(X_test)}')

    results = []

    # 1. linear regression (baseline)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    res = evaluate_model(lr, X_test, y_test, 'Linear Regression')
    results.append(res)

    # 2. ridge regression
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train, y_train)
    res = evaluate_model(ridge, X_test, y_test, 'Ridge Regression')
    results.append(res)

    # 3. random forest
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train, y_train)
    res = evaluate_model(rf, X_test, y_test, 'Random Forest')
    results.append(res)
    feature_importance_plot(rf, feature_names, model_name='Random Forest')

    # 4. xgboost
    xgb = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    res = evaluate_model(xgb, X_test, y_test, 'XGBoost')
    results.append(res)
    feature_importance_plot(xgb, feature_names, model_name='XGBoost')

    # plot best model predictions
    y_pred_xgb = xgb.predict(X_test)
    plot_predictions(y_test, y_pred_xgb, 'XGBoost')

    # cross-validation on best model
    print('\n--- 5-fold CV (XGBoost) ---')
    cv_scores = cross_val_score(xgb, X, y, cv=5, scoring='r2')
    print(f'  CV R² scores: {cv_scores}')
    print(f'  mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')

    # summary table
    print('\n\n=== MODEL COMPARISON ===')
    print(f'{"Model":20s}  {"R²":>8}  {"RMSE":>8}  {"MAE":>8}  {"<25% off":>8}')
    print('-' * 60)
    for r in results:
        print(f'{r["model"]:20s}  {r["r2"]:>8.4f}  ${r["rmse"]:>6.2f}  ${r["mae"]:>6.2f}  {r["pct_within_25"]:>6.1f}%')


if __name__ == '__main__':
    main()
