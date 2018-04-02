"""
model evaluation helpers
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(model, X_test, y_test, model_name='model'):
    """
    evaluate a trained model and print metrics
    y values are log-transformed so we need to exp them back
    """
    y_pred = model.predict(X_test)

    # metrics in log space
    rmse_log = np.sqrt(mean_squared_error(y_test, y_pred))

    # metrics in original price space
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)
    r2 = r2_score(y_test_orig, y_pred_orig)

    # what % of predictions are within 25% of actual
    pct_within_25 = np.mean(np.abs(y_pred_orig - y_test_orig) / y_test_orig < 0.25) * 100

    print(f'\n--- {model_name} ---')
    print(f'  R²:               {r2:.4f}')
    print(f'  RMSE:             ${rmse:.2f}')
    print(f'  MAE:              ${mae:.2f}')
    print(f'  RMSE (log):       {rmse_log:.4f}')
    print(f'  within 25%:       {pct_within_25:.1f}% of predictions')

    return {
        'model': model_name,
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'pct_within_25': pct_within_25,
    }


def plot_predictions(y_test, y_pred, model_name='model'):
    """actual vs predicted scatter"""
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test_orig, y_pred_orig, alpha=0.3, s=10, color='#1976d2')
    ax.plot([0, 800], [0, 800], 'r--', linewidth=1)
    ax.set_xlabel('Actual Price ($)')
    ax.set_ylabel('Predicted Price ($)')
    ax.set_title(f'{model_name}: Actual vs Predicted')
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    plt.tight_layout()
    plt.savefig(f'{model_name.lower().replace(" ", "_")}_predictions.png', dpi=150)
    print(f'  saved prediction plot')


def feature_importance_plot(model, feature_names, top_n=20, model_name='model'):
    """plot top N feature importances"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        print(f'  {model_name} has no feature_importances_')
        return

    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_n), importances[indices], color='#1976d2', alpha=0.7)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'{model_name}: Top {top_n} Features')
    plt.tight_layout()
    plt.savefig(f'{model_name.lower().replace(" ", "_")}_features.png', dpi=150)
    print(f'  saved feature importance plot')
