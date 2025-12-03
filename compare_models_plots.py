"""
Generate comparison plots for CatBoost, LightGBM, and XGBoost models.
Saves PNGs into the `plots/` directory:
- metrics_bar.png
- scatter_predictions.png
- error_histograms.png
- cdf_abs_pct_error.png

Run: python compare_models_plots.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

DATA_PATH = 'cleaned_autocentral_data.csv'
RANDOM_STATE = 42
PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(exist_ok=True)

# Helper
def percent_within(y_true, y_pred, pct=0.1):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred) <= pct * y_true) * 100

# Load data and split
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['price'])
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

preds = {}
metrics = {}

# 1) LightGBM
lgb_model_path = Path('lightgbm_car_price_model.txt')
lgb_enc_path = Path('lightgbm_encoder.pkl')
if lgb_model_path.exists() and lgb_enc_path.exists():
    import lightgbm as lgb
    bst = lgb.Booster(model_file=str(lgb_model_path))
    encoder = joblib.load(str(lgb_enc_path))
    categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()
    X_test_enc = X_test.copy()
    if categorical_features:
        X_test_enc[categorical_features] = encoder.transform(X_test_enc[categorical_features])
    y_pred = bst.predict(X_test_enc, num_iteration=bst.best_iteration)
    preds['LightGBM'] = y_pred
    metrics['LightGBM'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred),
        'pct_within10': percent_within(y_test, y_pred, 0.1),
        'pct_within20': percent_within(y_test, y_pred, 0.2),
    }
else:
    print('LightGBM model or encoder not found; skipping LightGBM.')

# 2) XGBoost (pipeline)
xgb_model_path = Path('xgboost_car_price_model.pkl')
if xgb_model_path.exists():
    xgb_pipe = joblib.load(str(xgb_model_path))
    y_pred = xgb_pipe.predict(X_test)
    preds['XGBoost'] = y_pred
    metrics['XGBoost'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred),
        'pct_within10': percent_within(y_test, y_pred, 0.1),
        'pct_within20': percent_within(y_test, y_pred, 0.2),
    }
else:
    print('XGBoost model not found; skipping XGBoost.')

# 3) CatBoost: retrain quickly (same preprocessing as previously)
try:
    from catboost import CatBoostRegressor
    categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()
    X_train_cb = X_train.copy()
    X_test_cb = X_test.copy()
    for col in categorical_features:
        X_train_cb[col] = X_train_cb[col].fillna('Unknown')
        X_test_cb[col] = X_test_cb[col].fillna('Unknown')
    cb = CatBoostRegressor(
        loss_function='RMSE',
        depth=10,
        learning_rate=0.02,
        n_estimators=1000,
        random_seed=RANDOM_STATE,
        subsample=0.75,
        colsample_bylevel=0.75,
        l2_leaf_reg=2,
        verbose=0
    )
    cb.fit(X_train_cb, y_train, cat_features=categorical_features, eval_set=(X_test_cb, y_test))
    y_pred = cb.predict(X_test_cb)
    preds['CatBoost'] = y_pred
    metrics['CatBoost'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred),
        'pct_within10': percent_within(y_test, y_pred, 0.1),
        'pct_within20': percent_within(y_test, y_pred, 0.2),
    }
except Exception as e:
    print('CatBoost is not available or failed to train:', e)

# If no preds, exit
if not preds:
    print('No model predictions available. Exiting.')
    raise SystemExit(1)

# Convert metrics to DataFrame
metrics_df = pd.DataFrame(metrics).T
metrics_df = metrics_df[['RMSE','MAE','R2','pct_within10','pct_within20']]
metrics_df.to_csv(PLOTS_DIR / 'metrics_summary.csv')

# 1) Bar chart for RMSE / MAE / R2
fig, ax = plt.subplots(1,3, figsize=(15,5))
metrics_df['RMSE'].plot(kind='bar', ax=ax[0], title='RMSE')
metrics_df['MAE'].plot(kind='bar', ax=ax[1], title='MAE')
metrics_df['R2'].plot(kind='bar', ax=ax[2], title='R2')
for a in ax:
    a.set_xlabel('Model')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'metrics_bar.png', dpi=150)
plt.close(fig)

# 2) Scatter true vs predicted (one subplot per model)
n = len(preds)
fig, axes = plt.subplots(1, n, figsize=(6*n,5))
if n==1:
    axes=[axes]
for ax, (name, y_pred) in zip(axes, preds.items()):
    ax.scatter(y_test, y_pred, alpha=0.4, s=10)
    ax.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()], 'r--')
    ax.set_title(name)
    ax.set_xlabel('True price')
    ax.set_ylabel('Predicted price')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'scatter_predictions.png', dpi=150)
plt.close(fig)

# 3) Error histograms
fig, ax = plt.subplots(1,1, figsize=(8,5))
for name, y_pred in preds.items():
    errors = (y_test - y_pred)
    ax.hist(errors, bins=80, alpha=0.5, label=f'{name} (RMSE {np.sqrt(mean_squared_error(y_test, y_pred)):.0f})')
ax.set_title('Prediction errors (true - pred)')
ax.set_xlabel('Error')
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'error_histograms.png', dpi=150)
plt.close(fig)

# 4) CDF of absolute percentage error
fig, ax = plt.subplots(1,1, figsize=(8,5))
for name, y_pred in preds.items():
    abs_pct_err = np.abs((y_test - y_pred) / y_test) * 100
    sorted_err = np.sort(abs_pct_err)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    ax.plot(sorted_err, cdf, label=name)
ax.set_xscale('log')
ax.set_xlabel('Absolute % error (log scale)')
ax.set_ylabel('CDF')
ax.set_title('CDF of absolute percentage error')
ax.grid(True, which='both', ls='--', alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'cdf_abs_pct_error.png', dpi=150)
plt.close(fig)

print('Saved plots to', PLOTS_DIR)
print(metrics_df)
