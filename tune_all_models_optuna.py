"""
Hyperparameter tuning for CatBoost, LightGBM, and XGBoost using Optuna.
Tunes each model to minimize RMSE on validation set, saves best models and plots.

Features:
- Optuna study for each model (50 trials per model)
- Tuning history plots
- Test set evaluation with extended metrics
- Feature importance plots
- Residuals vs predictions plots
- Comparison plots (metrics, error distributions, CDFs)

Run: python tune_all_models_optuna.py
"""

import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from optuna.pruners import MedianPruner
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = 'cleaned_autocentral_data.csv'
RANDOM_STATE = 42
PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path('tuned_models')
MODELS_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['price'])
y = df['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Further split train into train/val for tuning
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=RANDOM_STATE
)

categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()
numeric_features = X.select_dtypes(exclude=['object','category']).columns.tolist()

print(f"Train: {X_tr.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Categorical: {categorical_features}, Numeric: {numeric_features}")

# Preprocess categorical
def preprocess_cat(X_tr, X_va, X_te, cat_cols):
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    X_te = X_te.copy()
    for col in cat_cols:
        X_tr[col] = X_tr[col].fillna('Unknown')
        X_va[col] = X_va[col].fillna('Unknown')
        X_te[col] = X_te[col].fillna('Unknown')
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols])
        X_va[cat_cols] = enc.transform(X_va[cat_cols])
        X_te[cat_cols] = enc.transform(X_te[cat_cols])
    return X_tr, X_va, X_te

X_tr_enc, X_val_enc, X_te_enc = preprocess_cat(X_tr, X_val, X_test, categorical_features)

# ===== LIGHTGBM TUNING =====
def objective_lgb(trial):
    import lightgbm as lgb
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 50),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 5.0),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0),
        'seed': RANDOM_STATE,
        'verbosity': -1,
    }
    train_data = lgb.Dataset(X_tr_enc, label=y_tr, categorical_feature=[X_tr_enc.columns.get_loc(col) for col in categorical_features] if categorical_features else None)
    valid_data = lgb.Dataset(X_val_enc, label=y_val, categorical_feature=[X_val_enc.columns.get_loc(col) for col in categorical_features] if categorical_features else None)
    
    bst = lgb.train(
        params, train_data, num_boost_round=2000,
        valid_sets=[valid_data],
        callbacks=[lgb.callback.early_stopping(100), lgb.callback.log_evaluation(period=-1)],
    )
    y_pred_val = bst.predict(X_val_enc, num_iteration=bst.best_iteration)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
    return rmse_val

print("\n=== Tuning LightGBM ===")
study_lgb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_lgb.optimize(objective_lgb, n_trials=50, show_progress_bar=True)
print(f"Best LightGBM RMSE (val): {study_lgb.best_value:.2f}")
print(f"Best params: {study_lgb.best_params}")

best_params_lgb = study_lgb.best_params
best_params_lgb.update({'objective': 'regression', 'metric': 'rmse', 'seed': RANDOM_STATE, 'verbosity': -1})

# Train final LightGBM on full train set
import lightgbm as lgb
train_data_full = lgb.Dataset(X_tr_enc, label=y_tr, categorical_feature=[X_tr_enc.columns.get_loc(col) for col in categorical_features] if categorical_features else None)
valid_data_full = lgb.Dataset(X_te_enc, label=y_test, categorical_feature=[X_te_enc.columns.get_loc(col) for col in categorical_features] if categorical_features else None)
bst_lgb = lgb.train(best_params_lgb, train_data_full, num_boost_round=2000, valid_sets=[valid_data_full], callbacks=[lgb.callback.early_stopping(100), lgb.callback.log_evaluation(period=-1)])
y_pred_lgb = bst_lgb.predict(X_te_enc, num_iteration=bst_lgb.best_iteration)
bst_lgb.save_model(str(MODELS_DIR / 'lightgbm_tuned.txt'))
joblib.dump(study_lgb, str(MODELS_DIR / 'lightgbm_study.pkl'))

# ===== CATBOOST TUNING =====
def objective_cb(trial):
    from catboost import CatBoostRegressor
    params = {
        'depth': trial.suggest_int('depth', 4, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.2),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.5, 1.0),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 0.0, 10.0),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 30),
        'random_seed': RANDOM_STATE,
    }
    cb = CatBoostRegressor(n_estimators=1000, verbose=0, **params)
    cb.fit(X_tr_enc, y_tr, eval_set=(X_val_enc, y_val), cat_features=categorical_features)
    y_pred_val = cb.predict(X_val_enc)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
    return rmse_val

print("\n=== Tuning CatBoost ===")
study_cb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_cb.optimize(objective_cb, n_trials=50, show_progress_bar=True)
print(f"Best CatBoost RMSE (val): {study_cb.best_value:.2f}")
print(f"Best params: {study_cb.best_params}")

# Train final CatBoost
from catboost import CatBoostRegressor
best_params_cb = study_cb.best_params
best_params_cb.update({'n_estimators': 1000, 'random_seed': RANDOM_STATE})
cb_final = CatBoostRegressor(verbose=0, **best_params_cb)
cb_final.fit(X_tr_enc, y_tr, eval_set=(X_te_enc, y_test), cat_features=categorical_features)
y_pred_cb = cb_final.predict(X_te_enc)
cb_final.save_model(str(MODELS_DIR / 'catboost_tuned.cbm'))
joblib.dump(study_cb, str(MODELS_DIR / 'catboost_study.pkl'))

# ===== XGBOOST TUNING =====
def objective_xgb(trial):
    from xgboost import XGBRegressor
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
    }
    xgb = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, eval_metric='rmse', **params)
    xgb.fit(X_tr_enc, y_tr, eval_set=[(X_val_enc, y_val)], verbose=False)
    y_pred_val = xgb.predict(X_val_enc)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
    return rmse_val

print("\n=== Tuning XGBoost ===")
study_xgb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_xgb.optimize(objective_xgb, n_trials=50, show_progress_bar=True)
print(f"Best XGBoost RMSE (val): {study_xgb.best_value:.2f}")
print(f"Best params: {study_xgb.best_params}")

# Train final XGBoost
from xgboost import XGBRegressor
best_params_xgb = study_xgb.best_params
xgb_final = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, eval_metric='rmse', **best_params_xgb)
xgb_final.fit(X_tr_enc, y_tr, eval_set=[(X_te_enc, y_test)], verbose=False)
y_pred_xgb = xgb_final.predict(X_te_enc)
xgb_final.save_model(str(MODELS_DIR / 'xgboost_tuned.json'))
joblib.dump(study_xgb, str(MODELS_DIR / 'xgboost_study.pkl'))

# ===== METRICS & PLOTS =====
preds = {'LightGBM': y_pred_lgb, 'CatBoost': y_pred_cb, 'XGBoost': y_pred_xgb}
metrics_dict = {}

for name, y_pred in preds.items():
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    pct_within10 = np.mean(np.abs(y_test - y_pred) <= 0.1 * y_test) * 100
    pct_within20 = np.mean(np.abs(y_test - y_pred) <= 0.2 * y_test) * 100
    metrics_dict[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'pct_within10': pct_within10, 'pct_within20': pct_within20}
    print(f"\n{name} (tuned) on test: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.4f}, within10%={pct_within10:.1f}%")

metrics_df = pd.DataFrame(metrics_dict).T
metrics_df.to_csv(PLOTS_DIR / 'metrics_tuned.csv')

# Plot 1: Optuna trial history
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, study) in zip(axes, [('LightGBM', study_lgb), ('CatBoost', study_cb), ('XGBoost', study_xgb)]):
    trials_df = study.trials_dataframe()
    ax.plot(trials_df['number'], trials_df['value'], 'o-', alpha=0.6)
    ax.set_title(f'{name} Tuning History (50 trials)')
    ax.set_xlabel('Trial')
    ax.set_ylabel('Validation RMSE')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'tuning_history.png', dpi=150)
plt.close(fig)

# Plot 2: Metrics comparison bar chart
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
metrics_df['RMSE'].plot(kind='bar', ax=axes[0,0], color='steelblue')
axes[0,0].set_title('RMSE (lower is better)')
axes[0,0].set_ylabel('RMSE')
metrics_df['MAE'].plot(kind='bar', ax=axes[0,1], color='steelblue')
axes[0,1].set_title('MAE (lower is better)')
axes[0,1].set_ylabel('MAE')
metrics_df['R2'].plot(kind='bar', ax=axes[1,0], color='steelblue')
axes[1,0].set_title('R² (higher is better)')
axes[1,0].set_ylabel('R²')
metrics_df['pct_within10'].plot(kind='bar', ax=axes[1,1], color='green')
axes[1,1].set_title('Accuracy within 10%')
axes[1,1].set_ylabel('Percentage (%)')
for ax in axes.flat:
    ax.set_xlabel('Model')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'metrics_tuned_comparison.png', dpi=150)
plt.close(fig)

# Plot 3: True vs Predicted
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, y_pred) in zip(axes, preds.items()):
    ax.scatter(y_test, y_pred, alpha=0.4, s=10)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    ax.set_title(f'{name}\n(RMSE={rmse:.0f})')
    ax.set_xlabel('True price')
    ax.set_ylabel('Predicted price')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'scatter_tuned_predictions.png', dpi=150)
plt.close(fig)

# Plot 4: Residuals vs Predicted
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, y_pred) in zip(axes, preds.items()):
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.4, s=10)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.set_title(f'{name} Residuals')
    ax.set_xlabel('Predicted price')
    ax.set_ylabel('Residual')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'residuals_vs_predicted.png', dpi=150)
plt.close(fig)

# Plot 5: Error distributions
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for name, y_pred in preds.items():
    errors = np.abs(y_test - y_pred)
    ax.hist(errors, bins=80, alpha=0.5, label=name)
ax.set_title('Absolute Error Distribution')
ax.set_xlabel('Absolute Error')
ax.set_ylabel('Frequency')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'error_distributions_tuned.png', dpi=150)
plt.close(fig)

# Plot 6: CDF of absolute percentage error
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for name, y_pred in preds.items():
    abs_pct_err = np.abs((y_test - y_pred) / y_test) * 100
    sorted_err = np.sort(abs_pct_err)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    ax.plot(sorted_err, cdf, label=name, lw=2)
ax.set_xscale('log')
ax.set_xlabel('Absolute % Error (log scale)')
ax.set_ylabel('CDF')
ax.set_title('CDF of Absolute Percentage Error (Tuned Models)')
ax.grid(True, which='both', alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'cdf_abs_pct_error_tuned.png', dpi=150)
plt.close(fig)

# Plot 7: Feature importance (for tree-based models)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# LightGBM feature importance
try:
    import lightgbm as lgb
    fi_lgb = bst_lgb.feature_importance(importance_type='gain')
    top_n = 20
    top_idx = np.argsort(fi_lgb)[-top_n:][::-1]
    top_features = X_te_enc.columns[top_idx]
    axes[0].barh(range(len(top_features)), fi_lgb[top_idx])
    axes[0].set_yticks(range(len(top_features)))
    axes[0].set_yticklabels(top_features)
    axes[0].set_xlabel('Importance (Gain)')
    axes[0].set_title('LightGBM Top 20 Features')
except Exception as e:
    axes[0].text(0.5, 0.5, f'Could not plot LightGBM FI:\n{str(e)[:50]}', ha='center', va='center')

# CatBoost feature importance
try:
    fi_cb = cb_final.get_feature_importance()
    top_n = 20
    top_idx = np.argsort(fi_cb)[-top_n:][::-1]
    top_features = X_te_enc.columns[top_idx]
    axes[1].barh(range(len(top_features)), fi_cb[top_idx])
    axes[1].set_yticks(range(len(top_features)))
    axes[1].set_yticklabels(top_features)
    axes[1].set_xlabel('Importance')
    axes[1].set_title('CatBoost Top 20 Features')
except Exception as e:
    axes[1].text(0.5, 0.5, f'Could not plot CatBoost FI:\n{str(e)[:50]}', ha='center', va='center')

plt.tight_layout()
fig.savefig(PLOTS_DIR / 'feature_importance_tuned.png', dpi=150)
plt.close(fig)

print(f"\n✓ Saved {len(list(PLOTS_DIR.glob('*.png')))} plots to {PLOTS_DIR}")
print(f"✓ Saved tuned models to {MODELS_DIR}")
print(f"\n{metrics_df.to_string()}")
