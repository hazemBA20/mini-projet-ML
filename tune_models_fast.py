"""
Fast hyperparameter tuning for CatBoost, LightGBM, and XGBoost using Optuna (20 trials each).
Generates comprehensive comparison plots.

Run: python tune_models_fast.py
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=RANDOM_STATE)

categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()

# Preprocess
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
    return X_tr, X_va, X_te, enc if cat_cols else None

X_tr_enc, X_val_enc, X_te_enc, enc = preprocess_cat(X_tr, X_val, X_test, categorical_features)

# Convert encoded categoricals to int for CatBoost compatibility
if categorical_features:
    for col in categorical_features:
        X_tr_enc[col] = X_tr_enc[col].astype(int)
        X_val_enc[col] = X_val_enc[col].astype(int)
        X_te_enc[col] = X_te_enc[col].astype(int)

trials_per_model = 20
preds_tuned = {}
metrics_tuned = {}
studies = {}

# LightGBM
print("=== Tuning LightGBM (20 trials) ===")
def objective_lgb(trial):
    import lightgbm as lgb
    params = {
        'objective': 'regression', 'metric': 'rmse',
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 30),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0),
        'seed': RANDOM_STATE, 'verbosity': -1,
    }
    train_data = lgb.Dataset(X_tr_enc, label=y_tr)
    valid_data = lgb.Dataset(X_val_enc, label=y_val)
    bst = lgb.train(params, train_data, num_boost_round=1000, valid_sets=[valid_data],
                    callbacks=[lgb.callback.early_stopping(50), lgb.callback.log_evaluation(period=-1)])
    y_pred = bst.predict(X_val_enc, num_iteration=bst.best_iteration)
    return np.sqrt(mean_squared_error(y_val, y_pred))

study_lgb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_lgb.optimize(objective_lgb, n_trials=trials_per_model, show_progress_bar=True)
studies['LightGBM'] = study_lgb
print(f"Best RMSE: {study_lgb.best_value:.2f}\n")

# Train final LightGBM
import lightgbm as lgb
best_p = study_lgb.best_params
best_p.update({'objective': 'regression', 'metric': 'rmse', 'seed': RANDOM_STATE, 'verbosity': -1})
train_full = lgb.Dataset(X_tr_enc, label=y_tr)
valid_full = lgb.Dataset(X_te_enc, label=y_test)
bst_best = lgb.train(best_p, train_full, num_boost_round=1000, valid_sets=[valid_full],
                     callbacks=[lgb.callback.early_stopping(50), lgb.callback.log_evaluation(period=-1)])
preds_tuned['LightGBM'] = bst_best.predict(X_te_enc, num_iteration=bst_best.best_iteration)
bst_best.save_model(str(MODELS_DIR / 'lightgbm_tuned.txt'))

# CatBoost
print("=== Tuning CatBoost (20 trials) ===")
def objective_cb(trial):
    from catboost import CatBoostRegressor
    cb = CatBoostRegressor(
        depth=trial.suggest_int('depth', 4, 12),
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 0.1, 10.0),
        n_estimators=500, random_seed=RANDOM_STATE, verbose=0
    )
    cb.fit(X_tr_enc, y_tr, eval_set=(X_val_enc, y_val), cat_features=categorical_features)
    y_pred = cb.predict(X_val_enc)
    return np.sqrt(mean_squared_error(y_val, y_pred))

study_cb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_cb.optimize(objective_cb, n_trials=trials_per_model, show_progress_bar=True)
studies['CatBoost'] = study_cb
print(f"Best RMSE: {study_cb.best_value:.2f}\n")

# Train final CatBoost
from catboost import CatBoostRegressor
best_p = study_cb.best_params
best_p.update({'n_estimators': 500, 'random_seed': RANDOM_STATE})
cb_best = CatBoostRegressor(verbose=0, **best_p)
cb_best.fit(X_tr_enc, y_tr, eval_set=(X_te_enc, y_test), cat_features=categorical_features)
preds_tuned['CatBoost'] = cb_best.predict(X_te_enc)
cb_best.save_model(str(MODELS_DIR / 'catboost_tuned.cbm'))

# XGBoost
print("=== Tuning XGBoost (20 trials) ===")
def objective_xgb(trial):
    from xgboost import XGBRegressor
    xgb = XGBRegressor(
        max_depth=trial.suggest_int('max_depth', 3, 12),
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3),
        n_estimators=trial.suggest_int('n_estimators', 100, 800),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
        reg_lambda=trial.suggest_float('reg_lambda', 0.0, 5.0),
        random_state=RANDOM_STATE, n_jobs=-1, eval_metric='rmse'
    )
    xgb.fit(X_tr_enc, y_tr, eval_set=[(X_val_enc, y_val)], verbose=False)
    y_pred = xgb.predict(X_val_enc)
    return np.sqrt(mean_squared_error(y_val, y_pred))

study_xgb = optuna.create_study(direction='minimize', pruner=MedianPruner())
study_xgb.optimize(objective_xgb, n_trials=trials_per_model, show_progress_bar=True)
studies['XGBoost'] = study_xgb
print(f"Best RMSE: {study_xgb.best_value:.2f}\n")

# Train final XGBoost
from xgboost import XGBRegressor
best_p = study_xgb.best_params
xgb_best = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, eval_metric='rmse', **best_p)
xgb_best.fit(X_tr_enc, y_tr, eval_set=[(X_te_enc, y_test)], verbose=False)
preds_tuned['XGBoost'] = xgb_best.predict(X_te_enc)
xgb_best.save_model(str(MODELS_DIR / 'xgboost_tuned.json'))

# Compute metrics
for name, y_pred in preds_tuned.items():
    metrics_tuned[name] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred),
        'pct_within10': np.mean(np.abs(y_test - y_pred) <= 0.1 * y_test) * 100,
        'pct_within20': np.mean(np.abs(y_test - y_pred) <= 0.2 * y_test) * 100,
    }
    print(f"{name}: RMSE={metrics_tuned[name]['RMSE']:.2f}, MAE={metrics_tuned[name]['MAE']:.2f}, R2={metrics_tuned[name]['R2']:.4f}")

metrics_df = pd.DataFrame(metrics_tuned).T
metrics_df.to_csv(PLOTS_DIR / 'metrics_tuned.csv')

# === PLOTS ===
# 1. Optuna trial history
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (name, study) in zip(axes, [('LightGBM', studies['LightGBM']), ('CatBoost', studies['CatBoost']), ('XGBoost', studies['XGBoost'])]):
    trials_df = study.trials_dataframe()
    ax.plot(trials_df['number'], trials_df['value'], 'o-', alpha=0.6, markersize=6)
    ax.set_title(f'{name} Tuning History')
    ax.set_xlabel('Trial')
    ax.set_ylabel('Validation RMSE')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'tuning_history.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved tuning_history.png")

# 2. Metrics comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
metrics_df['RMSE'].plot(kind='bar', ax=axes[0,0], color='steelblue')
axes[0,0].set_title('RMSE (lower is better)', fontsize=12, fontweight='bold')
axes[0,0].set_ylabel('RMSE')
metrics_df['MAE'].plot(kind='bar', ax=axes[0,1], color='coral')
axes[0,1].set_title('MAE (lower is better)', fontsize=12, fontweight='bold')
axes[0,1].set_ylabel('MAE')
metrics_df['R2'].plot(kind='bar', ax=axes[1,0], color='mediumseagreen')
axes[1,0].set_title('R² (higher is better)', fontsize=12, fontweight='bold')
axes[1,0].set_ylabel('R²')
metrics_df['pct_within10'].plot(kind='bar', ax=axes[1,1], color='gold')
axes[1,1].set_title('Accuracy within 10%', fontsize=12, fontweight='bold')
axes[1,1].set_ylabel('Percentage (%)')
for ax in axes.flat:
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'metrics_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved metrics_comparison.png")

# 3. True vs Predicted scatter
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, y_pred) in zip(axes, preds_tuned.items()):
    ax.scatter(y_test, y_pred, alpha=0.3, s=15)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    rmse = metrics_tuned[name]['RMSE']
    ax.set_title(f'{name}\nRMSE={rmse:.0f}', fontsize=12, fontweight='bold')
    ax.set_xlabel('True price')
    ax.set_ylabel('Predicted price')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'true_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved true_vs_predicted.png")

# 4. Residuals vs Predicted
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, y_pred) in zip(axes, preds_tuned.items()):
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.3, s=15)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.set_title(f'{name} Residuals', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted price')
    ax.set_ylabel('Residual (True - Pred)')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'residuals_plot.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved residuals_plot.png")

# 5. Absolute error distribution
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for name, y_pred in preds_tuned.items():
    errors = np.abs(y_test - y_pred)
    ax.hist(errors, bins=80, alpha=0.5, label=f'{name} (mean={np.mean(errors):.0f})')
ax.set_xlabel('Absolute Error')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Absolute Errors', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'error_distribution.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved error_distribution.png")

# 6. CDF of percentage error
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for name, y_pred in preds_tuned.items():
    abs_pct = np.abs((y_test - y_pred) / y_test) * 100
    sorted_err = np.sort(abs_pct)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    ax.plot(sorted_err, cdf, label=name, lw=2.5)
ax.set_xscale('log')
ax.set_xlabel('Absolute % Error (log scale)')
ax.set_ylabel('CDF')
ax.set_title('CDF of Absolute Percentage Error', fontsize=12, fontweight='bold')
ax.grid(True, which='both', alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'error_cdf.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved error_cdf.png")

# 7. Parameter importance (using Optuna's visualization)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, study) in zip(axes, [('LightGBM', studies['LightGBM']), ('CatBoost', studies['CatBoost']), ('XGBoost', studies['XGBoost'])]):
    try:
        trials_data = study.trials_dataframe()
        params = list(study.best_params.keys())[:5]  # Top 5 params
        for param in params:
            if param in trials_data.columns:
                ax.scatter(trials_data[param], trials_data['value'], alpha=0.6, label=param)
        ax.set_title(f'{name} Params vs RMSE', fontsize=12, fontweight='bold')
        ax.set_ylabel('Validation RMSE')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    except Exception as e:
        ax.text(0.5, 0.5, f'Could not plot params', ha='center', va='center')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'param_importance.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ Saved param_importance.png")

print(f"\n✓ All tuning complete!")
print(f"✓ Saved plots to {PLOTS_DIR}")
print(f"✓ Saved models to {MODELS_DIR}")
print(f"\n{'='*50}")
print(f"{'Model':<15} {'RMSE':<12} {'MAE':<12} {'R2':<10} {'Acc@10%':<12}")
print(f"{'='*50}")
for name in metrics_tuned:
    m = metrics_tuned[name]
    print(f"{name:<15} {m['RMSE']:<12.2f} {m['MAE']:<12.2f} {m['R2']:<10.4f} {m['pct_within10']:<12.1f}%")
print(f"{'='*50}")
