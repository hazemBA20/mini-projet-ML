"""
Generate comprehensive comparison plots for the three models.
Uses existing trained models or trains them with standard parameters.

Run: python generate_all_plots.py
"""

import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = 'cleaned_autocentral_data.csv'
RANDOM_STATE = 42
PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=['price'])
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()

# Preprocess
def preprocess_cat(X_tr, X_te, cat_cols):
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    for col in cat_cols:
        X_tr[col] = X_tr[col].fillna('Unknown')
        X_te[col] = X_te[col].fillna('Unknown')
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols])
        X_te[cat_cols] = enc.transform(X_te[cat_cols])
        for col in cat_cols:
            X_tr[col] = X_tr[col].astype(int)
            X_te[col] = X_te[col].astype(int)
    return X_tr, X_te, enc if cat_cols else None

X_tr_enc, X_te_enc, enc = preprocess_cat(X_train, X_test, categorical_features)

preds = {}
metrics_dict = {}

# LightGBM
print("Training LightGBM...")
try:
    lgb_model_path = Path('lightgbm_car_price_model.txt')
    if lgb_model_path.exists():
        import lightgbm as lgb
        bst = lgb.Booster(model_file=str(lgb_model_path))
        y_pred = bst.predict(X_te_enc, num_iteration=bst.best_iteration)
        preds['LightGBM'] = y_pred
    else:
        import lightgbm as lgb
        params = {'objective': 'regression', 'metric': 'rmse', 'learning_rate': 0.02, 'num_leaves': 80, 
                  'max_depth': 10, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'min_data_in_leaf': 10,
                  'lambda_l2': 3.0, 'seed': RANDOM_STATE, 'verbosity': -1}
        train_data = lgb.Dataset(X_tr_enc, label=y_train)
        valid_data = lgb.Dataset(X_te_enc, label=y_test)
        bst = lgb.train(params, train_data, num_boost_round=2000, valid_sets=[valid_data],
                        callbacks=[lgb.callback.early_stopping(100), lgb.callback.log_evaluation(period=-1)])
        preds['LightGBM'] = bst.predict(X_te_enc, num_iteration=bst.best_iteration)
except Exception as e:
    print(f"LightGBM failed: {e}")

# CatBoost
print("Training CatBoost...")
try:
    from catboost import CatBoostRegressor
    cb = CatBoostRegressor(depth=10, learning_rate=0.02, n_estimators=500, subsample=0.75,
                          colsample_bylevel=0.75, l2_leaf_reg=2, random_seed=RANDOM_STATE, verbose=0)
    cb.fit(X_tr_enc, y_train, eval_set=(X_te_enc, y_test), cat_features=categorical_features)
    preds['CatBoost'] = cb.predict(X_te_enc)
except Exception as e:
    print(f"CatBoost failed: {e}")

# XGBoost
print("Training XGBoost...")
try:
    xgb_model_path = Path('xgboost_car_price_model.pkl')
    if xgb_model_path.exists():
        xgb_pipe = joblib.load(str(xgb_model_path))
        preds['XGBoost'] = xgb_pipe.predict(X_test)
    else:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(max_depth=6, learning_rate=0.05, n_estimators=500, subsample=0.8,
                          colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, eval_metric='rmse', verbose=0)
        xgb.fit(X_tr_enc, y_train, eval_set=[(X_te_enc, y_test)], verbose=False)
        preds['XGBoost'] = xgb.predict(X_te_enc)
except Exception as e:
    print(f"XGBoost failed: {e}")

# Compute metrics
for name, y_pred in preds.items():
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    pct_within10 = np.mean(np.abs(y_test - y_pred) <= 0.1 * y_test) * 100
    pct_within20 = np.mean(np.abs(y_test - y_pred) <= 0.2 * y_test) * 100
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    metrics_dict[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'pct_within10': pct_within10, 
                          'pct_within20': pct_within20, 'MAPE': mape}
    print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.4f}, within10%={pct_within10:.1f}%")

if not preds:
    print("ERROR: No models trained. Exiting.")
    raise SystemExit(1)

metrics_df = pd.DataFrame(metrics_dict).T
metrics_df.to_csv(PLOTS_DIR / 'metrics_final.csv')

# ===== PLOTS =====
print("\nGenerating plots...")

# 1. Metrics bar comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
metrics_df['RMSE'].plot(kind='bar', ax=axes[0,0], color='steelblue', title='RMSE (lower is better)')
metrics_df['MAE'].plot(kind='bar', ax=axes[0,1], color='coral', title='MAE (lower is better)')
metrics_df['R2'].plot(kind='bar', ax=axes[0,2], color='mediumseagreen', title='R² (higher is better)')
metrics_df['pct_within10'].plot(kind='bar', ax=axes[1,0], color='gold', title='Accuracy within 10%')
metrics_df['pct_within20'].plot(kind='bar', ax=axes[1,1], color='orange', title='Accuracy within 20%')
metrics_df['MAPE'].plot(kind='bar', ax=axes[1,2], color='tomato', title='MAPE % (lower is better)')
for ax in axes.flat:
    ax.set_xlabel('Model')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'metrics_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ metrics_all.png")

# 2. True vs Predicted scatter plots
fig, axes = plt.subplots(1, len(preds), figsize=(6*len(preds), 5))
if len(preds) == 1:
    axes = [axes]
for ax, (name, y_pred) in zip(axes, preds.items()):
    ax.scatter(y_test, y_pred, alpha=0.3, s=20, edgecolors='none')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5, label='Perfect')
    rmse = metrics_dict[name]['RMSE']
    r2 = metrics_dict[name]['R2']
    ax.set_title(f'{name}\nRMSE={rmse:.0f}, R²={r2:.4f}', fontsize=12, fontweight='bold')
    ax.set_xlabel('True Price')
    ax.set_ylabel('Predicted Price')
    ax.grid(True, alpha=0.3)
    ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'true_vs_predicted_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ true_vs_predicted_all.png")

# 3. Residuals vs Predicted
fig, axes = plt.subplots(1, len(preds), figsize=(6*len(preds), 5))
if len(preds) == 1:
    axes = [axes]
for ax, (name, y_pred) in zip(axes, preds.items()):
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.3, s=20, edgecolors='none')
    ax.axhline(y=0, color='r', linestyle='--', lw=2.5)
    ax.set_title(f'{name} Residuals', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Price')
    ax.set_ylabel('Residual (True - Pred)')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'residuals_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ residuals_all.png")

# 4. Error distribution (histograms)
fig, ax = plt.subplots(figsize=(10, 6))
for name, y_pred in preds.items():
    errors = np.abs(y_test - y_pred)
    ax.hist(errors, bins=100, alpha=0.5, label=f'{name} (mean err={np.mean(errors):.0f})')
ax.set_xlabel('Absolute Error')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Absolute Errors', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'error_dist_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ error_dist_all.png")

# 5. CDF of absolute percentage error
fig, ax = plt.subplots(figsize=(10, 6))
for name, y_pred in preds.items():
    abs_pct_err = np.abs((y_test - y_pred) / y_test) * 100
    sorted_err = np.sort(abs_pct_err)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    ax.plot(sorted_err, cdf, label=name, lw=2.5, marker='', markersize=0)
ax.set_xscale('log')
ax.set_xlabel('Absolute Percentage Error (log scale)')
ax.set_ylabel('Cumulative Probability')
ax.set_title('CDF of Absolute Percentage Error', fontsize=13, fontweight='bold')
ax.grid(True, which='both', alpha=0.3)
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'cdf_error_pct_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ cdf_error_pct_all.png")

# 6. Prediction error box plots
fig, ax = plt.subplots(figsize=(10, 6))
errors_by_model = [np.abs(y_test - preds[name]) for name in preds.keys()]
bp = ax.boxplot(errors_by_model, labels=list(preds.keys()), patch_artist=True)
for patch, color in zip(bp['boxes'], ['steelblue', 'coral', 'mediumseagreen'][:len(preds)]):
    patch.set_facecolor(color)
ax.set_ylabel('Absolute Error')
ax.set_title('Distribution of Errors (Box Plot)', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'boxplot_errors_all.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ boxplot_errors_all.png")

# 7. Accuracy metrics (% within 10%, 20%, 30%)
fig, ax = plt.subplots(figsize=(10, 6))
thresholds = [10, 20, 30]
x = np.arange(len(preds))
width = 0.25
for i, threshold in enumerate(thresholds):
    pct_within = [np.mean(np.abs(y_test - preds[name]) <= (threshold/100) * y_test) * 100 for name in preds.keys()]
    ax.bar(x + i*width, pct_within, width, label=f'Within ±{threshold}%')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Accuracy at Different Error Thresholds', fontsize=13, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(list(preds.keys()))
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 100])
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'accuracy_thresholds.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ accuracy_thresholds.png")

# 8. Prediction range comparison
fig, ax = plt.subplots(figsize=(10, 6))
for name in preds.keys():
    pred_range = preds[name]
    sorted_idx = np.argsort(y_test)
    ax.plot(y_test.values[sorted_idx], pred_range[sorted_idx], label=name, alpha=0.7, linewidth=1.5)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', label='True', lw=2)
ax.set_xlabel('True Price (sorted)')
ax.set_ylabel('Predicted Price')
ax.set_title('Predicted vs True Price (sorted by true price)', fontsize=13, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'prediction_range.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ prediction_range.png")

# 9. Model performance radar-like summary (normalized metrics)
fig, ax = plt.subplots(figsize=(10, 6))
metrics_norm = metrics_df.copy()
for col in ['RMSE', 'MAE', 'MAPE']:
    metrics_norm[col] = 1 - (metrics_norm[col] - metrics_norm[col].min()) / (metrics_norm[col].max() - metrics_norm[col].min())
for col in ['R2', 'pct_within10', 'pct_within20']:
    metrics_norm[col] = (metrics_norm[col] - metrics_norm[col].min()) / (metrics_norm[col].max() - metrics_norm[col].min())
metrics_norm_subset = metrics_norm[['RMSE', 'MAE', 'R2', 'pct_within10', 'pct_within20']]
metrics_norm_subset.plot(kind='bar', ax=ax, width=0.8)
ax.set_ylabel('Normalized Score (0-1, higher is better)')
ax.set_title('Normalized Performance Comparison', fontsize=13, fontweight='bold')
ax.set_xticklabels(list(preds.keys()), rotation=0)
ax.legend(loc='best', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1])
plt.tight_layout()
fig.savefig(PLOTS_DIR / 'normalized_performance.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("✓ normalized_performance.png")

print(f"\n{'='*60}")
print(f"✓ Generated {len(list(PLOTS_DIR.glob('*.png')))} plots in {PLOTS_DIR}")
print(f"{'='*60}")
print(f"\n{'Model':<15} {'RMSE':<12} {'MAE':<12} {'R2':<10} {'Acc@10%':<12} {'Acc@20%':<12}")
print(f"{'-'*60}")
for name in metrics_dict:
    m = metrics_dict[name]
    print(f"{name:<15} {m['RMSE']:<12.2f} {m['MAE']:<12.2f} {m['R2']:<10.4f} {m['pct_within10']:<12.1f}% {m['pct_within20']:<12.1f}%")
print(f"{'='*60}")
