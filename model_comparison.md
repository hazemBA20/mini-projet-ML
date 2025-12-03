# Model Comparison — Car Price Prediction

This file compares the three gradient-boosting models you trained on `cleaned_autocentral_data.csv` and recommends the best one based on evaluation metrics printed in the notebooks.

## Summary of test metrics

- **LightGBM** (from `car_price_lightgbm.ipynb`)
  - RMSE: 22,234.34
  - MAE : 9,814.65
  - R²  : 0.8023

- **CatBoost** (from `car_price_catboost.ipynb`)
  - RMSE: 22,339.96
  - MAE : 10,284.78
  - R²  : 0.8004

- **XGBoost** (from `car_price_xgboost.ipynb`)
  - RMSE: 22,704.85
  - MAE : 10,584.74
  - R²  : 0.7938

## Comparison and recommendation

- Lower RMSE and MAE are better; higher R² is better.
- **LightGBM** produced the lowest RMSE and MAE and the highest R² (RMSE: 22,234; MAE: 9,815; R²: 0.8023). It therefore performs best on the current test split.
- CatBoost is close behind (RMSE ~22,340; R² ~0.8004) and may be preferred in other scenarios because it handles categorical features natively (fewer preprocessing steps).
- XGBoost had the weakest performance of the three on this dataset, although it's still in the same ballpark.

## Notes and next steps

- These comparisons are based on a single train/test split. For a more robust comparison you should use k-fold cross-validation or repeated CV (e.g., `sklearn.model_selection.cross_val_score` or `lightgbm.cv`) and compare mean±std of metrics.
- Consider further hyperparameter tuning (Optuna or randomized search with more iterations) for each model.
- If prediction latency or model size matters, measure inference time and model sizes for each saved model.
- Optionally try a log-transform of the `price` target if prices are skewed; train & evaluate in log-space and invert predictions for RMSE in original units.

## Verdict

- Best model (based on current test set metrics): **LightGBM** (RMSE=22,234.34, MAE=9,814.65, R²=0.8023).

Saved models:
- CatBoost model files are in `catboost_info/` and notebook `car_price_catboost.ipynb`.
- LightGBM saved to `lightgbm_car_price_model.txt` and encoder `lightgbm_encoder.pkl`.
- XGBoost saved to `xgboost_car_price_model.pkl`.

If you want, I can:
- Run k-fold CV for all three to confirm this result.
- Run a quick Optuna study for LightGBM (to squeeze more accuracy) and re-evaluate.
- Add a short notebook cell that loads all saved models and compares predictions on the same holdout set.

Which of these would you like next?