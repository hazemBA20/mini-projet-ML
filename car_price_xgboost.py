"""
Train and evaluate an XGBoost regression model for car price prediction.

Requirements:
- Python 3.x
- pandas
- scikit-learn
- xgboost

Run:
    python car_price_xgboost.py
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor


RANDOM_STATE = 42
DATA_PATH = "cleaned_autocentral_data.csv"
TARGET_COLUMN = "price"


def load_data(path: str, target_column: str):
    """
    Load the dataset and split into features X and target y.
    """
    df = pd.read_csv(path)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def build_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a preprocessing pipeline:
    - One-Hot Encode categorical (object/category) features
    - Standard scale numerical features
    """
    # Identify categorical and numerical columns based on dtype
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    # Categorical transformer: One-Hot Encoding, ignore unknown categories at inference time
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    # Numerical transformer: Standard scaling
    numeric_transformer = StandardScaler()

    # Column-wise transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_model_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """
    Build a full pipeline: preprocessing + XGBoost regressor.
    """
    # Reasonable default XGBoost hyperparameters for regression
    xgb_reg = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="rmse",  # Evaluation metric during training
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", xgb_reg),
        ]
    )

    return model


def train_and_evaluate():
    """
    Load data, train/test split, optionally tune hyperparameters,
    fit the best model, and evaluate on the test set.
    """
    # Load data and separate features/target
    X, y = load_data(DATA_PATH, TARGET_COLUMN)

    # Build preprocessing
    preprocessor = build_preprocessing_pipeline(X)

    # Train/test split with reproducible random state
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    # Build base model pipeline
    base_model = build_model_pipeline(preprocessor)

    # Hyperparameter search space for XGBoost within the pipeline
    param_distributions = {
        "regressor__n_estimators": [200, 300, 500, 800],
        "regressor__max_depth": [3, 4, 6, 8],
        "regressor__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "regressor__subsample": [0.6, 0.8, 1.0],
        "regressor__colsample_bytree": [0.6, 0.8, 1.0],
    }

    # Randomized hyperparameter tuning with 5-fold CV
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=5,
        verbose=1,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    print("Starting hyperparameter tuning (RandomizedSearchCV)...")
    search.fit(X_train, y_train)

    print(f"Best CV RMSE (negated): {-search.best_score_:,.2f}")
    print("Best hyperparameters:")
    for param, value in search.best_params_.items():
        print(f"  {param}: {value}")

    # Use the best model found during search
    best_model = search.best_estimator_

    # Predictions on test set
    y_pred = best_model.predict(X_test)

    # Evaluation metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Print metrics clearly
    print("=== XGBoost Regression: Car Price Prediction ===")
    print(f"Number of samples (train): {len(X_train)}")
    print(f"Number of samples (test) : {len(X_test)}")
    print()
    print("Performance on test set:")
    print(f"- RMSE (Root Mean Squared Error): {rmse:,.2f}")
    print(f"- MAE  (Mean Absolute Error)    : {mae:,.2f}")
    print(f"- R² Score                      : {r2:.4f}")
    print()

    # Brief interpretation
    print("Interpretation:")
    print(
        " - RMSE penalizes larger errors more strongly; lower RMSE means large price"
        " mistakes are relatively rare."
    )
    print(
        " - MAE is the average absolute difference between predicted and true prices;"
        " lower MAE means predictions are closer on average."
    )
    print(
        f" - R² of {r2:.3f} means the model explains approximately {r2 * 100:.1f}% of"
        " the variance in car prices (closer to 1 is better)."
    )


if __name__ == "__main__":
    train_and_evaluate()


