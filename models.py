from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.config import MODEL_PARAMS


@dataclass
class ModelResult:
    name: str
    model: object
    predictions: np.ndarray
    mae: float
    rmse: float
    mape: float


def build_models() -> dict[str, object]:
    return {
        "Linear Regression": LinearRegression(**MODEL_PARAMS["linear_regression"]),
        "Random Forest": RandomForestRegressor(**MODEL_PARAMS["random_forest"]),
        "XGBoost": XGBRegressor(**MODEL_PARAMS["xgboost"]),
    }


def mean_absolute_percentage_error(y_true: pd.Series, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    safe_denominator = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / safe_denominator)) * 100)


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> list[ModelResult]:
    results: list[ModelResult] = []

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        result = ModelResult(
            name=name,
            model=model,
            predictions=predictions,
            mae=float(mean_absolute_error(y_test, predictions)),
            rmse=float(np.sqrt(mean_squared_error(y_test, predictions))),
            mape=mean_absolute_percentage_error(y_test, predictions),
        )
        results.append(result)

    return sorted(results, key=lambda item: item.rmse)
