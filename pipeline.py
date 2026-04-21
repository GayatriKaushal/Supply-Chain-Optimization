from pathlib import Path

import pandas as pd

from src.config import (
    DATE_COLUMN,
    LEAD_TIME_DAYS,
    OUTPUT_DIR,
    SERVICE_LEVEL,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_utils import clean_dataset, load_dataset
from src.features import create_features, get_feature_columns
from src.inventory import calculate_inventory_policy
from src.models import train_and_evaluate_models
from src.plotting import (
    plot_best_model_predictions,
    plot_error_distribution,
    plot_model_comparison,
)
from src.sample_data import create_sample_dataset


def time_based_split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def run_pipeline(data_path: Path | None = None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if data_path is None:
        data_path = create_sample_dataset()

    raw_df = load_dataset(data_path)
    cleaned_df = clean_dataset(raw_df)
    featured_df = create_features(cleaned_df)

    train_df, test_df = time_based_split(featured_df, TEST_SIZE)
    feature_columns = get_feature_columns(featured_df)

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    best_result = results[0]

    metrics_df = pd.DataFrame(
        [
            {
                "model": result.name,
                "mae": round(result.mae, 4),
                "rmse": round(result.rmse, 4),
                "mape": round(result.mape, 4),
            }
            for result in results
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    predictions_df = pd.DataFrame(
        {
            "date": test_df[DATE_COLUMN].values,
            "actual_sales": y_test.values,
            "predicted_sales": best_result.predictions,
            "best_model": best_result.name,
        }
    )
    predictions_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    inventory_df = calculate_inventory_policy(
        forecast_series=pd.Series(best_result.predictions),
        lead_time_days=LEAD_TIME_DAYS,
        service_level=SERVICE_LEVEL,
    )
    inventory_df["selected_model"] = best_result.name
    inventory_df.to_csv(OUTPUT_DIR / "inventory_policy.csv", index=False)

    plot_model_comparison(metrics_df, OUTPUT_DIR / "model_comparison.png")
    plot_best_model_predictions(
        predictions_df=predictions_df,
        best_model_name=best_result.name,
        output_path=OUTPUT_DIR / "best_model_predictions.png",
    )
    plot_error_distribution(predictions_df, OUTPUT_DIR / "error_distribution.png")

    print(f"Dataset used: {data_path}")
    print("Model comparison:")
    print(metrics_df.to_string(index=False))
    print("\nBest model:", best_result.name)
    print("\nInventory policy:")
    print(inventory_df.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
