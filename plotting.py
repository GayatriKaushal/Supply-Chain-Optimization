from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def plot_model_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.barplot(
        data=metrics_df,
        x="model",
        y="mae",
        hue="model",
        dodge=False,
        legend=False,
        ax=axes[0],
        palette="Blues_d",
    )
    axes[0].set_title("MAE Comparison")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=metrics_df,
        x="model",
        y="rmse",
        hue="model",
        dodge=False,
        legend=False,
        ax=axes[1],
        palette="Greens_d",
    )
    axes[1].set_title("RMSE Comparison")
    axes[1].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=metrics_df,
        x="model",
        y="mape",
        hue="model",
        dodge=False,
        legend=False,
        ax=axes[2],
        palette="Reds_d",
    )
    axes[2].set_title("MAPE Comparison")
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_best_model_predictions(
    predictions_df: pd.DataFrame,
    best_model_name: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(predictions_df["date"], predictions_df["actual_sales"], label="Actual", linewidth=2)
    ax.plot(predictions_df["date"], predictions_df["predicted_sales"], label="Predicted", linewidth=2)
    ax.set_title(f"{best_model_name}: Actual vs Predicted Demand")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(predictions_df: pd.DataFrame, output_path: Path) -> None:
    errors = predictions_df["actual_sales"] - predictions_df["predicted_sales"]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(errors, kde=True, ax=ax, color="steelblue")
    ax.set_title("Prediction Error Distribution")
    ax.set_xlabel("Actual - Predicted")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
