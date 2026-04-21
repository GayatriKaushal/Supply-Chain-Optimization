from pathlib import Path

import pandas as pd

from src.config import DATE_COLUMN, TARGET_COLUMN


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {DATE_COLUMN, TARGET_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}. "
            f"Expected columns include '{DATE_COLUMN}' and '{TARGET_COLUMN}'."
        )
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned[DATE_COLUMN] = pd.to_datetime(cleaned[DATE_COLUMN], errors="coerce")
    cleaned = cleaned.dropna(subset=[DATE_COLUMN, TARGET_COLUMN])
    cleaned = cleaned.sort_values(DATE_COLUMN).reset_index(drop=True)

    q1 = cleaned[TARGET_COLUMN].quantile(0.25)
    q3 = cleaned[TARGET_COLUMN].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].clip(lower=lower_bound, upper=upper_bound)
    return cleaned
