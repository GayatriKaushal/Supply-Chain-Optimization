import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import DATE_COLUMN, TARGET_COLUMN


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    featured = df.copy()

    for column in featured.columns:
        if column in {DATE_COLUMN, TARGET_COLUMN}:
            continue
        if not is_numeric_dtype(featured[column]):
            featured[column] = pd.factorize(featured[column])[0]

    featured["day"] = featured[DATE_COLUMN].dt.day
    featured["month"] = featured[DATE_COLUMN].dt.month
    featured["day_of_week"] = featured[DATE_COLUMN].dt.dayofweek
    featured["week_of_year"] = featured[DATE_COLUMN].dt.isocalendar().week.astype(int)
    featured["quarter"] = featured[DATE_COLUMN].dt.quarter

    featured["lag_1"] = featured[TARGET_COLUMN].shift(1)
    featured["lag_7"] = featured[TARGET_COLUMN].shift(7)
    featured["rolling_mean_7"] = featured[TARGET_COLUMN].shift(1).rolling(window=7).mean()
    featured["rolling_std_7"] = featured[TARGET_COLUMN].shift(1).rolling(window=7).std()

    featured = featured.dropna().reset_index(drop=True)
    return featured


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {DATE_COLUMN, TARGET_COLUMN}
    candidate_columns = [column for column in df.columns if column not in excluded]
    numeric_columns = df[candidate_columns].select_dtypes(include=["number", "bool"]).columns.tolist()
    return numeric_columns
