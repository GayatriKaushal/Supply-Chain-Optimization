from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATE_COLUMN = "date"
TARGET_COLUMN = "sales"

TEST_SIZE = 0.2

LEAD_TIME_DAYS = 7
SERVICE_LEVEL = 0.95

RANDOM_STATE = 42

MODEL_PARAMS = {
    "linear_regression": {},
    "random_forest": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "random_state": RANDOM_STATE,
    },
}
