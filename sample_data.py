from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, RANDOM_STATE


def create_sample_dataset(output_path: Path | None = None, n_days: int = 730) -> Path:
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range(start="2023-01-01", periods=n_days, freq="D")

    trend = np.linspace(80, 130, n_days)
    weekly = 12 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    yearly = 18 * np.sin(2 * np.pi * np.arange(n_days) / 365.25)
    noise = rng.normal(0, 6, n_days)

    sales = trend + weekly + yearly + noise
    sales = np.clip(np.round(sales), 5, None).astype(int)

    df = pd.DataFrame(
        {
            "date": dates,
            "sales": sales,
            "product": "Product_A",
            "store": "Store_1",
        }
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    final_path = output_path or DATA_DIR / "sample_sales_data.csv"
    df.to_csv(final_path, index=False)
    return final_path
