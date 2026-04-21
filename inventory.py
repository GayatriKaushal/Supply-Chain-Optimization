from statistics import NormalDist

import numpy as np
import pandas as pd


def calculate_inventory_policy(
    forecast_series: pd.Series,
    lead_time_days: int,
    service_level: float,
) -> pd.DataFrame:
    if len(forecast_series) == 0:
        raise ValueError("Forecast series is empty. Inventory policy cannot be calculated.")

    average_daily_demand = float(forecast_series.mean())
    demand_std = float(forecast_series.std(ddof=1)) if len(forecast_series) > 1 else 0.0
    z_score = NormalDist().inv_cdf(service_level)

    safety_stock = z_score * demand_std * np.sqrt(lead_time_days)
    reorder_point = average_daily_demand * lead_time_days + safety_stock

    return pd.DataFrame(
        [
            {
                "average_daily_demand": round(average_daily_demand, 3),
                "demand_std": round(demand_std, 3),
                "lead_time_days": lead_time_days,
                "service_level": service_level,
                "z_score": round(z_score, 3),
                "safety_stock": round(float(safety_stock), 3),
                "reorder_point": round(float(reorder_point), 3),
            }
        ]
    )
