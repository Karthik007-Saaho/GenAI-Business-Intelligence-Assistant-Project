"""
Standalone script to train and evaluate the forecasting models outside of
the Streamlit app — useful for CI, debugging, or quick benchmarking.

Usage:
    python -m models.train_models
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from database.db_connector import load_sales_data  # noqa: E402
from models.forecasting import (  # noqa: E402
    get_weekly_revenue, train_and_compare, forecast_forward,
)


def main():
    print("Loading sales data...")
    df = load_sales_data()
    print(f"Loaded {len(df):,} rows spanning {df['sale_date'].min().date()} to {df['sale_date'].max().date()}")

    weekly = get_weekly_revenue(df)
    print(f"Aggregated to {len(weekly)} weekly periods.")

    best, results, feat = train_and_compare(weekly)

    print("\nModel comparison:")
    for r in sorted(results, key=lambda x: x.rmse):
        marker = " <-- selected" if r.name == best.name else ""
        print(f"  {r.name:20s} MAE={r.mae:10.2f}  RMSE={r.rmse:10.2f}  R2={r.r2:6.3f}{marker}")

    forecast = forecast_forward(best, feat, periods=12)
    print(f"\n12-week forward forecast using {best.name}:")
    print(forecast[["sale_date", "revenue"]].to_string(index=False))


if __name__ == "__main__":
    main()
