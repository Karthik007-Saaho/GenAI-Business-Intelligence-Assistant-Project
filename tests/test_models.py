"""
Basic unit tests for the forecasting and trend-analysis modules.
Run with: pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from analytics.trend_analysis import compare_periods, explain_trend  # noqa: E402
from models.forecasting import get_weekly_revenue, train_and_compare, forecast_forward  # noqa: E402


@pytest.fixture
def sample_df():
    dates = pd.date_range("2024-01-01", periods=120, freq="W")
    rng = np.random.default_rng(0)
    rows = []
    for d in dates:
        for cat in ["Electronics", "Apparel"]:
            revenue = 1000 + rng.normal(0, 50)
            rows.append({
                "sale_date": d,
                "product_name": "Test Product",
                "category": cat,
                "region_name": "North",
                "units_sold": 10,
                "unit_price": 100.0,
                "revenue": revenue,
                "marketing_spend": 50.0,
            })
    return pd.DataFrame(rows)


def test_weekly_aggregation(sample_df):
    weekly = get_weekly_revenue(sample_df)
    assert "sale_date" in weekly.columns
    assert "revenue" in weekly.columns
    assert len(weekly) == sample_df["sale_date"].nunique()


def test_train_and_compare_returns_valid_models(sample_df):
    weekly = get_weekly_revenue(sample_df)
    best, results, feat = train_and_compare(weekly)
    assert best.name in {"Linear Regression", "Random Forest"}
    assert len(results) == 2
    assert best.rmse >= 0


def test_forecast_forward_produces_expected_horizon(sample_df):
    weekly = get_weekly_revenue(sample_df)
    best, _, feat = train_and_compare(weekly)
    forecast = forecast_forward(best, feat, periods=6)
    assert len(forecast) == 6
    assert (forecast["revenue"] >= 0).all()


def test_compare_periods_and_explanation(sample_df):
    summary = compare_periods(sample_df, granularity="month", dimension="category")
    assert summary.current_revenue >= 0
    explanation = explain_trend(summary)
    assert isinstance(explanation, str)
    assert len(explanation) > 0
