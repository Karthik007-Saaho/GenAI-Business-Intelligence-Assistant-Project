"""
Sales forecasting models.

Trains and compares a Linear Regression baseline against a Random Forest
Regressor on time-aggregated revenue data, then produces a forward forecast
using whichever model performs better on a held-out (time-ordered) split.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ModelResult:
    name: str
    mae: float
    rmse: float
    r2: float
    model: object


def _build_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Turns a weekly revenue series into a supervised-learning feature frame:
    time index, week-of-year (seasonality), lag-1, lag-4 (prior month), rolling mean.
    """
    df = weekly.copy().reset_index(drop=True)
    df["t"] = np.arange(len(df))
    df["week_of_year"] = df["sale_date"].dt.isocalendar().week.astype(int)
    df["lag_1"] = df["revenue"].shift(1)
    df["lag_4"] = df["revenue"].shift(4)
    df["rolling_mean_4"] = df["revenue"].shift(1).rolling(4).mean()
    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLS = ["t", "week_of_year", "lag_1", "lag_4", "rolling_mean_4"]


def _time_split(df: pd.DataFrame, test_frac: float = 0.2):
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def _evaluate(name, model, X_train, y_train, X_test, y_test) -> ModelResult:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    return ModelResult(name=name, mae=mae, rmse=rmse, r2=r2, model=model)


def train_and_compare(weekly_revenue: pd.DataFrame):
    """
    weekly_revenue: DataFrame with columns ['sale_date', 'revenue'] aggregated to weekly grain.
    Returns (best_result, all_results, feature_frame)
    """
    feat = _build_features(weekly_revenue)
    if len(feat) < 10:
        raise ValueError("Not enough historical periods to train a forecasting model (need >= 10 weeks).")

    train_df, test_df = _time_split(feat)
    X_train, y_train = train_df[FEATURE_COLS], train_df["revenue"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["revenue"]

    results = [
        _evaluate("Linear Regression", LinearRegression(), X_train, y_train, X_test, y_test),
        _evaluate(
            "Random Forest",
            RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42),
            X_train, y_train, X_test, y_test,
        ),
    ]

    # Lower RMSE wins
    best = min(results, key=lambda r: r.rmse)
    return best, results, feat


def forecast_forward(best_result: ModelResult, feat: pd.DataFrame, periods: int = 12) -> pd.DataFrame:
    """
    Iteratively forecasts `periods` weeks forward using the trained model,
    feeding each prediction back in as a lag feature for the next step.
    """
    history = feat.copy()
    last_date = history["sale_date"].iloc[-1]
    model = best_result.model

    forecasts = []
    for i in range(1, periods + 1):
        next_date = last_date + pd.Timedelta(weeks=i)
        t = history["t"].iloc[-1] + 1
        week_of_year = next_date.isocalendar()[1]
        lag_1 = history["revenue"].iloc[-1]
        lag_4 = history["revenue"].iloc[-4] if len(history) >= 4 else lag_1
        rolling_mean_4 = history["revenue"].iloc[-4:].mean()

        X_next = pd.DataFrame([{
            "t": t, "week_of_year": week_of_year,
            "lag_1": lag_1, "lag_4": lag_4, "rolling_mean_4": rolling_mean_4,
        }])
        pred = float(model.predict(X_next[FEATURE_COLS])[0])
        pred = max(0.0, pred)

        forecasts.append({"sale_date": next_date, "revenue": pred, "type": "forecast"})
        history = pd.concat(
            [history, pd.DataFrame([{**X_next.iloc[0].to_dict(), "sale_date": next_date, "revenue": pred}])],
            ignore_index=True,
        )

    return pd.DataFrame(forecasts)


def get_weekly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates the raw sales DataFrame to a weekly total-revenue series."""
    weekly = (
        df.groupby("sale_date", as_index=False)["revenue"]
        .sum()
        .sort_values("sale_date")
        .reset_index(drop=True)
    )
    return weekly
