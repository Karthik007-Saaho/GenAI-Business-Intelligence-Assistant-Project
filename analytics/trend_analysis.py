"""
Trend detection & explanation.

Computes period-over-period revenue changes at the overall, category, and
region level, and identifies the biggest contributors to any swing — this is
what powers answers to questions like "Why did revenue fall?"
"""
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class TrendSummary:
    current_period_label: str
    prior_period_label: str
    current_revenue: float
    prior_revenue: float
    pct_change: float
    top_contributors: list = field(default_factory=list)   # [(dimension_value, pct_change, revenue_delta)]
    top_detractors: list = field(default_factory=list)


def _period_column(df: pd.DataFrame, granularity: str) -> pd.Series:
    if granularity == "month":
        return df["sale_date"].dt.to_period("M")
    if granularity == "quarter":
        return df["sale_date"].dt.to_period("Q")
    raise ValueError("granularity must be 'month' or 'quarter'")


def compare_periods(df: pd.DataFrame, granularity: str = "month", dimension: str = "category") -> TrendSummary:
    """
    Compares the most recent complete period to the one before it, broken
    down by `dimension` (e.g. 'category' or 'region_name'), and returns the
    biggest positive/negative contributors to the change.
    """
    data = df.copy()
    data["period"] = _period_column(data, granularity)

    period_totals = data.groupby("period")["revenue"].sum().sort_index()
    if len(period_totals) < 2:
        raise ValueError("Need at least two periods of data to compare trends.")

    current_period = period_totals.index[-1]
    prior_period = period_totals.index[-2]

    current_revenue = float(period_totals.loc[current_period])
    prior_revenue = float(period_totals.loc[prior_period])
    pct_change = ((current_revenue - prior_revenue) / prior_revenue * 100) if prior_revenue else 0.0

    breakdown = (
        data[data["period"].isin([current_period, prior_period])]
        .groupby(["period", dimension])["revenue"].sum()
        .unstack(level=0)
        .fillna(0)
    )
    breakdown.columns = ["prior", "current"] if breakdown.columns[0] == prior_period else ["current", "prior"]
    breakdown["delta"] = breakdown["current"] - breakdown["prior"]
    breakdown["pct_change"] = breakdown.apply(
        lambda r: (r["delta"] / r["prior"] * 100) if r["prior"] else 0.0, axis=1
    )
    breakdown = breakdown.sort_values("delta")

    detractors = [
        (idx, round(row["pct_change"], 1), round(row["delta"], 2))
        for idx, row in breakdown[breakdown["delta"] < 0].iterrows()
    ][:3]
    contributors = [
        (idx, round(row["pct_change"], 1), round(row["delta"], 2))
        for idx, row in breakdown[breakdown["delta"] > 0].sort_values("delta", ascending=False).iterrows()
    ][:3]

    return TrendSummary(
        current_period_label=str(current_period),
        prior_period_label=str(prior_period),
        current_revenue=current_revenue,
        prior_revenue=prior_revenue,
        pct_change=round(pct_change, 1),
        top_contributors=contributors,
        top_detractors=detractors,
    )


def explain_trend(summary: TrendSummary, dimension_label: str = "category") -> str:
    """Produces a deterministic, plain-English explanation (used as LLM fallback)."""
    direction = "increased" if summary.pct_change >= 0 else "decreased"
    lines = [
        f"Revenue {direction} by {abs(summary.pct_change)}% "
        f"({summary.prior_period_label} → {summary.current_period_label}), "
        f"from ${summary.prior_revenue:,.0f} to ${summary.current_revenue:,.0f}."
    ]

    if summary.top_detractors:
        worst = summary.top_detractors[0]
        lines.append(
            f"The biggest drag was {worst[0]} ({dimension_label}), which fell "
            f"{worst[1]}% (${abs(worst[2]):,.0f})."
        )
    if summary.top_contributors:
        best = summary.top_contributors[0]
        lines.append(
            f"The strongest gain came from {best[0]} ({dimension_label}), up "
            f"{best[1]}% (${best[2]:,.0f})."
        )
    return " ".join(lines)


def correlate_marketing_spend(df: pd.DataFrame, dimension: str = "category") -> pd.DataFrame:
    """
    Returns correlation between marketing spend and revenue per dimension value,
    useful for explaining whether a revenue drop coincided with reduced spend.
    """
    grouped = df.groupby(["sale_date", dimension]).agg(
        revenue=("revenue", "sum"), marketing_spend=("marketing_spend", "sum")
    ).reset_index()

    correlations = (
        grouped.groupby(dimension)
        .apply(lambda g: g["revenue"].corr(g["marketing_spend"]) if len(g) > 2 else None)
        .rename("correlation")
        .reset_index()
    )
    return correlations
