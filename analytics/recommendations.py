"""
Rule-based action recommendation engine.

Translates a TrendSummary (see trend_analysis.py) plus marketing-spend
correlation data into concrete, prioritized recommended actions.
"""
from analytics.trend_analysis import TrendSummary


def generate_recommendations(summary: TrendSummary, spend_correlation=None) -> list[str]:
    recs: list[str] = []

    if summary.pct_change < 0:
        if summary.top_detractors:
            worst_name, worst_pct, worst_delta = summary.top_detractors[0]
            recs.append(
                f"Investigate the {worst_pct}% decline in {worst_name} — it accounted for "
                f"${abs(worst_delta):,.0f} of the overall drop. Review pricing, stock levels, "
                f"and recent marketing changes for this segment."
            )

            if spend_correlation is not None:
                row = spend_correlation[spend_correlation.iloc[:, 0] == worst_name]
                if not row.empty and row["correlation"].iloc[0] is not None and row["correlation"].iloc[0] > 0.5:
                    recs.append(
                        f"Marketing spend and revenue are strongly correlated for {worst_name} "
                        f"(r={row['correlation'].iloc[0]:.2f}). Consider restoring ad spend for "
                        f"this segment to recover lost revenue."
                    )

        if summary.top_contributors:
            best_name, best_pct, best_delta = summary.top_contributors[0]
            recs.append(
                f"{best_name} grew {best_pct}% (${best_delta:,.0f}) this period — consider "
                f"reallocating a portion of underperforming budget toward this segment."
            )

        recs.append(
            "Set up an automated alert for month-over-month revenue drops greater than "
            "10% so this kind of dip is caught earlier next time."
        )
    else:
        recs.append(
            f"Revenue grew {summary.pct_change}% — identify which tactics drove "
            f"{summary.top_contributors[0][0] if summary.top_contributors else 'this growth'} "
            f"and consider scaling similar initiatives to other segments."
        )
        recs.append(
            "Document the current promotional/pricing strategy so it can be repeated "
            "in future periods."
        )

    return recs
