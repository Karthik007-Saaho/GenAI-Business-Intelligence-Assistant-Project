"""
GenAI Business Intelligence Assistant — Streamlit app.

Tabs:
  1. Dashboard      — auto-generated revenue / category / region charts
  2. Ask a Question — RAG-powered natural-language Q&A ("Why did revenue fall?")
  3. Forecast       — Random Forest vs Linear Regression sales prediction
  4. Recommendations — action items derived from the latest trend analysis
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import Config
from database.db_connector import load_sales_data
from analytics.trend_analysis import compare_periods, explain_trend, correlate_marketing_spend
from analytics.recommendations import generate_recommendations
from models.forecasting import get_weekly_revenue, train_and_compare, forecast_forward
from rag.retriever import answer_question
from utils.helpers import format_currency, format_pct

st.set_page_config(page_title=Config.APP_TITLE, page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def get_data():
    return load_sales_data()


def render_dashboard(df: pd.DataFrame):
    st.subheader("📊 Auto-Generated Dashboard")

    total_revenue = df["revenue"].sum()
    total_units = df["units_sold"].sum()
    avg_order_value = total_revenue / total_units if total_units else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Revenue", format_currency(total_revenue))
    c2.metric("Total Units Sold", f"{total_units:,.0f}")
    c3.metric("Avg. Revenue / Unit", format_currency(avg_order_value))

    monthly = df.copy()
    monthly["month"] = monthly["sale_date"].dt.to_period("M").astype(str)
    monthly_rev = monthly.groupby("month", as_index=False)["revenue"].sum()

    fig1 = px.line(monthly_rev, x="month", y="revenue", markers=True, title="Monthly Revenue Trend")
    st.plotly_chart(fig1, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        cat_rev = df.groupby("category", as_index=False)["revenue"].sum()
        fig2 = px.bar(cat_rev, x="category", y="revenue", title="Revenue by Category", color="category")
        st.plotly_chart(fig2, use_container_width=True)
    with col_b:
        region_rev = df.groupby("region_name", as_index=False)["revenue"].sum()
        fig3 = px.pie(region_rev, names="region_name", values="revenue", title="Revenue Share by Region")
        st.plotly_chart(fig3, use_container_width=True)


def render_qa(df: pd.DataFrame):
    st.subheader("💬 Ask a Business Question")
    st.caption(
        "Try: \"Why did revenue fall?\", \"Which category is underperforming?\", "
        "\"How did the East region do this quarter?\""
    )

    example_cols = st.columns(3)
    examples = ["Why did revenue fall?", "Which category is growing fastest?", "How did marketing spend affect sales?"]
    clicked = None
    for col, ex in zip(example_cols, examples):
        if col.button(ex, use_container_width=True):
            clicked = ex

    question = st.text_input("Your question:", value=clicked or "", placeholder="e.g. Why did revenue fall?")

    if st.button("Get Answer", type="primary") or clicked:
        if not question.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Analyzing data..."):
            try:
                summary = compare_periods(df, granularity="month", dimension="category")
                explanation = explain_trend(summary, dimension_label="category")
                spend_corr = correlate_marketing_spend(df, dimension="category")

                computed_context = (
                    f"Current period ({summary.current_period_label}) revenue: "
                    f"{format_currency(summary.current_revenue)}. "
                    f"Prior period ({summary.prior_period_label}) revenue: "
                    f"{format_currency(summary.prior_revenue)}. "
                    f"Change: {format_pct(summary.pct_change)}. "
                    f"Top detractors: {summary.top_detractors}. "
                    f"Top contributors: {summary.top_contributors}."
                )

                result = answer_question(question, computed_context, explanation)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Couldn't compute an answer: {exc}")
                return

        st.markdown("#### Answer")
        st.write(result["answer"])

        badge = "🧠 LLM-synthesized" if result["used_llm"] else "📐 Template-based (no LLM key configured)"
        st.caption(badge)

        if result["sources"]:
            with st.expander("Sources used"):
                for s in result["sources"]:
                    st.markdown(f"- {s}")

        with st.expander("Underlying trend chart"):
            monthly = df.copy()
            monthly["month"] = monthly["sale_date"].dt.to_period("M").astype(str)
            cat_monthly = monthly.groupby(["month", "category"], as_index=False)["revenue"].sum()
            fig = px.line(cat_monthly, x="month", y="revenue", color="category", markers=True)
            st.plotly_chart(fig, use_container_width=True)


def render_forecast(df: pd.DataFrame):
    st.subheader("🔮 Sales Forecast")
    st.caption("Random Forest vs Linear Regression, evaluated on a time-ordered holdout split.")

    weekly = get_weekly_revenue(df)

    try:
        best, results, feat = train_and_compare(weekly)
    except ValueError as exc:
        st.warning(str(exc))
        return

    cols = st.columns(len(results))
    for col, r in zip(cols, sorted(results, key=lambda x: x.rmse)):
        with col:
            st.metric(
                label=r.name + (" ⭐ (best)" if r.name == best.name else ""),
                value=f"RMSE {r.rmse:,.0f}",
                delta=f"R² {r.r2:.2f}",
            )
            st.caption(f"MAE: {format_currency(r.mae)}")

    horizon = st.slider("Forecast horizon (weeks)", min_value=4, max_value=26, value=12)
    forecast = forecast_forward(best, feat, periods=horizon)

    history_plot = weekly.copy()
    history_plot["type"] = "actual"
    combined = pd.concat([history_plot, forecast], ignore_index=True)

    fig = px.line(
        combined, x="sale_date", y="revenue", color="type",
        title=f"Revenue: Actuals + {horizon}-Week Forecast ({best.name})",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        forecast[["sale_date", "revenue"]].rename(
            columns={"sale_date": "Week Starting", "revenue": "Forecasted Revenue"}
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_recommendations(df: pd.DataFrame):
    st.subheader("✅ Recommended Actions")

    granularity = st.radio("Compare by:", ["month", "quarter"], horizontal=True)
    dimension = st.radio("Break down by:", ["category", "region_name"], horizontal=True)

    try:
        summary = compare_periods(df, granularity=granularity, dimension=dimension)
    except ValueError as exc:
        st.warning(str(exc))
        return

    spend_corr = correlate_marketing_spend(df, dimension=dimension)
    recs = generate_recommendations(summary, spend_corr)

    direction = "📈" if summary.pct_change >= 0 else "📉"
    st.markdown(
        f"{direction} Revenue {format_pct(summary.pct_change)} "
        f"({summary.prior_period_label} → {summary.current_period_label})"
    )

    for i, rec in enumerate(recs, start=1):
        st.markdown(f"**{i}.** {rec}")


def main():
    st.title(f"📊 {Config.APP_TITLE}")
    st.caption(
        "AI-driven business reporting — dashboards, trend explanations, forecasts, "
        "and action recommendations, all from natural-language questions."
    )

    if not Config.llm_available():
        st.info(
            "No LLM API key configured — running in template-based fallback mode. "
            "Add `ANTHROPIC_API_KEY` to your `.env` to enable full LLM-synthesized answers.",
            icon="ℹ️",
        )

    df = get_data()

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input(
            "Date range",
            value=(df["sale_date"].min().date(), df["sale_date"].max().date()),
        )
        categories = st.multiselect("Category", sorted(df["category"].unique()), default=list(df["category"].unique()))
        regions = st.multiselect("Region", sorted(df["region_name"].unique()), default=list(df["region_name"].unique()))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        df = df[(df["sale_date"].dt.date >= start) & (df["sale_date"].dt.date <= end)]
    df = df[df["category"].isin(categories) & df["region_name"].isin(regions)]

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Ask a Question", "Forecast", "Recommendations"])
    with tab1:
        render_dashboard(df)
    with tab2:
        render_qa(df)
    with tab3:
        render_forecast(df)
    with tab4:
        render_recommendations(df)


if __name__ == "__main__":
    main()
