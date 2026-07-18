"""
Static business knowledge base used as retrieval context for the RAG pipeline.

In a production system these documents would come from a data warehouse,
Confluence/Notion export, or prior BI report archive. Here we bundle a small
set of illustrative KPI definitions and analyst notes so the retriever has
something meaningful to match against out of the box.
"""

DOCUMENTS = [
    {
        "id": "kpi_revenue",
        "title": "KPI Definition: Revenue",
        "text": (
            "Revenue is calculated as units sold multiplied by unit price, "
            "summed across all products and regions for the selected period. "
            "It excludes returns and taxes."
        ),
    },
    {
        "id": "kpi_marketing_spend",
        "title": "KPI Definition: Marketing Spend",
        "text": (
            "Marketing spend represents the total paid media and promotional "
            "budget allocated to a product category or region in a given period. "
            "It is tracked separately from cost of goods sold."
        ),
    },
    {
        "id": "note_electronics_q1_2025",
        "title": "Analyst Note: Electronics Category, Q1 2025",
        "text": (
            "In March 2025 the Electronics category marketing budget was cut by "
            "roughly 50% as part of a temporary reallocation toward Home & Garden "
            "for the spring campaign. This coincided with a noticeable slowdown in "
            "Electronics unit sales across all regions that month."
        ),
    },
    {
        "id": "note_seasonality",
        "title": "Analyst Note: Seasonality Patterns",
        "text": (
            "Historical sales data shows a recurring seasonal pattern: revenue "
            "tends to peak in November and December due to holiday shopping, and "
            "dips in January and February across nearly all product categories."
        ),
    },
    {
        "id": "note_regional_performance",
        "title": "Analyst Note: Regional Performance",
        "text": (
            "The North and West regions have historically outperformed South and "
            "East in Electronics sales, likely due to higher urban population "
            "density and stronger e-commerce logistics coverage."
        ),
    },
    {
        "id": "glossary_forecast",
        "title": "Glossary: Forecast vs Actual",
        "text": (
            "A forecast is a model-generated projection of future revenue based on "
            "historical patterns. It should not be treated as a guarantee — it is "
            "most reliable over short horizons (1-3 periods) and becomes less "
            "certain further into the future."
        ),
    },
    {
        "id": "note_apparel_growth",
        "title": "Analyst Note: Apparel Category Growth",
        "text": (
            "Apparel has shown consistent quarter-over-quarter growth since 2024, "
            "driven primarily by the Running Shoes product line, which benefited "
            "from an influencer marketing campaign launched in early 2024."
        ),
    },
]


def get_documents():
    return DOCUMENTS
