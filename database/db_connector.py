"""
Database access layer.

Loads sales data either from a live MySQL database (if USE_MYSQL=true in .env)
or from the bundled sample CSV. Both paths return the same pandas DataFrame
schema so the rest of the app never needs to know which source was used.
"""
import pandas as pd
from config import Config

REQUIRED_COLUMNS = [
    "sale_date", "product_name", "category", "region_name",
    "units_sold", "unit_price", "revenue", "marketing_spend",
]


def _load_from_mysql() -> pd.DataFrame:
    import mysql.connector

    conn = mysql.connector.connect(
        host=Config.MYSQL_HOST,
        port=Config.MYSQL_PORT,
        user=Config.MYSQL_USER,
        password=Config.MYSQL_PASSWORD,
        database=Config.MYSQL_DATABASE,
    )
    query = """
        SELECT
            s.sale_date, p.product_name, p.category, r.region_name,
            s.units_sold, s.unit_price, s.revenue, s.marketing_spend
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        JOIN regions r ON s.region_id = r.region_id
        ORDER BY s.sale_date;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def _load_from_csv() -> pd.DataFrame:
    df = pd.read_csv(Config.SAMPLE_DATA_PATH, parse_dates=["sale_date"])
    return df


def load_sales_data() -> pd.DataFrame:
    """
    Returns a normalized sales DataFrame with columns:
    sale_date, product_name, category, region_name, units_sold,
    unit_price, revenue, marketing_spend
    """
    if Config.USE_MYSQL:
        try:
            df = _load_from_mysql()
        except Exception as exc:  # noqa: BLE001
            print(f"[db_connector] MySQL load failed ({exc}); falling back to CSV.")
            df = _load_from_csv()
    else:
        df = _load_from_csv()

    df["sale_date"] = pd.to_datetime(df["sale_date"])
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Sales data is missing required columns: {missing}")

    return df.sort_values("sale_date").reset_index(drop=True)


def run_custom_query(sql: str) -> pd.DataFrame:
    """Run an ad-hoc read-only SQL query against MySQL (only used when USE_MYSQL=true)."""
    if not Config.USE_MYSQL:
        raise RuntimeError("Custom SQL queries require USE_MYSQL=true and a live MySQL connection.")
    import mysql.connector

    conn = mysql.connector.connect(
        host=Config.MYSQL_HOST,
        port=Config.MYSQL_PORT,
        user=Config.MYSQL_USER,
        password=Config.MYSQL_PASSWORD,
        database=Config.MYSQL_DATABASE,
    )
    df = pd.read_sql(sql, conn)
    conn.close()
    return df
