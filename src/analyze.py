"""Default rate by customer segment, computed in SQL with DuckDB.

DuckDB reads the Parquet file directly: no database to load first.

Run from the project root (after src.clean):
    python -m src.analyze
"""

import duckdb

from src.clean import CLEAN_PATH

# Each query returns: segment, number of clients, default rate (%).
QUERIES = {
    "Overall": """
        SELECT 'all clients' AS segment, COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
    """,
    "Repayment status in September 2005 (pay_1)": """
        SELECT CASE
                   WHEN pay_1 <= 0 THEN '0. paid on time'
                   WHEN pay_1 = 1  THEN '1. one month late'
                   WHEN pay_1 = 2  THEN '2. two months late'
                   ELSE                 '3. three months late or more'
               END AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
        GROUP BY segment ORDER BY segment
    """,
    "Number of late months out of 6": """
        SELECT (pay_1 > 0)::INT + (pay_2 > 0)::INT + (pay_3 > 0)::INT
             + (pay_4 > 0)::INT + (pay_5 > 0)::INT + (pay_6 > 0)::INT AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
        GROUP BY segment ORDER BY segment
    """,
    "Credit limit (quintiles, NT$)": """
        WITH ranked AS (
            SELECT *, NTILE(5) OVER (ORDER BY limit_bal) AS quintile
            FROM read_parquet($path)
        )
        SELECT 'Q' || quintile || ' (' || MIN(limit_bal) || '-' || MAX(limit_bal) || ')' AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM ranked
        GROUP BY quintile ORDER BY quintile
    """,
    "Age band": """
        SELECT CASE
                   WHEN age < 30 THEN '21-29'
                   WHEN age < 40 THEN '30-39'
                   WHEN age < 50 THEN '40-49'
                   ELSE               '50+'
               END AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
        GROUP BY segment ORDER BY segment
    """,
    "Education": """
        SELECT CASE education
                   WHEN 1 THEN '1. graduate school' WHEN 2 THEN '2. university'
                   WHEN 3 THEN '3. high school'     ELSE '4. others'
               END AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
        GROUP BY segment ORDER BY segment
    """,
    "Sex": """
        SELECT CASE sex WHEN 1 THEN 'male' ELSE 'female' END AS segment,
               COUNT(*) AS clients,
               ROUND(100 * AVG("default"), 1) AS default_rate_pct
        FROM read_parquet($path)
        GROUP BY segment ORDER BY segment
    """,
}


def default_rate_by_segment(sql: str, path: str = str(CLEAN_PATH)) -> list[tuple]:
    """Run one query and return its rows as (segment, clients, default_rate_pct)."""
    return duckdb.execute(sql, {"path": path}).fetchall()


def main() -> None:
    for title, sql in QUERIES.items():
        print(f"=== {title} ===")
        print(f"  {'segment':<34}{'clients':>8}{'default %':>11}")
        for segment, clients, rate in default_rate_by_segment(sql):
            print(f"  {str(segment):<34}{clients:>8,}{rate:>11}")
        print()


if __name__ == "__main__":
    main()
