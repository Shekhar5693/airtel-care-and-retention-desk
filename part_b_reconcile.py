import sqlite3
import pandas as pd
import numpy as np
import duckdb
import time

# Connect to the SQLite database
connection = sqlite3.connect("data/care.db")

# Load source data into pandas
plans = pd.read_csv("data/plans.csv")
agents = pd.read_csv("data/agents.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")

print("Data loaded successfully!")

print("Plans:", len(plans))
print("Agents:", len(agents))
print("Subscribers:", len(subscribers))
print("Tickets:", len(tickets))
print("Monthly usage:", len(monthly_usage))

print("\nDuckDB version:", duckdb.__version__)

# q02 SQLite result
q02_sql = pd.read_sql_query("""
    SELECT
        p.plan_id,
        COUNT(s.subscriber_id) AS subscribers,
        ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
        ROUND(
            100.0 * SUM(s.churned) / COUNT(s.subscriber_id),
            2
        ) AS churn_rate_pct
    FROM plans p
    INNER JOIN subscribers s
        ON p.plan_id = s.plan_id
    GROUP BY p.plan_id
    ORDER BY p.plan_id
""", connection)

# Pandas result
q02_pandas = (
    subscribers
    .groupby("plan_id")
    .agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churned_count=("churned", "sum")
    )
    .reset_index()
)

q02_pandas["avg_charges_inr"] = (
    q02_pandas["avg_charges_inr"].round(2)
)

q02_pandas["churn_rate_pct"] = (
    100 * q02_pandas["churned_count"]
    / q02_pandas["subscribers"]
).round(2)

q02_pandas = q02_pandas[
    ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]
].sort_values("plan_id").reset_index(drop=True)

# Compare results
q02_match = (
    q02_sql["plan_id"].equals(q02_pandas["plan_id"])
    and q02_sql["subscribers"].equals(q02_pandas["subscribers"])
    and np.isclose(
        q02_sql["avg_charges_inr"],
        q02_pandas["avg_charges_inr"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
    and np.isclose(
        q02_sql["churn_rate_pct"],
        q02_pandas["churn_rate_pct"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
)

print("\nq02 SQLite result:")
print(q02_sql)

print("\nq02 Pandas result:")
print(q02_pandas)

print("\nq02 match:", q02_match)

# q03 SQLite result
q03_sql = pd.read_sql_query("""
    SELECT
        p.plan_id,
        p.plan_name,
        COUNT(s.subscriber_id) AS subscribers
    FROM plans p
    LEFT JOIN subscribers s
        ON p.plan_id = s.plan_id
    GROUP BY p.plan_id, p.plan_name
    ORDER BY p.plan_id
""", connection)

# Pandas result
q03_pandas = (
    plans
    .merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="plan_id",
        how="left"
    )
    .groupby(["plan_id", "plan_name"], as_index=False)
    .agg(subscribers=("subscriber_id", "count"))
    .sort_values("plan_id")
    .reset_index(drop=True)
)

# Compare results
q03_match = (
    q03_sql[["plan_id", "plan_name", "subscribers"]].equals(
        q03_pandas[["plan_id", "plan_name", "subscribers"]]
    )
)

print("\nq03 SQLite result:")
print(q03_sql)

print("\nq03 Pandas result:")
print(q03_pandas)

print("\nq03 match:", q03_match)

# q05 SQLite result
q05_sql = pd.read_sql_query("""
    WITH
    billing AS (
        SELECT DISTINCT subscriber_id
        FROM tickets
        WHERE category = 'billing'
    ),
    router AS (
        SELECT DISTINCT subscriber_id
        FROM tickets
        WHERE category = 'router'
    ),
    combined_all AS (
        SELECT subscriber_id FROM billing
        UNION ALL
        SELECT subscriber_id FROM router
    ),
    combined_unique AS (
        SELECT subscriber_id FROM billing
        UNION
        SELECT subscriber_id FROM router
    ),
    common_subscribers AS (
        SELECT subscriber_id FROM billing
        INTERSECT
        SELECT subscriber_id FROM router
    ),
    billing_only AS (
        SELECT subscriber_id FROM billing
        EXCEPT
        SELECT subscriber_id FROM router
    )
    SELECT
        (SELECT COUNT(*) FROM combined_all) AS union_all_count,
        (SELECT COUNT(*) FROM combined_unique) AS union_count,
        (SELECT COUNT(*) FROM common_subscribers) AS intersect_count,
        (SELECT COUNT(*) FROM billing_only) AS except_count
""", connection)

# Python sets
billing_set = set(
    tickets.loc[
        tickets["category"] == "billing", "subscriber_id"
    ].unique()
)

router_set = set(
    tickets.loc[
        tickets["category"] == "router", "subscriber_id"
    ].unique()
)

q05_pandas = {
    "union_all_count": len(billing_set) + len(router_set),
    "union_count": len(billing_set | router_set),
    "intersect_count": len(billing_set & router_set),
    "except_count": len(billing_set - router_set)
}

# Compare results
q05_match = all(
    int(q05_sql.iloc[0][column]) == q05_pandas[column]
    for column in q05_pandas
)

print("\nq05 SQLite result:")
print(q05_sql)

print("\nq05 Python set result:")
print(q05_pandas)

print("\nq05 match:", q05_match)

# q07 SQLite result
q07_sql = pd.read_sql_query("""
    WITH ranked_subscribers AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
    FROM ranked_subscribers
    WHERE row_num <= 3
    ORDER BY city, row_num
""", connection)

# Pandas result
q07_pandas = subscribers[
    ["city", "subscriber_id", "monthly_charges_inr"]
].copy()

# ROW_NUMBER: charges descending, subscriber_id ascending
q07_pandas = q07_pandas.sort_values(
    ["city", "monthly_charges_inr", "subscriber_id"],
    ascending=[True, False, True]
).reset_index(drop=True)

q07_pandas["row_num"] = (
    q07_pandas.groupby("city").cumcount() + 1
)

# RANK: ties receive the same rank, with gaps
q07_pandas["rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
    .astype(int)
)

# DENSE_RANK: ties receive the same rank, without gaps
q07_pandas["dense_rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
    .astype(int)
)

# Average charges per city
q07_pandas["city_avg_charges_inr"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .transform("mean")
    .round(2)
)

# Keep top three per city
q07_pandas = q07_pandas[
    q07_pandas["row_num"] <= 3
].copy()

q07_pandas = q07_pandas[
    [
        "city",
        "subscriber_id",
        "monthly_charges_inr",
        "row_num",
        "rnk",
        "dense_rnk",
        "city_avg_charges_inr"
    ]
].reset_index(drop=True)

# Compare results
integer_columns = ["row_num", "rnk", "dense_rnk"]
numeric_columns = [
    "monthly_charges_inr",
    "city_avg_charges_inr"
]

q07_match = (
    q07_sql[["city", "subscriber_id"]].equals(
        q07_pandas[["city", "subscriber_id"]]
    )
    and all(
        q07_sql[col].equals(q07_pandas[col])
        for col in integer_columns
    )
    and all(
        np.isclose(
            q07_sql[col],
            q07_pandas[col],
            atol=0.01 + 1e-9,
            rtol=0
        ).all()
        for col in numeric_columns
    )
)

print("\nq07 SQLite rows:", len(q07_sql))
print("q07 Pandas rows:", len(q07_pandas))
print("\nFirst 5 SQLite rows:")
print(q07_sql.head())
print("\nFirst 5 Pandas rows:")
print(q07_pandas.head())
print("\nq07 match:", q07_match)

# q08 SQLite result
q08_sql = pd.read_sql_query("""
    WITH usage_with_previous AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
            ) AS previous_month_usage,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS usage_3m_avg_gb
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        ROUND(data_gb, 2) AS usage_oct_gb,
        ROUND(previous_month_usage, 2) AS usage_sep_gb,
        ROUND(
            100.0 * (data_gb - previous_month_usage)
            / NULLIF(previous_month_usage, 0), 2
        ) AS usage_change_pct,
        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM usage_with_previous
    WHERE month = '2026-10'
    ORDER BY subscriber_id
""", connection)

# Pandas result
q08_pandas = monthly_usage.copy()

q08_pandas = q08_pandas.sort_values(
    ["subscriber_id", "month"]
).reset_index(drop=True)

# Previous month's usage
q08_pandas["previous_month_usage"] = (
    q08_pandas.groupby("subscriber_id")["data_gb"].shift(1)
)

# Three-month moving average
q08_pandas["usage_3m_avg_gb"] = (
    q08_pandas.groupby("subscriber_id")["data_gb"]
    .transform(
        lambda values: values.rolling(window=3, min_periods=1).mean()
    )
)

# Keep October records
q08_pandas = q08_pandas[
    q08_pandas["month"] == "2026-10"
].copy()

# Calculate percentage change
q08_pandas["usage_change_pct"] = (
    100 * (
        q08_pandas["data_gb"] - q08_pandas["previous_month_usage"]
    ) / q08_pandas["previous_month_usage"]
)

# Round output columns
q08_pandas["usage_oct_gb"] = q08_pandas["data_gb"].round(2)
q08_pandas["usage_sep_gb"] = (
    q08_pandas["previous_month_usage"].round(2)
)
q08_pandas["usage_change_pct"] = (
    q08_pandas["usage_change_pct"].round(2)
)
q08_pandas["usage_3m_avg_gb"] = (
    q08_pandas["usage_3m_avg_gb"].round(2)
)

q08_pandas = q08_pandas[
    [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]
].sort_values("subscriber_id").reset_index(drop=True)

# Compare results
q08_match = (
    q08_sql["subscriber_id"].equals(q08_pandas["subscriber_id"])
    and all(
        np.isclose(
            q08_sql[col],
            q08_pandas[col],
            atol=0.01 + 1e-9,
            rtol=0,
            equal_nan=True
        ).all()
        for col in [
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    )
)

print("\nq08 SQLite rows:", len(q08_sql))
print("q08 Pandas rows:", len(q08_pandas))
print("\nFirst 5 SQLite rows:")
print(q08_sql.head())
print("\nFirst 5 Pandas rows:")
print(q08_pandas.head())
print("\nq08 match:", q08_match)

# Register pandas DataFrame with DuckDB
duckdb.register("subscribers_df", subscribers)

# Execute q07 using DuckDB
q07_duckdb = duckdb.sql("""
    WITH ranked_subscribers AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers_df
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
    FROM ranked_subscribers
    WHERE row_num <= 3
    ORDER BY city, row_num
""").df()

# Compare results
q07_duckdb_match = (
    q07_sql[["city", "subscriber_id"]].equals(
        q07_duckdb[["city", "subscriber_id"]]
    )
    and all(
        q07_sql[col].equals(q07_duckdb[col])
        for col in ["row_num", "rnk", "dense_rnk"]
    )
    and all(
        np.isclose(
            q07_sql[col],
            q07_duckdb[col],
            atol=0.01 + 1e-9,
            rtol=0
        ).all()
        for col in [
            "monthly_charges_inr",
            "city_avg_charges_inr"
        ]
    )
)

print("\nq07 DuckDB rows:", len(q07_duckdb))
print("\nFirst 5 DuckDB rows:")
print(q07_duckdb.head())
print("\nq07 SQLite vs DuckDB match:", q07_duckdb_match)

reconciliation_results = [
    {
        "query": "q02",
        "engine": "pandas",
        "rows_sql": len(q02_sql),
        "rows_other": len(q02_pandas),
        "match": q02_match
    },
    {
        "query": "q03",
        "engine": "pandas",
        "rows_sql": len(q03_sql),
        "rows_other": len(q03_pandas),
        "match": q03_match
    },
    {
        "query": "q05",
        "engine": "pandas",
        "rows_sql": 1,
        "rows_other": 1,
        "match": q05_match
    },
    {
        "query": "q07",
        "engine": "pandas",
        "rows_sql": len(q07_sql),
        "rows_other": len(q07_pandas),
        "match": q07_match
    },
    {
        "query": "q08",
        "engine": "pandas",
        "rows_sql": len(q08_sql),
        "rows_other": len(q08_pandas),
        "match": q08_match
    },
    {
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(q07_sql),
        "rows_other": len(q07_duckdb),
        "match": q07_duckdb_match
    }
]

reconciliation_df = pd.DataFrame(reconciliation_results)

reconciliation_df.to_csv(
    "outputs/sql_pandas_reconciliation.csv",
    index=False
)

print("\nReconciliation results:")
print(reconciliation_df)

print("\nSaved: outputs/sql_pandas_reconciliation.csv")

q01_unpaged = pd.read_sql_query("""
    SELECT
        subscriber_id,
        name,
        city,
        monthly_charges_inr
    FROM subscribers
    WHERE city IN ('Delhi', 'Pune')
      AND monthly_charges_inr BETWEEN 600 AND 900
      AND name LIKE 'A%'
    ORDER BY monthly_charges_inr DESC, subscriber_id ASC
""", connection)

q01_count = len(q01_unpaged)

with open("outputs/q01_unpaged_rows.txt", "w") as file:
    file.write(str(q01_count))

print("\nq01 unpaged rows:", q01_count)
print("Saved: outputs/q01_unpaged_rows.txt")

def measure_time(function, repeats=5):
    """Return average execution time in seconds."""
    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        function()
        end = time.perf_counter()

        timings.append(end - start)

    return sum(timings) / len(timings)


# SQLite q07 and q08
q07_sql_query = """
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT *
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num
"""

q08_sql_query = """
WITH usage_with_previous AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT *
FROM usage_with_previous
WHERE month = '2026-10'
ORDER BY subscriber_id
"""


# Pandas q07
def pandas_q07():
    df = subscribers.copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df["row_num"] = df.groupby("city").cumcount() + 1

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
    )

    return df[df["row_num"] <= 3]


# Pandas q08
def pandas_q08():
    df = monthly_usage.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    grouped = df.groupby("subscriber_id")["data_gb"]

    df["previous_month_usage"] = grouped.shift(1)

    df["usage_3m_avg_gb"] = (
        grouped.transform(
            lambda values: values.rolling(3, min_periods=1).mean()
        )
    )

    return df[df["month"] == "2026-10"]


# DuckDB q07
def duckdb_q07():
    return duckdb.sql("""
        WITH ranked_subscribers AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (
                    PARTITION BY city
                ) AS city_avg_charges_inr
            FROM subscribers_df
        )
        SELECT *
        FROM ranked_subscribers
        WHERE row_num <= 3
        ORDER BY city, row_num
    """).df()


# DuckDB q08
duckdb.register("monthly_usage_df", monthly_usage)

def duckdb_q08():
    return duckdb.sql("""
        WITH usage_with_previous AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS previous_month_usage,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb
            FROM monthly_usage_df
        )
        SELECT *
        FROM usage_with_previous
        WHERE month = '2026-10'
        ORDER BY subscriber_id
    """).df()


# Measure all six combinations
engine_results = [
    {
        "engine": "sqlite",
        "query": "q07",
        "seconds": measure_time(
            lambda: connection.execute(q07_sql_query).fetchall()
        )
    },
    {
        "engine": "sqlite",
        "query": "q08",
        "seconds": measure_time(
            lambda: connection.execute(q08_sql_query).fetchall()
        )
    },
    {
        "engine": "pandas",
        "query": "q07",
        "seconds": measure_time(pandas_q07)
    },
    {
        "engine": "pandas",
        "query": "q08",
        "seconds": measure_time(pandas_q08)
    },
    {
        "engine": "duckdb",
        "query": "q07",
        "seconds": measure_time(duckdb_q07)
    },
    {
        "engine": "duckdb",
        "query": "q08",
        "seconds": measure_time(duckdb_q08)
    }
]

engine_comparison = pd.DataFrame(engine_results)

engine_comparison.to_csv(
    "outputs/engine_comparison.csv",
    index=False
)

print("\nEngine comparison:")
print(engine_comparison)

print("\nSaved: outputs/engine_comparison.csv")

q09_sql = """
WITH ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_with_previous AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
),
usage_summary AS (
    SELECT
        subscriber_id,
        ROUND(
            100.0 * (data_gb - previous_month_usage)
            / NULLIF(previous_month_usage, 0), 2
        ) AS usage_change_pct,
        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM usage_with_previous
    WHERE month = '2026-10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ts.tickets_90d,
    ts.avg_resolution_hours,
    hp.high_priority_tickets,
    us.usage_change_pct,
    us.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
JOIN plans p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_summary ts
    ON s.subscriber_id = ts.subscriber_id
LEFT JOIN high_priority_summary hp
    ON s.subscriber_id = hp.subscriber_id
LEFT JOIN usage_summary us
    ON s.subscriber_id = us.subscriber_id
ORDER BY s.subscriber_id
"""

feature_df = pd.read_sql_query(q09_sql, connection)

feature_df.to_csv(
    "outputs/subscriber_features.csv",
    index=False
)

print("\nFeature table rows:", len(feature_df))
print("Feature table columns:", len(feature_df.columns))
print("First row:")
print(feature_df.iloc[0].to_list())

print("\nTickets total:", feature_df["tickets_90d"].sum())
print("Tickets empty:", feature_df["tickets_90d"].isna().sum())

print(
    "High priority total:",
    feature_df["high_priority_tickets"].sum()
)
print(
    "High priority empty:",
    feature_df["high_priority_tickets"].isna().sum()
)

print(
    "Average resolution empty:",
    feature_df["avg_resolution_hours"].isna().sum()
)

print("Churned total:", feature_df["churned"].sum())
print("\nSaved: outputs/subscriber_features.csv")

# Verify q09 acceptance checks
features = pd.read_csv("outputs/subscriber_features.csv")

print("\nHigh-priority tickets total:",
      features["high_priority_tickets"].sum(skipna=True))

print("Empty high-priority ticket rows:",
      features["high_priority_tickets"].isna().sum())

print("\nChurned subscribers total:",
      features["churned"].sum())

print("\nFeature table columns:")
print(features.columns.tolist())

print("\nFirst feature row:")
print(features.iloc[0].to_dict())

connection.close()
