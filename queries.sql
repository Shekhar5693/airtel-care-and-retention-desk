-- q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY
    monthly_charges_inr DESC,
    subscriber_id ASC
LIMIT 10 OFFSET 5;

-- q02_plan_summary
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
ORDER BY p.plan_id;

-- q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY p.plan_id;

-- q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name,
    a.city
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- q05_set_operations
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
    (SELECT COUNT(*) FROM billing_only) AS except_count;

-- q06_slow_billing_subscribers
WITH subscriber_billing_avg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_billing_avg AS (
    SELECT AVG(resolution_hours) AS overall_avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
)
SELECT
    s.subscriber_id,
    s.n_tickets,
    ROUND(s.avg_hours, 2) AS avg_hours
FROM subscriber_billing_avg s
WHERE s.avg_hours > (
    SELECT overall_avg_hours
    FROM overall_billing_avg
)
ORDER BY
    s.avg_hours DESC,
    s.subscriber_id ASC
LIMIT 5;

-- q07_top_per_city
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
ORDER BY city, row_num;

-- q08_usage_trend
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
        / NULLIF(previous_month_usage, 0),
        2
    ) AS usage_change_pct,
    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_with_previous
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- q09_features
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
ORDER BY s.subscriber_id;