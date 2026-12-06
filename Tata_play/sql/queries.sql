
SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.churned
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_inr
    FROM recharges AS r
    INNER JOIN subscribers AS s
        ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    city,
    subscriber_id,
    ROUND(total_successful_inr, 2) AS total_successful_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_successful_inr DESC) AS rank_val,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_successful_inr DESC) AS dense_rank_val,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_successful_inr DESC, subscriber_id ASC) AS row_num_val
FROM subscriber_totals
ORDER BY city ASC, total_successful_inr DESC, subscriber_id ASC;



SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
