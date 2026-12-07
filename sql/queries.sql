SELECT p.plan_name,
       SUM(r.amount_inr) AS revenue_inr,
       AVG(r.amount_inr) AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN (
    SELECT recharge_id, subscriber_id
    FROM recharges
    WHERE status = 'success'
) ok ON s.subscriber_id = ok.subscriber_id
WHERE ok.recharge_id IS NULL
ORDER BY s.subscriber_id;

SELECT city, subscriber_id, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC) AS rank_no,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank_no,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_no
FROM (
    SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_inr
    FROM subscribers s
    INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
) totals
ORDER BY city, row_no;

SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
