# Orders DB Connection Pool Exhaustion Runbook

## Purpose
This runbook covers incidents where applications cannot obtain a connection to the
orders PostgreSQL database (orders-db) because the connection pool is exhausted.
Affected services are usually checkout-api and order-worker.

---

## Symptoms
- Alert: ORDERS_DB_POOL_SATURATED (pool usage above 95% for 5 minutes)
- Application logs contain `HikariPool-1 - Connection is not available, request timed out after 30000ms`
- PostgreSQL logs contain `FATAL: sorry, too many clients already`
- checkout-api p95 latency rises above 2 seconds and 503 responses increase

---

## Diagnosis
1. Check active connections per application on the primary:
   `psql -h orders-db-primary -U sre -c "SELECT application_name, state, count(*) FROM pg_stat_activity GROUP BY 1,2 ORDER BY 3 DESC;"`
2. Look for long-running or idle-in-transaction sessions:
   `psql -h orders-db-primary -U sre -c "SELECT pid, now() - xact_start AS age, state, query FROM pg_stat_activity WHERE state <> 'idle' ORDER BY age DESC LIMIT 20;"`
3. Compare against `max_connections` (currently 400) and the pool size per pod
   (checkout-api uses 20 connections per pod).
4. Check whether a recent deployment increased the replica count. More pods
   multiplied by pool size can exceed `max_connections`.

---

## Mitigation
1. Terminate sessions stuck in `idle in transaction` for more than 5 minutes:
   `psql -h orders-db-primary -U sre -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction' AND now() - xact_start > interval '5 minutes';"`
2. If a deployment scaled pods up, scale checkout-api back to the previous replica count:
   `kubectl -n payments scale deployment checkout-api --replicas=12`
3. If a single query pattern holds connections, enable the feature flag
   `orders.read_from_replica` to move read traffic to the replica.
4. Do NOT raise `max_connections` on the primary during an incident; it requires a
   restart and increases memory pressure.

---

## Verification
- Pool usage below 70% for 15 minutes
- No new `too many clients` errors in PostgreSQL logs
- checkout-api error rate back to baseline

## Escalation
- Slack: #orders-db-oncall
- DBA on-call via PagerDuty service "Orders DB"
