# Postmortem: Checkout Failures from Orders DB Connection Exhaustion — 2024-02-03

## Incident Summary
On 2024-02-03, checkout-api returned 503 errors for 41 minutes during the evening
traffic peak. The orders PostgreSQL primary rejected new connections with
`too many clients already`.

## Impact
- Duration: 41 minutes
- About 18% of checkout attempts failed
- Order confirmation emails were delayed by up to 1 hour

## Detection
- Alert: ORDERS_DB_POOL_SATURATED fired 6 minutes after the deploy
- Customer support reported failed checkouts at the same time

## Root Cause
A deployment of checkout-api raised the replica count from 12 to 24 through an
autoscaling change. Each pod opens 20 connections, so the fleet needed 480
connections while the database allowed 400. A reporting job also held sessions
`idle in transaction` for hours.

## Resolution
1. Scaled checkout-api back to 12 replicas
2. Terminated idle-in-transaction sessions older than 5 minutes
3. Moved the reporting job to the read replica

## Lessons Learned
- Autoscaling limits must account for database connection budgets
- Idle-in-transaction timeouts were not configured

## Action Items
- [ ] Introduce PgBouncer in transaction pooling mode (ticket ORD-882)
- [ ] Set `idle_in_transaction_session_timeout = 5min` on orders-db
- [ ] Cap checkout-api HPA max replicas at 16

## Follow-Up
- Owner: Orders Platform Team
