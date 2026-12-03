# Kafka Consumer Lag Runbook

## Purpose
Handle incidents where consumers of the `order-events` Kafka topic fall behind.
High lag delays order confirmations, refunds and email notifications.

---

## Symptoms
- Alert: ORDER_EVENTS_CONSUMER_LAG_HIGH (lag above 50,000 messages for 10 minutes)
- Customers report missing order confirmation emails
- order-worker pods show high CPU or frequent rebalances in logs:
  `Revoking previously assigned partitions` repeated every few seconds

---

## Diagnosis
1. Check lag per partition for the consumer group:
   `kafka-consumer-groups --bootstrap-server kafka-01:9092 --describe --group order-worker`
2. If lag is concentrated on one partition, suspect a poison message or a hot key.
3. If lag grows on all partitions, consumers are too slow or too few.
4. Check for rebalance storms: frequent rebalances usually mean consumers exceed
   `max.poll.interval.ms` (300000 ms) while processing a batch.

---

## Mitigation
1. Scale consumers, up to the number of partitions (order-events has 24 partitions):
   `kubectl -n payments scale deployment order-worker --replicas=24`
2. For rebalance storms, lower `max.poll.records` from 500 to 100 through the
   config map `order-worker-config` and restart the deployment:
   `kubectl -n payments rollout restart deployment order-worker`
3. For a poison message, skip the offset after copying the message to the
   dead-letter topic `order-events-dlq`. Get approval from the Orders team first.
4. Never reset the consumer group to `latest`; this silently drops unprocessed orders.

---

## Verification
- Lag decreasing steadily on all partitions
- Rebalance messages stop appearing in order-worker logs
- Email notification backlog clears within 30 minutes

## Escalation
- Slack: #orders-oncall
- Kafka platform team: #kafka-platform
