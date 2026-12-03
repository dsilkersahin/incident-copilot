# Postmortem: Delayed Order Confirmations from Kafka Consumer Lag — 2024-09-10

## Incident Summary
On 2024-09-10, during a marketing campaign, order-worker fell more than 2 million
messages behind on the `order-events` topic. Order confirmation emails and refunds
were delayed for up to 3 hours. No orders were lost.

## Impact
- Duration: 3 hours of degraded processing
- Confirmation emails delayed for about 140,000 customers
- Customer support tickets increased fourfold

## Detection
- Alert: ORDER_EVENTS_CONSUMER_LAG_HIGH fired, but the first responder assumed it
  would recover by itself and acknowledged it without action.

## Root Cause
A new enrichment step called a slow external address-validation API for each
message. Processing a batch of 500 records took longer than `max.poll.interval.ms`,
so consumers were kicked out of the group, causing a rebalance storm in which
almost no messages were processed.

## Resolution
1. Lowered `max.poll.records` from 500 to 100
2. Disabled the enrichment step with a feature flag
3. Scaled order-worker from 8 to 24 replicas to drain the backlog

## Lessons Learned
- Acknowledging an alert is not the same as mitigating it
- External calls inside consumers need timeouts and should be async

## Action Items
- [ ] Add a 2-second timeout to the address-validation client
- [ ] Escalate the lag alert automatically if lag is still increasing after 20 minutes
