# Payment Gateway Rate Limiting (HTTP 429) Runbook

## Purpose
Handle incidents where the external payment gateway rejects requests from
Service X with HTTP 429 Too Many Requests.

---

## Symptoms
- Alert: PAYMENT_GATEWAY_429_RATE_HIGH (more than 2% of gateway calls return 429)
- Service X logs show `upstream returned 429, retry-after=…`
- Payment authorizations fail during traffic peaks such as sales campaigns

---

## Diagnosis
1. Confirm the 429 rate and request volume on the "Payment Gateway" dashboard.
2. Check whether retries are amplifying traffic. Service X should use exponential
   backoff and respect the `Retry-After` header.
3. Compare the current request rate with the contracted limit of 1,500 requests per second.

---

## Mitigation
1. Enable the feature flag `payments.gateway_client_throttle` to cap outgoing calls at
   1,400 requests per second with a local token bucket.
2. Reduce retry attempts from 3 to 1 by setting `GATEWAY_MAX_RETRIES=1` in the
   Service X config map, then restart Service X following the Service X Restart Runbook.
3. Contact the payment gateway support line to request a temporary limit increase;
   the account manager contact is in the vendor page of the wiki.
4. Do not switch traffic to the backup gateway without approval from the Payments
   product owner; it has higher fees.

---

## Verification
- 429 rate below 0.5%
- Payment authorization success rate back above 98%

## Escalation
- Slack: #payments-oncall
