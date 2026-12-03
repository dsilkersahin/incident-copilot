# Postmortem: Expired TLS Certificate on checkout.example.com — 2024-05-21

## Incident Summary
On 2024-05-21, the TLS certificate for checkout.example.com expired at 00:00 UTC.
Browsers blocked the checkout page and the mobile app could not complete payments
for 2 hours and 10 minutes.

## Impact
- Duration: 2 hours 10 minutes, during the night in Europe
- Nearly all web checkouts failed; mobile payment success dropped to 12%

## Detection
- No alert fired. The TLS_CERT_EXPIRING_SOON alert existed but was routed to a
  deprecated Slack channel.
- The incident was detected from customer complaints on social media.

## Root Cause
cert-manager failed to renew the certificate for three weeks because an ingress
change broke the ACME HTTP-01 challenge path. Renewal errors were logged but not alerted on.

## Resolution
1. Installed the emergency certificate from vault
2. Fixed the ingress rule for `/.well-known/acme-challenge/`
3. Deleted the TLS secret so cert-manager issued a fresh certificate

## Action Items
- [ ] Route TLS expiry alerts to PagerDuty, not only Slack
- [ ] Alert on cert-manager `READY=False` for more than 24 hours
- [ ] Add a synthetic check that validates the public certificate daily

## Follow-Up
- Owner: Infrastructure Team
