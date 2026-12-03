# TLS Certificate Expiry Runbook

## Purpose
Renew or replace an expiring or expired TLS certificate on public endpoints such as
`checkout.example.com` and `api.example.com`.

---

## Symptoms
- Alert: TLS_CERT_EXPIRING_SOON (fewer than 14 days left)
- Alert: TLS_CERT_EXPIRED
- Browsers show `NET::ERR_CERT_DATE_INVALID`
- Clients log `x509: certificate has expired or is not yet valid`
- Mobile app reports a sudden drop in successful API calls

---

## Diagnosis
1. Check the certificate served by the endpoint and its expiry date:
   `echo | openssl s_client -connect checkout.example.com:443 -servername checkout.example.com 2>/dev/null | openssl x509 -noout -dates -issuer`
2. Check the cert-manager Certificate resource in the cluster:
   `kubectl -n ingress get certificate checkout-tls -o wide`
3. If `READY` is False, inspect the order and challenge:
   `kubectl -n ingress describe certificaterequest -l cert-manager.io/certificate-name=checkout-tls`
4. A frequent cause is a failed ACME HTTP-01 challenge after an ingress or DNS change.

---

## Mitigation
1. Trigger a renewal by deleting the secret so cert-manager re-issues it:
   `kubectl -n ingress delete secret checkout-tls`
2. If ACME issuance keeps failing, install the emergency certificate stored in the
   vault path `secret/tls/emergency/checkout` and open a ticket with the security team.
3. After the new certificate is served, restart the ingress controller pods only if
   they keep serving the old certificate:
   `kubectl -n ingress rollout restart deployment ingress-nginx-controller`

---

## Verification
- `openssl s_client` shows the new `notAfter` date
- Error rate on mobile and web clients returns to baseline

## Escalation
- Slack: #security-oncall and #infra-oncall
