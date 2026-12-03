# DNS Resolution Failures Runbook

## Purpose
Handle incidents where services in the cluster cannot resolve internal or external
hostnames.

---

## Symptoms
- Alert: COREDNS_ERRORS_HIGH (SERVFAIL rate above 1%)
- Application logs show `getaddrinfo EAI_AGAIN` or `no such host`
- Intermittent failures calling external APIs such as the payment gateway
- Timeouts that happen in bursts of about 5 seconds (the default DNS retry timeout)

---

## Diagnosis
1. Test resolution from a debug pod:
   `kubectl -n payments run dns-debug --rm -it --image=busybox:1.36 -- nslookup orders-db-primary`
2. Check CoreDNS pod health and logs:
   `kubectl -n kube-system logs -l k8s-app=kube-dns --tail=100`
3. Check whether CoreDNS pods are CPU throttled or hitting their limits.
4. High `ndots` settings cause many extra lookups for external names; check
   `/etc/resolv.conf` inside an application pod.

---

## Mitigation
1. Scale CoreDNS:
   `kubectl -n kube-system scale deployment coredns --replicas=6`
2. Restart CoreDNS if pods are unhealthy:
   `kubectl -n kube-system rollout restart deployment coredns`
3. For heavy external lookups, add a trailing dot to fully qualified hostnames in
   config (for example `api.paymentgateway.com.`) to skip search domains.

---

## Verification
- SERVFAIL rate below 0.1%
- No `EAI_AGAIN` errors for 15 minutes

## Escalation
- Slack: #infra-oncall
