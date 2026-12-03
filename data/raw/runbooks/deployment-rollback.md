# Deployment Rollback Runbook

## Purpose
Roll back a bad release of any service in the `payments` namespace. Rolling back is
the preferred first action when an incident starts within 30 minutes of a deployment.

---

## When to Roll Back
- Error rate or latency regressed right after a deploy
- New pods are in CrashLoopBackOff
- A feature flag cannot isolate the faulty change

---

## Rollback Steps
1. Announce the rollback in #deployments with the service name and reason.
2. Find the previous revision:
   `helm -n payments history <release> --max 5`
3. Roll back to the last known good revision:
   `helm -n payments rollback <release> <revision> --wait --timeout 10m`
4. Watch the rollout:
   `kubectl -n payments rollout status deployment/<service>`
5. Freeze further deploys of the service by setting the `deploy-freeze` label
   in the deployment dashboard until the root cause is understood.

---

## Database Migrations
If the bad release included a database migration, do NOT roll back blindly.
Check whether the migration is backward compatible. Non-compatible migrations
need a forward fix approved by the DBA on-call.

---

## Verification
- Error rate and latency return to the pre-deploy baseline
- The running image tag matches the previous release

## Escalation
- Slack: #deployments and the owning team channel
