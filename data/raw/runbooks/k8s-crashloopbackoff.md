# Kubernetes CrashLoopBackOff Runbook

## Purpose
Diagnose pods in the `payments` namespace that keep crashing and restarting.

---

## Symptoms
- Alert: KUBE_POD_CRASHLOOPING (restarts above 5 in 15 minutes)
- `kubectl get pods` shows `CrashLoopBackOff` status
- Reduced capacity for the affected deployment

---

## Diagnosis
1. List crashing pods and restart counts:
   `kubectl -n payments get pods --field-selector=status.phase!=Succeeded | grep -E "CrashLoopBackOff|Error"`
2. Read logs from the previous (crashed) container:
   `kubectl -n payments logs <pod> --previous`
3. Check the termination reason:
   `kubectl -n payments describe pod <pod> | grep -A5 "Last State"`
4. Interpret the exit code:
   - Exit code 137 with reason `OOMKilled`: the container exceeded its memory limit.
   - Exit code 1: application error at startup, often a missing secret or config value.
   - Liveness probe failures: the app starts but is killed because it is too slow to respond.

---

## Mitigation
1. OOMKilled: raise the memory limit in the Helm values by at most 50% and open a
   ticket to investigate a possible memory leak.
2. Missing config or secret: check that the secret exists:
   `kubectl -n payments get secret <secret-name>`
3. Liveness probe too strict: increase `initialDelaySeconds` in the deployment spec.
4. If the crash started right after a deployment, roll back (see the Deployment Rollback runbook).

---

## Verification
- Pod status `Running` with no new restarts for 15 minutes

## Escalation
- Slack: #payments-oncall
