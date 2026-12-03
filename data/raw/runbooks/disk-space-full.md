# Disk Space Full Runbook

## Purpose
Recover hosts where a filesystem is close to full. A full disk can stop logging,
crash databases and block deployments.

---

## Symptoms
- Alert: HOST_DISK_USAGE_CRITICAL (usage above 90% on any mount)
- Errors such as `No space left on device` in application or system logs
- Services fail to write temp files or PID files and refuse to start

---

## Diagnosis
1. Find which mount is full:
   `df -h`
2. Find the largest directories on that mount:
   `sudo du -xh /var --max-depth=2 | sort -rh | head -20`
3. Check for deleted files still held open by a process (space not released):
   `sudo lsof +L1`
4. Common culprits: `/var/log` growing because log rotation failed, old Docker
   images in `/var/lib/docker`, and core dumps in `/var/crash`.

---

## Mitigation
1. Force log rotation:
   `sudo logrotate -f /etc/logrotate.conf`
2. Remove unused Docker images and stopped containers:
   `docker system prune -af --filter "until=72h"`
3. If a process holds a deleted file, restart that process to release the space.
4. Compress or move old core dumps to object storage before deleting them; the
   payments team may need them for debugging.
5. Never delete files under `/var/lib/postgresql`. Escalate to the DBA on-call instead.

---

## Verification
- `df -h` shows usage below 75%
- Services can write logs again

## Escalation
- Slack: #infra-oncall
