# Redis Session Cache High Latency and Evictions Runbook

## Purpose
Handle incidents on `session-cache` (Redis), which stores user sessions and cart
data for checkout. When Redis is slow or evicts keys, users get logged out or lose carts.

---

## Symptoms
- Alert: SESSION_CACHE_LATENCY_HIGH (p99 command latency above 20 ms)
- Alert: SESSION_CACHE_EVICTIONS (evicted_keys increasing)
- Users report being logged out unexpectedly or empty shopping carts
- checkout-api logs show `RedisTimeoutException`

---

## Diagnosis
1. Check memory usage and eviction policy:
   `redis-cli -h session-cache INFO memory | grep -E "used_memory_human|maxmemory_human|maxmemory_policy"`
2. Check eviction and hit statistics:
   `redis-cli -h session-cache INFO stats | grep -E "evicted_keys|keyspace_hits|keyspace_misses"`
3. Look for slow commands such as `KEYS *` or large `HGETALL` calls:
   `redis-cli -h session-cache SLOWLOG GET 20`
4. Check for big keys:
   `redis-cli -h session-cache --bigkeys`

---

## Mitigation
1. If a client is running `KEYS *`, find it via `CLIENT LIST` and kill it:
   `redis-cli -h session-cache CLIENT KILL ID <client-id>`
2. If memory is full, raise `maxmemory` temporarily on the managed instance
   (up to 80% of the node memory) through the cloud console.
3. Make sure `maxmemory-policy` is `volatile-lru` so that only keys with a TTL are evicted.
4. Do not run `FLUSHALL` on session-cache; it logs out every user.

---

## Verification
- p99 latency below 5 ms
- `evicted_keys` stops increasing

## Escalation
- Slack: #checkout-oncall
