"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the arrival rate plus the backlog, not on CPU.

    want = ceil((1.5 * arrival_rate + waiting / DECIDE_EVERY) / capacity)
    The result counts ready + starting workers, so booting workers are not requested twice.
    Scale up at once; scale down only after the recommendation stayed lower for 15 s.
    Settings were chosen on trace seeds 5000-5039 with cold starts 0.2-40 s.
    """
    # running = served in the last second; the queue growth is what arrived but was not served
    rate = max(0.0, obs.running + (obs.waiting - mem.get("waiting", 0)) / DECIDE_EVERY)
    mem["waiting"] = obs.waiting
    want = math.ceil((1.5 * rate + obs.waiting / DECIDE_EVERY) / obs.capacity)
    recs = [(t, w) for t, w in mem.get("recs", []) if obs.t - t < 15] + [(obs.t, want)]
    mem["recs"] = recs
    return max(w for _, w in recs)


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
