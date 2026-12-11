"""Phase 2 admission policies. Pure bookkeeping: no I/O, no asyncio, easy to test.

fifo    strict FIFO, at most k requests in flight (the Phase 1 rule)
budget  strict FIFO, at most k in flight AND the token reservations must fit:
            sum(W(active)) + W(r) <= B      W = prompt tokens + reserve G
                                            B = pool - margin
slot    the same budget, plus task-level admission and slot pinning:
          - every admitted task owns one llama.cpp slot, so its next step can
            reuse its own history;
          - a new task enters only if it fits next to the contexts of all
            resident tasks, with some room for them to grow;
          - admitted tasks go before new ones, earlier tasks before later ones; a task
            that waits for memory held by earlier tasks may be overtaken meanwhile;
          - when a resident task has grown and no longer fits, idle tasks that
            arrived later lose their cached context (they recompute, not fail).

The caller drives it with submit / release / cancel / task_end and dispatches
whatever poll() returns. The policies never look at max_tokens: in a replay that
field equals the recorded output length, which a real scheduler cannot know.
"""

import collections
import itertools
import time


class Job:
    """One request inside the scheduler."""

    _ids = itertools.count(1)

    def __init__(self, task, est_prompt, reserve):
        self.id = next(Job._ids)
        self.task = task                # task instance id (str)
        self.est_prompt = int(est_prompt)
        self.w = self.est_prompt + int(reserve)
        self.state = "new"              # new -> waiting -> active -> done
        self.slot = None                # pinned slot (slot policy only)
        self.alone = False              # admitted although w > budget
        self.reason = ""                # why it is waiting right now
        self.reasons = set()            # every reason it ever waited for


class Task:
    """Slot policy only: one agent task that has been seen by the scheduler."""

    def __init__(self, name, order):
        self.name = name
        self.order = order              # arrival order of its first request
        self.admitted = False
        self.slot = None                # owned slot, None = not resident
        self.ctx = 0                    # tokens it holds in the KV pool when idle
        self.active = None              # Job in flight


class Scheduler:
    def __init__(self, policy="fifo", k=2, pool=32768, margin=0.05, n_slots=16, growth=0):
        if policy not in ("fifo", "budget", "slot"):
            raise ValueError(f"unknown policy {policy}")
        self.policy = policy
        self.k = max(1, int(k))
        self.pool = int(pool)
        self.budget = int(pool * (1 - margin))
        self.n_slots = int(n_slots)
        self.growth = int(growth)       # slot: tokens each resident task may still grow before a NEW task enters
        self.waiting = collections.deque()
        self.active = {}                # job.id -> Job
        self.tasks = {}                 # name -> Task (slot policy)
        self.stale = {}                 # free slot -> tokens left behind by a finished task
        self.free_slots = list(range(self.n_slots))
        self._order = itertools.count(1)
        self.evictions = 0
        self.decide_s = 0.0             # time spent inside poll()
        self.polls = 0

    # ------------------------------------------------------------- events
    def submit(self, job):
        job.state = "waiting"
        self.waiting.append(job)
        if self.policy == "slot" and job.task not in self.tasks:
            self.tasks[job.task] = Task(job.task, next(self._order))

    def cancel(self, job):
        """Drop a job that is still waiting. No effect on an active job."""
        if job.state == "waiting":
            self.waiting.remove(job)
            job.state = "done"

    def release(self, job, ctx=None):
        """The backend is done with this job. ctx = tokens now held by its slot
        (prompt + output), 0 if the backend failed and cleared the slot."""
        if job.state != "active":
            return                      # release exactly once
        job.state = "done"
        del self.active[job.id]
        if self.policy == "slot":
            t = self.tasks.get(job.task)
            if t is not None and t.active is job:
                t.active = None
                t.ctx = job.w if ctx is None else int(ctx)
            elif job.slot is not None and job.slot not in self.free_slots:
                # the task ended while this request was still running
                self._free(job.slot, job.w if ctx is None else int(ctx))

    def task_end(self, name):
        if self.policy != "slot":
            return
        for j in [j for j in self.waiting if j.task == name]:
            self.cancel(j)
        t = self.tasks.pop(name, None)
        if t is not None and t.slot is not None and t.active is None:
            self._free(t.slot, t.ctx)

    def _free(self, slot, tokens):
        self.free_slots.append(slot)
        if tokens > 0:
            self.stale[slot] = tokens

    # ------------------------------------------------------------ decision
    def poll(self):
        """Return [(job, [slots to erase first]), ...] to dispatch now, in order."""
        t0 = time.perf_counter()
        out = []
        while True:
            pick = self._next_slot() if self.policy == "slot" else self._next_fifo()
            if pick is None:
                break
            out.append(pick)
        self.decide_s += time.perf_counter() - t0
        self.polls += 1
        return out

    @property
    def reserved(self):
        return sum(j.w for j in self.active.values())

    @property
    def resident(self):
        """Tokens held by idle resident tasks (slot policy)."""
        return sum(t.ctx for t in self.tasks.values() if t.slot is not None and t.active is None)

    def _start(self, job):
        self.waiting.remove(job)
        job.state = "active"
        job.reason = ""
        self.active[job.id] = job

    @staticmethod
    def _hold(job, why):
        job.reason = why
        job.reasons.add(why)
        return None

    def _blocked(self, job):
        """Reason why the job may not start because of other ACTIVE jobs, or ''."""
        if len(self.active) >= self.k:
            return "k"
        if self.policy != "fifo":
            if job.w > self.budget:     # can never fit: run it alone
                job.alone = True
                return "alone" if self.active else ""
            if any(j.alone for j in self.active.values()) or self.reserved + job.w > self.budget:
                return "memory"
        return ""

    def _next_fifo(self):
        if not self.waiting:
            return None
        job = self.waiting[0]           # strict FIFO: the head is never overtaken
        why = self._blocked(job)
        if why:
            return self._hold(job, why)
        self._start(job)
        return job, []

    def _next_slot(self):
        # admitted tasks first, then by task arrival
        for job in sorted(self.waiting, key=lambda j: (not self.tasks[j.task].admitted,
                                                       self.tasks[j.task].order, j.id)):
            t = self.tasks[job.task]
            if t.active is not None:
                self._hold(job, "task_busy")        # an agent sends one request at a time
                continue
            pick, why = self._try_slot(job, t)
            if pick:
                return pick
            self._hold(job, why)
            # A request that waits for memory may be overtaken only while it could not
            # run even without the tasks behind it; otherwise the pool drains for it.
            if why == "k" or job.alone or not t.admitted or not self._stuck(job, t):
                return None
        return None

    def _stuck(self, job, t):
        """True if tasks that arrived EARLIER already leave too little memory for this job."""
        earlier = sum(x.active.w if x.active else x.ctx for x in self.tasks.values()
                      if x.order < t.order and (x.slot is not None or x.active))
        return earlier + job.w > self.budget

    def _try_slot(self, job, t):
        """Try to start the job. Returns ((job, erase), "") or (None, reason)."""
        why = self._blocked(job)
        if why:
            return None, why
        others = [x for x in self.tasks.values() if x is not t and x.slot is not None and x.active is None]
        need = self.reserved + job.w + sum(x.ctx for x in others)
        victims = []
        if not t.admitted and (self.active or others) and \
                need + self.growth * (len(self.active) + len(others)) > self.budget:
            return None, "working_set"
        if need > self.budget:
            if t.admitted:
                # later-arrived idle tasks give way, newest first
                for x in sorted((x for x in others if x.order > t.order), key=lambda x: -x.order):
                    if need <= self.budget:
                        break
                    victims.append(x)
                    need -= x.ctx
            if need > self.budget and (self.active or others):
                if not (job.alone and not self.active):
                    return None, "working_set"
                # an oversized request runs alone: everything else must go
                victims = list(others)
                need = job.w
        if t.slot is None and not self.free_slots and not victims:
            later = [x for x in others if x.order > t.order] if t.admitted else []
            if not later:
                return None, "no_slot"
            victims.append(max(later, key=lambda x: x.order))
            need -= victims[0].ctx

        erase = []
        for x in victims:
            self.evictions += 1
            erase.append(x.slot)
            self.free_slots.append(x.slot)
            x.slot, x.ctx = None, 0
        if t.slot is None:
            # llama.cpp drops the old content of a slot only when it starts to process the
            # new prompt, and prompts queue up behind each other. Until then the old tokens
            # occupy the pool and cannot be purged. So a used slot may be handed over as it
            # is (which saves recomputing the shared system prompt) only if its leftovers
            # fit into this job's own reservation; otherwise it is erased first.
            def rank(s):
                if s in erase:
                    return 3
                if s not in self.stale:
                    return 1
                return 0 if self.stale[s] <= job.w else 2
            t.slot = min(self.free_slots, key=lambda s: (rank(s), s))
            if rank(t.slot) == 2:
                erase.append(t.slot)
            self.free_slots.remove(t.slot)
            self.stale.pop(t.slot, None)
        # leftovers of finished tasks must not push the pool over the budget
        for s in sorted(self.stale, key=lambda s: -self.stale[s]):
            if need + sum(self.stale.values()) <= self.budget:
                break
            erase.append(s)
            del self.stale[s]
        t.admitted = True
        t.active = job
        t.ctx = 0
        job.slot = t.slot
        self._start(job)
        return (job, erase), ""

    def stats(self):
        return {"policy": self.policy, "k": self.k, "inflight": len(self.active), "queued": len(self.waiting),
                "reserved": self.reserved, "resident": self.resident, "budget": self.budget,
                "evictions": self.evictions,
                "head_reason": self.waiting[0].reason if self.waiting else ""}


class PromptEstimator:
    """Prompt tokens of a chat request, without a tokenizer.

    First step of a task: characters / 4.0. Later steps: the real prompt size of
    the previous step (from the backend's usage) plus the new characters / 2.5
    plus 8 tokens per new message. Calibrated on the dev tasks, where it is at
    most 25 tokens too low and typically 30 tokens too high.
    """

    def __init__(self):
        self.last = {}                  # task -> (chars, messages, real prompt tokens)

    @staticmethod
    def measure(body):
        msgs = body.get("messages") or []
        chars = 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            chars += len(c or "")
            if m.get("tool_calls"):
                chars += len(str(m["tool_calls"]))
        if body.get("tools"):
            chars += len(str(body["tools"]))
        return chars, len(msgs)

    def estimate(self, task, size):
        chars, n = size
        prev = self.last.get(task)
        if prev and chars >= prev[0]:
            return int(prev[2] + (chars - prev[0]) / 2.5 + 8 * max(0, n - prev[1]))
        return int(chars / 4.0) + 16

    def learn(self, task, size, real_prompt):
        if real_prompt:
            self.last[task] = (size[0], size[1], int(real_prompt))

    def forget(self, task):
        self.last.pop(task, None)
