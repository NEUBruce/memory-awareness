#!/usr/bin/env python3
"""Scheduler tests, no GPU or backend needed:  python3 phase2_replay/test_scheduler.py"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase2_replay.scheduler import Job, PromptEstimator, Scheduler  # noqa: E402


def ids(picks):
    return [j.task for j, _ in picks]


class Fifo(unittest.TestCase):
    def test_limit_and_order(self):
        s = Scheduler("fifo", k=2)
        jobs = [Job(str(i), 20000, 512) for i in range(4)]      # size is irrelevant for fifo
        for j in jobs:
            s.submit(j)
        self.assertEqual(ids(s.poll()), ["0", "1"])
        self.assertEqual(s.poll(), [])
        s.release(jobs[1])
        self.assertEqual(ids(s.poll()), ["2"])

    def test_release_once_and_cancel(self):
        s = Scheduler("fifo", k=1)
        a, b, c = (Job(x, 10, 0) for x in "abc")
        for j in (a, b, c):
            s.submit(j)
        s.poll()
        s.cancel(b)
        s.release(a)
        s.release(a)
        self.assertEqual(ids(s.poll()), ["c"])
        self.assertEqual(len(s.active), 1)


class Budget(unittest.TestCase):
    def test_counts_tokens(self):
        s = Scheduler("budget", k=4, pool=32768, margin=0)
        a, b, c, d = Job("a", 20000, 512), Job("b", 8000, 512), Job("c", 9000, 512), Job("d", 100, 512)
        for j in (a, b, c, d):
            s.submit(j)
        self.assertEqual(ids(s.poll()), ["a", "b"])
        self.assertEqual(c.reason, "memory")
        self.assertEqual(s.poll(), [])              # d would fit, but may not overtake c
        s.release(a)
        self.assertEqual(ids(s.poll()), ["c", "d"])

    def test_oversized_runs_alone(self):
        s = Scheduler("budget", k=4, pool=1000, margin=0)
        a, big, c = Job("a", 100, 0), Job("big", 5000, 0), Job("c", 100, 0)
        for j in (a, big, c):
            s.submit(j)
        self.assertEqual(ids(s.poll()), ["a"])
        s.release(a)
        self.assertEqual(ids(s.poll()), ["big"])
        s.release(big)
        self.assertEqual(ids(s.poll()), ["c"])


class Slot(unittest.TestCase):
    def start(self, s, task, prompt):
        j = Job(task, prompt, 0)
        s.submit(j)
        return j, s.poll()

    def test_keeps_slot_and_blocks_new_task(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        a, _ = self.start(s, "a", 400)
        b, _ = self.start(s, "b", 400)
        s.release(a, 400)
        s.release(b, 400)
        c, p = self.start(s, "c", 400)              # fits next to nobody: a and b are resident
        self.assertEqual(p, [])
        self.assertEqual(c.reason, "working_set")
        a2, p = self.start(s, "a", 450)             # an admitted task goes first, on its old slot
        self.assertEqual(ids(p), ["a"])
        self.assertEqual(a2.slot, a.slot)
        s.release(a2, 450)
        s.task_end("b")
        self.assertEqual(ids(s.poll()), ["c"])

    def test_growth_evicts_newest_idle(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        js = {}
        for t in "abc":
            js[t], _ = self.start(s, t, 300)
        for t in "abc":
            s.release(js[t], 300)
        _, p = self.start(s, "a", 450)              # 450 + 300 + 300 > 1000
        self.assertEqual([(j.task, e) for j, e in p], [("a", [js["c"].slot])])
        self.assertIsNone(s.tasks["c"].slot)
        self.assertEqual(s.evictions, 1)

    def test_later_task_cannot_evict_earlier(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        a, _ = self.start(s, "a", 500)
        b, _ = self.start(s, "b", 400)
        s.release(a, 500)
        s.release(b, 400)
        b2, p = self.start(s, "b", 600)
        self.assertEqual(p, [])
        s.task_end("a")
        self.assertEqual(ids(s.poll()), ["b"])

    def test_new_task_inherits_stale_slot(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        a, _ = self.start(s, "a", 300)
        s.release(a, 300)
        s.task_end("a")
        b, p = self.start(s, "b", 300)
        self.assertEqual(b.slot, a.slot)            # the shared system prompt is still there
        self.assertEqual(p[0][1], [])

    def test_large_leftover_is_erased_before_reuse(self):
        # The old context of a busy slot stays in the pool until its new prompt is processed.
        s = Scheduler("slot", k=4, pool=1000, margin=0, n_slots=1)
        a, _ = self.start(s, "a", 800)
        s.release(a, 800)
        s.task_end("a")
        b, p = self.start(s, "b", 300)
        self.assertEqual(p[0][1], [b.slot])

    def test_evicted_slot_is_erased_even_if_reused(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0, n_slots=2)
        js = {t: self.start(s, t, 400)[0] for t in "ab"}
        for t in "ab":
            s.release(js[t], 400)
        s.tasks["a"].slot, s.tasks["a"].ctx = None, 0           # a was evicted earlier
        s.free_slots.remove(js["a"].slot) if js["a"].slot in s.free_slots else None
        _, p = self.start(s, "a", 700)                          # takes over b's slot
        self.assertIn(js["b"].slot, p[0][1])

    def test_backfill_while_stuck(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        a, _ = self.start(s, "a", 500)
        b, _ = self.start(s, "b", 200)
        c, _ = self.start(s, "c", 200)
        for j, n in ((a, 500), (b, 200), (c, 200)):
            s.release(j, n)
        b2, p = self.start(s, "b", 600)                         # cannot run next to a
        self.assertEqual(p, [])
        c2, p = self.start(s, "c", 210)                         # c may go meanwhile
        self.assertEqual(ids(p), ["c"])
        s.release(c2, 210)
        s.task_end("a")
        self.assertEqual(ids(s.poll()), ["b"])                  # b's turn as soon as it can

    def test_no_backfill_when_only_later_tasks_are_in_the_way(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0)
        a, _ = self.start(s, "a", 300)
        b, _ = self.start(s, "b", 300)
        c, _ = self.start(s, "c", 300)
        s.release(a, 300)
        s.release(c, 300)
        a2, p = self.start(s, "a", 800)                         # blocked by b (running)
        self.assertEqual(p, [])
        _, p = self.start(s, "c", 310)
        self.assertEqual(p, [])                                 # c must not delay a any further
        s.release(b, 300)
        self.assertEqual(ids(s.poll()), ["a"])

    def test_task_end_while_running(self):
        s = Scheduler("slot", k=4, pool=1000, margin=0, n_slots=1)
        a, _ = self.start(s, "a", 300)
        s.task_end("a")
        b, p = self.start(s, "b", 300)
        self.assertEqual(p, [])
        s.release(a, 300)
        self.assertEqual(ids(s.poll()), ["b"])


class Random(unittest.TestCase):
    """Many random workloads: limits are never violated and everything finishes."""

    def drive(self, policy, seed):
        rng = random.Random(seed)
        s = Scheduler(policy, k=rng.choice([1, 2, 4]), pool=10000, margin=0.05, n_slots=rng.choice([3, 16]))
        todo = {str(i): [rng.randint(1000, 2500), rng.randint(1, 12)] for i in range(20)}   # ctx, steps left
        live, running, order = {}, [], list(todo)
        reserve = 100
        for step in range(20000):
            while len(live) < 8 and order:
                live[order.pop(0)] = "idle"
            idle = [t for t, st in live.items() if st == "idle"]
            if idle and (not running or rng.random() < .6):
                t = rng.choice(idle)
                s.submit(Job(t, todo[t][0], reserve))
                live[t] = "busy"
            elif running:
                j = running.pop(rng.randrange(len(running)))
                failed = rng.random() < .02
                s.release(j, 0 if failed else j.est_prompt + rng.randint(1, reserve))
                todo[j.task][0] += rng.randint(50, 700)
                todo[j.task][1] -= 1
                if todo[j.task][1] <= 0 or failed:
                    s.task_end(j.task)
                    del live[j.task]
                else:
                    live[j.task] = "idle"
            for j, erase in s.poll():
                running.append(j)
            self.assertLessEqual(len(s.active), s.k)
            alone = any(j.alone for j in s.active.values())
            self.assertTrue(not alone or len(s.active) == 1)
            if policy != "fifo" and not alone:
                self.assertLessEqual(s.reserved, s.budget)
            if policy == "slot":
                own = [t.slot for t in s.tasks.values() if t.slot is not None]
                self.assertEqual(len(own), len(set(own)))
                self.assertFalse(set(own) & set(s.free_slots))
                self.assertEqual(len(s.free_slots), len(set(s.free_slots)))
            if not live and not order:
                self.assertFalse(s.active or s.waiting)
                if policy == "slot":
                    self.assertEqual(sorted(s.free_slots), list(range(s.n_slots)))
                return
        self.fail(f"{policy} seed {seed} did not finish: {s.stats()}")

    def test_random(self):
        for policy in ("fifo", "budget", "slot"):
            for seed in range(150):
                with self.subTest(policy=policy, seed=seed):
                    self.drive(policy, seed)


class Estimator(unittest.TestCase):
    def test_uses_previous_step(self):
        e = PromptEstimator()
        body = {"messages": [{"role": "system", "content": "x" * 4000}]}
        self.assertEqual(e.estimate("t", e.measure(body)), 1016)
        e.learn("t", e.measure(body), 900)
        body["messages"].append({"role": "user", "content": "y" * 250})
        self.assertEqual(e.estimate("t", e.measure(body)), 900 + 100 + 8)
        # max_tokens must not change anything
        body["max_tokens"] = 1
        self.assertEqual(e.estimate("t", e.measure(body)), 900 + 100 + 8)


if __name__ == "__main__":
    unittest.main()
