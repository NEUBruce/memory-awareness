"""Reproducible workload arrival schedule generation (task IDs are real benchmark IDs)."""
import argparse
import json
import random
from pathlib import Path


def generate(task_ids: list[str], count: int, *, rate: float, seed: int, mode: str = "poisson"):
    if not task_ids or count < 1 or rate <= 0:
        raise ValueError("Need task IDs, count>=1 and rate>0")
    rng = random.Random(seed)
    t = 0.0
    events = []
    for i in range(count):
        if i:
            t += rng.expovariate(rate) if mode == "poisson" else 1.0/rate
        task_id = task_ids[i % len(task_ids)]
        events.append({"instance_id": f"t{i:04d}-{task_id}", "task_id": task_id,
                       "arrival_s": round(t, 6)})
    return events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-ids", nargs="+", required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--rate", type=float, default=0.1, help="tasks per second")
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--mode", choices=("poisson", "periodic"), default="poisson")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(json.dumps(generate(a.task_ids, a.count, rate=a.rate, seed=a.seed, mode=a.mode), indent=2))


if __name__ == "__main__":
    main()
