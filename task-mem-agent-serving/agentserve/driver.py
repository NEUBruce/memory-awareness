"""Deterministic task-arrival runner using τ²-Bench-Verified CLI.

Each task has an isolated τ² invocation and its own simulated domain state.
This integration is deliberately conservative: it needs no unverified τ² private APIs.
CAUTION: one process per task adds startup/resource overhead; see README.
"""
from __future__ import annotations
import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
import platform
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import psutil
import yaml

from .common import append_jsonl, epoch, now_iso, safe_slug


def validate_config(cfg):
    for key in ("tau2", "gateway", "workload"):
        if key not in cfg:
            raise ValueError(f"Missing config section {key!r}")
    if not cfg["workload"].get("tasks"):
        raise ValueError("workload.tasks must be nonempty")
    if not cfg["tau2"].get("root"):
        raise ValueError("tau2.root must point to cloned tau2-bench-verified repo")
    ids = []
    for i, e in enumerate(cfg["workload"]["tasks"]):
        if "task_id" not in e or "arrival_s" not in e:
            raise ValueError(f"Task {i} needs task_id and arrival_s")
        if not math.isfinite(float(e["arrival_s"])) or float(e["arrival_s"]) < 0:
            raise ValueError("arrival_s must be nonnegative")
        instance_id = safe_slug(str(e.get("instance_id", f"t{i:04d}-{e['task_id']}")))
        if instance_id in ids:
            raise ValueError("Duplicate task instance_id")
        ids.append(instance_id)


def parse_tau_result(path: Path, task_id: str):
    """Explicitly distinguish unscored tasks from benchmark failures (reward==0)."""
    if not path.exists():
        return {"scored": False, "success": None, "sim_duration_s": None, "reason": "result_missing"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sims = data.get("simulations", [])
        sim = next((s for s in sims if str(s.get("task_id")) == str(task_id)), None)
        if sim is None:
            return {"scored": False, "success": None, "sim_duration_s": None, "reason": "task_absent"}
        reward = (sim.get("reward_info") or {}).get("reward")
        scored = isinstance(reward, (float, int)) and not isinstance(reward, bool)
        return {
            "scored": scored,
            "success": bool(reward >= 1) if scored else None,
            "reward": reward if scored else None,
            "sim_duration_s": sim.get("duration"),
            "termination_reason": sim.get("termination_reason"),
            "num_messages": len(sim.get("messages", [])),
            "reason": "scored" if scored else "unscored",
        }
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        return {"scored": False, "success": None, "sim_duration_s": None,
                "reason": f"parse_error:{type(exc).__name__}"}


def build_tau_command(cfg, task_id: str, instance_id: str, save_stem: str):
    t = cfg["tau2"]
    gw = cfg["gateway"]["base_url"].rstrip("/")
    agent_args = copy.deepcopy(t.get("agent_args", {"temperature": 0}))
    agent_args.update({
        "api_base": f"{gw}/task/{quote(instance_id, safe='')}/v1",
        "api_key": t.get("local_api_key", "local-test"),
    })
    cmd = [
        sys.executable, "-m", "agentserve.tau2_entry", "run",
        "--domain", str(t.get("domain", "airline")),
        "--task-ids", str(task_id),
        "--agent-llm", str(t.get("agent_model", "openai/edge-agent")),
        "--agent-llm-args", json.dumps(agent_args),
        "--user-llm", str(t.get("user_model", "gpt-4.1")),
        "--num-trials", "1", "--max-concurrency", "1",
        "--max-steps", str(t.get("max_steps", 60)),
        "--seed", str(t.get("seed", 300)),
        "--task-split-name", str(t.get("task_split", "base")),
        "--save-to", save_stem,
    ]
    if t.get("user_args") is not None:
        cmd.extend(["--user-llm-args", json.dumps(t["user_args"])])
    return cmd


def find_tau_result(root: Path, save_stem: str):
    # Checked against amazon-agi/tau2-bench-verified src/tau2/run.py.
    # Check current version in case TAU2_DATA_DIR points elsewhere.
    data_root = Path(os.getenv("TAU2_DATA_DIR", str(root / "data")))
    candidates = [
        data_root / "tau2" / "simulations" / f"{save_stem}.json",
        data_root / "simulations" / f"{save_stem}.json",
        root / "data" / "tau2" / "simulations" / f"{save_stem}.json",
    ]
    return next((p for p in candidates if p.exists()), candidates[0])


def git_commit(root):
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


async def run_experiment(cfg, *, k: int, out_dir: Path):
    validate_config(cfg)
    if k < 1:
        raise ValueError("K must be >=1")
    out_dir = out_dir.resolve()
    # Gateway and monitor are launched before the driver and create logs first.
    # Refuse accidental overwrites of an existing benchmark run, not helper logs.
    if any((out_dir / name).exists() for name in ("metadata.json", "tasks.jsonl")):
        raise FileExistsError(f"Experiment output already contains task results: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(cfg["tau2"]["root"]).expanduser().resolve()
    if not (root / "src" / "tau2").exists():
        raise FileNotFoundError(f"tau2.root does not appear to contain the repository: {root}")

    run_id = safe_slug(out_dir.name) + "-" + hashlib.sha256(str(out_dir).encode()).hexdigest()[:12]
    metadata = {
        "k": k, "run_id": run_id, "created_utc": now_iso(),
        "tau2_commit": git_commit(root), "python": sys.version,
        "host": platform.platform(), "ram_total_bytes": psutil.virtual_memory().total,
        "cpu_count": psutil.cpu_count(), "config": copy.deepcopy(cfg),
        "note": "Task subprocess launch wall-time includes startup. sim_duration_s is benchmark-internal.",
    }
    # Do not store credentials in metadata.
    metadata["config"]["tau2"].pop("local_api_key", None)
    (out_dir / "tasks.jsonl").touch()
    max_agents = int(cfg["workload"].get("max_agent_tasks", 8))
    timeout = float(cfg["workload"].get("timeout_s", 900))
    sem = asyncio.Semaphore(max_agents)
    start_mono = time.perf_counter()
    start_epoch = epoch()
    observation_s = cfg["workload"].get("observation_s")
    if observation_s is not None:
        observation_s = float(observation_s)
        if not math.isfinite(observation_s) or observation_s <= max(float(e["arrival_s"]) for e in cfg["workload"]["tasks"]):
            raise ValueError("observation_s must be finite and greater than the last arrival")
    metadata.update(start_epoch=start_epoch, observation_s=observation_s)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    dispatched = {}

    async def one(event, i):
        task_id = str(event["task_id"])
        domain = str(event.get("domain", cfg["tau2"].get("domain", "airline")))
        task_cfg = copy.deepcopy(cfg)
        task_cfg["tau2"]["domain"] = domain
        instance_id = safe_slug(str(event.get("instance_id", f"t{i:04d}-{task_id}")))
        arrival_s = float(event["arrival_s"])
        due = start_mono + arrival_s
        await asyncio.sleep(max(0, due - time.perf_counter()))
        arrival_epoch = start_epoch + arrival_s
        waiting_start = time.perf_counter()
        async with sem:
            dispatch_mono = time.perf_counter()
            dispatch_epoch = epoch()
            dispatched[instance_id] = dispatch_epoch
            save_stem = f"cae291a_{run_id}_{instance_id}"
            cmd = build_tau_command(task_cfg, task_id, instance_id, save_stem)
            stdout_path = out_dir / f"{instance_id}.stdout.log"
            stderr_path = out_dir / f"{instance_id}.stderr.log"
            status = "unknown"
            rc = None
            try:
                with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                    env = os.environ.copy()
                    env["TAU2_TOOL_DELAY_S"] = str(cfg["workload"].get("tool_delay_s", 0))
                    env["TAU2_TOOL_LOG"] = str(out_dir / "tools.jsonl")
                    env["TAU2_TOOL_INSTANCE"] = instance_id
                    env["TAU2_DOMAIN"] = domain
                    env["TAU2_AGENT_MODEL"] = str(cfg["tau2"].get("agent_model", "openai/edge-agent"))
                    env["TAU2_USER_MODEL"] = str(cfg["tau2"].get("user_model", "gpt-4.1"))
                    env["TAU2_LLM_LOG"] = str(out_dir / "llm_calls.jsonl")
                    env["TAU2_RUNTIME_LOG"] = str(out_dir / "runtime.jsonl")
                    launch = asyncio.create_task(asyncio.create_subprocess_exec(
                        *cmd, cwd=str(root), env=env, stdout=stdout, stderr=stderr,
                        start_new_session=(os.name == "posix"),
                    ))
                    p = None
                    try:
                        p = await asyncio.shield(launch)
                        await asyncio.wait_for(p.wait(), timeout=timeout)
                        rc = p.returncode
                        status = "exited" if rc == 0 else "infra_error"
                    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
                        status = "timeout"
                        # A cutoff can race with subprocess creation. Resolve
                        # that launch before deciding whether there is a child.
                        if p is None:
                            p = await launch
                        if p.returncode is None:
                            try:
                                if os.name == "posix":
                                    os.killpg(p.pid, signal.SIGKILL)
                                else:
                                    p.kill()
                            except ProcessLookupError:
                                pass
                            await p.wait()
                        if isinstance(exc, asyncio.CancelledError):
                            raise
            except OSError as exc:
                status = "spawn_error"
                stderr_path.write_text(str(exc), encoding="utf-8")
            finish_epoch = epoch()
            result_path = find_tau_result(root, save_stem)
            outcome = parse_tau_result(result_path, task_id) if status == "exited" else {
                "scored": False, "success": None, "sim_duration_s": None,
                "reason": status,
            }
            if cfg["workload"].get("archive_results") and result_path.is_file():
                archive = out_dir / "tau2-results"
                archive.mkdir(exist_ok=True)
                result_path = Path(shutil.copy2(result_path, archive / f"{instance_id}.json"))
            record = {
                "task_instance_id": instance_id, "task_id": task_id, "domain": domain,
                "arrival_s": arrival_s, "arrival_epoch": arrival_epoch,
                "length_group": event.get("length_group"),
                "dispatch_epoch": dispatch_epoch, "finished_epoch": finish_epoch,
                "agent_capacity_wait_s": round(dispatch_mono-waiting_start, 6),
                "task_wall_s": round(finish_epoch-arrival_epoch, 6),
                "subprocess_wall_s": round(finish_epoch-dispatch_epoch, 6),
                "returncode": rc, "status": status,
                "tau2_result_path": str(result_path) if result_path.exists() else None,
                **outcome,
            }
            append_jsonl(out_dir / "tasks.jsonl", record)
            print(f"[{run_id}] {instance_id}: status={status}, success={record.get('success')}, "
                  f"wall={record['task_wall_s']:.1f}s", flush=True)
            return record

    events = list(enumerate(cfg["workload"]["tasks"]))
    jobs = [asyncio.create_task(one(event, i)) for i, event in events]
    if observation_s is None:
        return await asyncio.gather(*jobs)

    try:
        await asyncio.wait(jobs, timeout=max(0.0, start_mono + observation_s - time.perf_counter()))
    finally:
        pending = {job for job in jobs if not job.done()}
        for job in pending:
            job.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    results = []
    for (i, event), job in zip(events, jobs):
        if not job.cancelled():
            results.append(job.result())
            continue
        task_id = str(event["task_id"])
        instance_id = safe_slug(str(event.get("instance_id", f"t{i:04d}-{task_id}")))
        arrival_s = float(event["arrival_s"])
        record = {
            "task_instance_id": instance_id, "task_id": task_id,
            "domain": event.get("domain", cfg["tau2"].get("domain", "airline")),
            "length_group": event.get("length_group"), "arrival_s": arrival_s,
            "arrival_epoch": start_epoch + arrival_s, "dispatch_epoch": dispatched.get(instance_id),
            "finished_epoch": None, "observed_until_epoch": start_epoch + observation_s,
            "status": "cutoff_running" if instance_id in dispatched else "cutoff_queued",
            "scored": False, "success": None, "reason": "observation_cutoff",
        }
        append_jsonl(out_dir / "tasks.jsonl", record)
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run scheduled real τ² Agent Tasks")
    parser.add_argument("--config", required=True)
    parser.add_argument("--k", type=int, required=True,
                        help="Gateway K for the experiment label; gateway itself must be started with same K")
    parser.add_argument("--out", required=True)
    a = parser.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    asyncio.run(run_experiment(cfg, k=a.k, out_dir=Path(a.out)))


if __name__ == "__main__":
    main()
