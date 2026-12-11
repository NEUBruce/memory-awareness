"""Run resumable Phase 2 online experiments using frozen, paired manifests."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import httpx
import psutil
import yaml

from .analyze import percentile, summarize
from .arrival import generate
from .common import now_iso, read_jsonl, safe_slug
from .profile import resource_samples, stop_process, wait_ready
from .slot_calibrate import sample_workers_and_gateway

REFERENCE = Path("results/phase1-supplement-20261104T050007Z")
STRESS_MANIFEST = Path("results/high-concurrency-20261103T232051Z/manifest.json")
POOL = 131072
CAP = 32768
SLOTS = 16
DOMAINS = ("airline", "retail", "telecom")
SCENARIOS = ("low-mixed", "near-mixed", "near-short", "burst-mixed")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        temporary.chmod(0o664)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def task_pool(root, split):
    dev = read_json(REFERENCE / "manifest.json")
    if split == "train":
        return dev
    excluded = {(r["domain"], str(r["task_id"])) for r in dev}
    profile = Path("results/domain-profile-20261103T050752Z/manifest.json")
    if profile.is_file():
        excluded.update((r["domain"], str(r["task_id"])) for r in read_json(profile))
    rows = []
    for domain in DOMAINS:
        folder = root / "data/tau2/domains" / domain
        ids = {str(task_id) for task_id in read_json(folder / "split_tasks.json")[split]}
        for task in read_json(folder / "tasks.json"):
            task_id = str(task["id"])
            if task_id in ids and (domain, task_id) not in excluded:
                criteria = task.get("evaluation_criteria") or {}
                rows.append({"domain": domain, "task_id": task_id, "split": split,
                             "expected_action_count": len(criteria.get("actions") or [])})
    return rows


def select_tasks(pool, *, seed, short_per_domain=2):
    rng = random.Random(seed)
    rows = []
    for domain in DOMAINS:
        group = [r for r in pool if r["domain"] == domain]
        rng.shuffle(group)
        group.sort(key=lambda r: r["expected_action_count"])
        mid = len(group) // 2
        for label, candidates, count in (
            ("short", group[:mid], short_per_domain), ("long", group[mid:], 4 - short_per_domain)
        ):
            rows.extend({**r, "length_group": label} for r in rng.sample(candidates, count))
    rng.shuffle(rows)
    return rows


def manifest(pool, scenario, seed, low, near, drain):
    tasks = select_tasks(pool, seed=seed, short_per_domain=3 if scenario == "near-short" else 2)
    if scenario == "smoke":
        tasks = [next(r for r in tasks if r["domain"] == domain) for domain in DOMAINS]
        return [{**r, "instance_id": safe_slug(f"{r['domain']}-{r['task_id']}"), "arrival_s": 0.0}
                for r in tasks], 0.0, drain

    # All non-low scenarios share the same base draw in a paired seed.
    rate = low if scenario == "low-mixed" else near
    times = [r["arrival_s"] for r in generate(
        ["placeholder"], len(tasks), rate=rate / 60, seed=seed
    )]
    window = times[-1] + 60 / rate
    if scenario == "burst-mixed":
        times = [(i // 4) * window / 3 for i in range(len(tasks))]
    events = [{**task, "instance_id": safe_slug(f"t{i:02d}-{task['domain']}-{task['task_id']}"),
               "arrival_s": start} for i, (task, start) in enumerate(zip(tasks, times))]
    return events, window, window + drain


def conditions(args):
    split = "test" if args.stage == "heldout" else "train"
    pool = read_json(STRESS_MANIFEST) if args.stage == "stress" else task_pool(args.tau2_root, split)
    frozen = read_json(args.selection) if args.stage in ("heldout", "stress") else None
    if frozen:
        args.low_rate, args.near_rate = frozen["low_rate"], frozen["near_rate"]
        args.drain, args.n = frozen["drain"], frozen["n"]
    def fifo(k):
        return {"name": f"fifo-k{k}", "k": k, "tokens": None, "generation": None}

    def budget(reserve, margin):
        return {"name": f"budget-g{reserve}-m{margin}", "k": SLOTS,
                "tokens": POOL - math.ceil(POOL * margin / 100), "generation": reserve}
    if args.stage == "start":
        blocks = [("smoke", 300, [fifo(8), budget(1600, 10)]),
                  ("near-mixed", 300, [fifo(8)]), ("low-mixed", 300, [fifo(8)])]
    elif args.stage == "dev":
        policies = [fifo(k) for k in (4, 8, 16)] + [
            budget(reserve, 10) for reserve in (1600, 2500)
        ]
        blocks = [(scene, 300, policies) for scene in ("low-mixed", "near-mixed")]
    elif args.stage == "stress":
        if len(pool) != 24 or args.n != 24 or any(task["arrival_s"] != 0 for task in pool):
            raise ValueError("The Phase 1 stress comparison requires 24 tasks at time zero and N=24")
        policies = [fifo(frozen["fixed_k"])]
        if frozen["fixed_k"] != SLOTS:
            policies.append(fifo(SLOTS))
        policies.append(frozen["budget"])
        blocks = [("phase1-burst", 300, policies)]
    else:
        picked = frozen["budget"]
        policies = [fifo(16)]
        if frozen["fixed_k"] != 16:
            policies.append(fifo(frozen["fixed_k"]))
        policies.append(picked)
        blocks = [(scene, seed, policies) for seed in (401, 402) for scene in SCENARIOS]
    rows = []
    for block, (scene, seed, policies) in enumerate(blocks):
        if args.stage == "heldout":
            if args.heldout_scene is not None and scene != args.heldout_scene:
                continue
            if args.heldout_seed is not None and seed != args.heldout_seed:
                continue
        if args.stage == "stress":
            events, arrival_window, observation = pool, 0.0, args.drain
        else:
            events, arrival_window, observation = manifest(
                pool, scene, seed, args.low_rate, args.near_rate,
                min(args.drain, 900) if scene == "smoke" else args.drain,
            )
        ordered = list(policies)
        if scene not in ("smoke", "phase1-burst"):
            random.Random(seed + block).shuffle(ordered)
        for policy in ordered:
            rows.append({"name": f"{scene}-{seed}-{policy['name']}", "scene": scene, "seed": seed,
                         "policy": policy, "tasks": events, "arrival_window_s": arrival_window,
                         "observation_s": observation, "n": args.n, "split": split})
    return rows


def digest(path):
    with path.open("rb") as stream:
        sha256 = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def spawn(command, log, env, *, cwd):
    with log.open("x") as output:
        return subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, cwd=cwd)


def terminate_driver(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        descendants = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        descendants = []
    stop_process(proc)
    for child in reversed(descendants):
        try:
            child.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(descendants, timeout=3)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass


def warmup(client, upstream):
    slots = client.get(f"{upstream}/slots").raise_for_status().json()
    if len(slots) != SLOTS or any(s["n_ctx"] != CAP for s in slots):
        raise RuntimeError("Runtime slot count or per-slot context differs from Phase 1")
    body = {"model": "edge-agent", "messages": [{"role": "user", "content": "Check readiness."}],
            "max_tokens": 1}
    rendered = client.post(f"{upstream}/apply-template", json=body).raise_for_status().json()
    tokens = client.post(f"{upstream}/tokenize", json={"content": rendered["prompt"],
                         "add_special": True, "parse_special": True}).raise_for_status().json()["tokens"]
    usage = client.post(f"{upstream}/v1/chat/completions", json=body).raise_for_status().json()["usage"]
    if not tokens or len(tokens) != usage["prompt_tokens"]:
        raise RuntimeError("Backend template token count differs from inference usage")
    return {"slots": len(slots), "context_cap": CAP, "estimated_prompt_tokens": len(tokens), "usage": usage}


def run_condition(args, job, trial, command):
    template = yaml.safe_load((REFERENCE / "repeat-seed301/workload.yaml").read_text())
    policy, seed = job["policy"], job["seed"]
    for flag, value in (("--parallel", SLOTS), ("--seed", seed), ("--port", args.backend_port)):
        command[command.index(flag) + 1] = str(value)
    command += ["--kv-unified", "--kv-unified-per-slot", str(CAP), "--slots", "--perf",
                "--cache-type-k", "f16", "--cache-type-v", "f16"]
    upstream = f"http://127.0.0.1:{args.backend_port}"
    gateway = f"http://127.0.0.1:{args.gateway_port}"
    for port in (args.backend_port, args.gateway_port):
        with socket.socket() as listener:
            # The preceding condition may have left closed sockets in TIME_WAIT.
            # A live listener still prevents this bind.
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
    template["tau2"].update(root=str(args.tau2_root), task_split=job["split"], seed=seed)
    template["tau2"]["agent_args"]["seed"] = seed
    template["gateway"]["base_url"] = gateway
    template["workload"].update(tasks=job["tasks"], max_agent_tasks=job["n"],
                                observation_s=job["observation_s"], archive_results=True)
    config = trial / "workload.yaml"
    config.write_text(yaml.safe_dump(template, sort_keys=False))
    write_json(trial / "backend-command.json", command)
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    clean_pythonpath = str(args.source_root)
    if env.get("PYTHONPATH"):
        clean_pythonpath += os.pathsep + env["PYTHONPATH"]
    env["PYTHONPATH"] = clean_pythonpath
    env.pop("AGENT_TOKEN_BUDGET", None)
    env.update(AGENT_K=str(policy["k"]), AGENT_UPSTREAM=upstream,
               AGENT_REQUEST_LOG=str(trial / "requests.jsonl"), AGENT_CONTEXT_CAP=str(CAP))
    if policy["tokens"] is not None:
        env.update(AGENT_TOKEN_BUDGET=str(policy["tokens"]),
                   AGENT_GENERATION_RESERVE=str(policy["generation"]))
    backend = proxy = driver = monitor = None
    stop = threading.Event()
    threads = []
    try:
        backend = spawn(command, trial / "llama.log", env, cwd=args.source_root)
        wait_ready(f"{upstream}/v1/models", backend)
        with httpx.Client(timeout=15) as client:
            write_json(trial / "preflight.json", warmup(client, upstream))
        proxy = spawn([sys.executable, "-m", "uvicorn", "agentserve.gateway:app",
                       "--host", "127.0.0.1", "--port", str(args.gateway_port)], trial / "gateway.log", env, cwd=args.source_root)
        state = wait_ready(f"{gateway}/scheduler/status", proxy)
        if state["limit"] != policy["k"] or state.get("budget_tokens") != policy["tokens"]:
            raise RuntimeError("Unexpected scheduler configuration")
        monitor = spawn([sys.executable, "-m", "agentserve.monitor", "--pid", str(backend.pid),
                         "--metrics-url", f"{upstream}/metrics", "--out", str(trial / "memory.jsonl")],
                        trial / "monitor.log", env, cwd=args.source_root)
        # Keep benchmark outputs in this attempt, outside the private checkout.
        data = trial / "benchmark-data"
        data.mkdir()
        original = args.tau2_root / "data"
        (data / "tau2").symlink_to(original / "tau2", target_is_directory=True)
        (data / "simulations").mkdir()
        driver = spawn([sys.executable, "-m", "agentserve.driver", "--config", str(config),
                        "--k", str(policy["k"]), "--out", str(trial)], trial / "driver.log",
                       env | {"TAU2_DATA_DIR": str(data)}, cwd=args.source_root)
        threads = [
            threading.Thread(target=resource_samples, args=(stop, trial / "resources.jsonl", job["name"]),
                             kwargs={"upstream": upstream}, daemon=True),
            threading.Thread(target=sample_workers_and_gateway, args=(stop, trial / "workers.jsonl", driver.pid),
                             kwargs={"gateway": gateway}, daemon=True),
        ]
        for thread in threads:
            thread.start()
        print(job["name"], "running", len(job["tasks"]), "tasks", flush=True)
        with httpx.Client(timeout=2) as client:
            while driver.poll() is None:
                for label, proc in (("backend", backend), ("gateway", proxy), ("monitor", monitor)):
                    if proc.poll() is not None:
                        raise RuntimeError(f"{label} exited during the condition")
                try:
                    state = client.get(f"{gateway}/scheduler/status").raise_for_status().json()
                except httpx.HTTPError:
                    time.sleep(1)
                    continue
                if state.get("suspended"):
                    raise RuntimeError("Gateway retained an unconfirmed reservation; restart this condition")
                time.sleep(1)
        if driver.returncode:
            raise RuntimeError(f"Driver exited {driver.returncode}; inspect {trial / 'driver.log'}")
    finally:
        stop.set()
        terminate_driver(driver)
        for proc in (monitor, proxy, backend):
            stop_process(proc)
        for thread in threads:
            thread.join(timeout=5)


def rejected_model_outputs(trial, tasks):
    """Recognize the benchmark's empty-answer rejection after transport succeeded."""
    calls = {}
    for call in read_jsonl(trial / "llm_calls.jsonl"):
        if call.get("caller") == "agent":
            calls[call["task_instance_id"]] = call
    failures = []
    for task in tasks:
        instance_id = task["task_instance_id"]
        call = calls.get(instance_id, {})
        if task["status"] != "infra_error" or call.get("status") != "ok":
            continue
        log = trial / f"{instance_id}.stderr.log"
        if log.is_file() and "ValueError: AssistantMessage must have either content or tool calls." in log.read_text(errors="replace"):
            failures.append(instance_id)
    return failures


def summarize_trial(trial, job):
    tasks = read_jsonl(trial / "tasks.jsonl")
    requests = read_jsonl(trial / "requests.jsonl")
    resources = read_jsonl(trial / "resources.jsonl")
    workers = read_jsonl(trial / "workers.jsonl")
    expected = {r["instance_id"] for r in job["tasks"]}
    if len(tasks) != len(expected) or {t["task_instance_id"] for t in tasks} != expected:
        raise RuntimeError("Task results do not match the frozen manifest")
    llama_log = (trial / "llama.log").read_text(errors="replace")
    events = llama_log.count("Context size has been exceeded. off =")
    affected = {r["task_instance_id"] for r in requests if r.get("error_category") == "kv_capacity"}
    policy = job["policy"]
    estimated = [r for r in requests if isinstance(r.get("completion_tokens"), int)
                 and isinstance(r.get("estimated_generation_tokens"), int)]
    measured = [r for r in requests if isinstance(r.get("estimated_prompt_tokens"), int)
                and isinstance(r.get("prompt_tokens"), int)]
    metadata = read_json(trial / "metadata.json")
    cutoff = metadata["start_epoch"] + job["observation_s"]
    on_time = [t for t in tasks if t.get("finished_epoch") is not None and t["finished_epoch"] <= cutoff]
    success = sum(t.get("success") is True for t in on_time)
    samples = [sample["gateway"] for sample in workers if "gateway" in sample]
    row = {
        **summarize(trial), "condition": job["name"], "scene": job["scene"], "seed": job["seed"],
        "policy": policy, "planned": len(expected), "observation_s": job["observation_s"],
        "status_counts": dict(Counter(t["status"] for t in tasks)),
        "model_output_failures": rejected_model_outputs(trial, tasks),
        "on_time_scored": sum(t.get("scored") is True for t in on_time),
        "on_time_successes": success,
        "on_time_success_rate": success / len(expected),
        "unfinished_at_cutoff": len(tasks) - len(on_time),
        "observed_goodput": 60 * success / job["observation_s"],
        "capacity_events": events,
        "capacity_http_errors": sum(r.get("error_category") == "kv_capacity" for r in requests),
        "capacity_infra_tasks": sum(t["task_instance_id"] in affected and t["status"] != "exited"
                                    for t in tasks),
        "http_errors": sum((r.get("http_status") or 0) >= 400 for r in requests),
        "user_wait_p95_ms": percentile((1000 * r["wall_s"] for r in read_jsonl(trial / "llm_calls.jsonl")
                                        if r.get("caller") == "user" and "wall_s" in r), 95),
        "output_length_finishes": sum(r.get("finish_reason") == "length" for r in requests),
        "termination_counts": dict(Counter(t.get("termination_reason") or "unavailable" for t in tasks)),
        "runtime_error_attempts": sum(r.get("status") != "ok" for r in requests),
        "estimation_fallbacks": sum(r.get("estimate_source") == "context_cap_fallback" for r in requests),
        "token_estimate_p95_ms": percentile((r.get("estimation_ms") for r in requests), 95),
        "budget_wait_p95_ms": percentile((r.get("budget_wait_ms") for r in requests), 95),
        "generation_reserve_samples": len(estimated),
        "generation_overruns": sum(r["completion_tokens"] > r["estimated_generation_tokens"] for r in estimated),
        "prompt_count_samples": len(measured),
        "prompt_count_mismatches": sum(r["prompt_tokens"] != r["estimated_prompt_tokens"] for r in measured),
        "driver_wait_p95_s": percentile((t.get("agent_capacity_wait_s") for t in tasks), 95),
        "exclusive_dispatches": sum(bool(r.get("exclusive_admission")) for r in requests),
        "peak_active_sampled": max((s["active"] for s in samples), default=None),
        "peak_waiting_sampled": max((s["waiting"] for s in samples), default=None),
        "peak_reserved_sampled": max((s["reserved_tokens"] for s in samples if "reserved_tokens" in s), default=None),
        "peak_cgroup_gib": max((r["memory.current"] / 2**30 for r in resources
                                if isinstance(r.get("memory.current"), int)), default=None),
        "peak_gpu_gib": max((float(line.split(",")[1]) / 1024
                             for r in resources for line in r.get("gpu_csv", "").splitlines()
                             if len(line.split(",")) > 1 and line.split(",")[1].strip().replace(".", "", 1).isdigit()),
                            default=None),
    }
    for group in ("short", "long"):
        subset = [t for t in tasks if t.get("length_group") == group]
        ids = {t["task_instance_id"] for t in subset}
        row[group] = {"planned": len(subset), "successes": sum(t.get("success") is True for t in subset),
                      "terminal_e2e_p50_s": percentile((t.get("task_wall_s") for t in subset), 50),
                      "terminal_e2e_p95_s": percentile((t.get("task_wall_s") for t in subset), 95),
                      "queue_p95_ms": percentile((r.get("queue_ms") for r in requests
                                                  if r.get("task_instance_id") in ids), 95)}
    return row


def validate_smoke(row, *, token_budget):
    explained = row["scored_tasks"] + len(row["model_output_failures"])
    if (not row["scored_tasks"] or explained != row["planned"] or
            row["http_errors"] or row["capacity_events"]):
        raise RuntimeError("Smoke has no verified scores or an unexplained execution failure")
    if token_budget and (
        not row["prompt_count_samples"] or row["prompt_count_mismatches"] or row["estimation_fallbacks"]
    ):
        raise RuntimeError("Real-task tokenizer comparison failed")


def import_fifo_smoke(out, previous, job, protocol):
    previous_protocol = read_json(previous / "protocol.json")
    for key in ("model_sha256", "server_version", "allocation", "base_backend_command", "tau2_root"):
        if previous_protocol[key] != protocol[key]:
            raise RuntimeError(f"Previous FIFO smoke uses a different {key}")
    if job not in previous_protocol["jobs"]:
        raise RuntimeError("Previous FIFO smoke used a different workload")
    previous_state = read_json(previous / "status.json")
    if previous_state["condition"] != job["name"] or previous_state["status"] != "failed":
        raise RuntimeError("Expected the earlier failed FIFO smoke attempt")
    trial = Path(previous_state["attempt"])
    if trial.parent != previous / job["name"]:
        raise RuntimeError("Previous attempt path does not match the FIFO condition")
    row = summarize_trial(trial, job)
    validate_smoke(row, token_budget=False)
    row["reused_attempt"] = str(trial)
    folder = out / job["name"]
    folder.mkdir(exist_ok=True)
    write_json(folder / "complete.json", row)
    publish_summary(out)


def rank_policies(rows, *, token_budget):
    grouped = {}
    for row in rows:
        policy = row["policy"]
        if (policy["tokens"] is not None) == token_budget:
            grouped.setdefault(policy["name"], []).append(row)

    def key(group):
        task_failures = sum(row["capacity_infra_tasks"] for row in group)
        request_errors = sum(row["capacity_http_errors"] for row in group)
        capacity_events = sum(row["capacity_events"] for row in group)
        return (
            bool(task_failures or request_errors or capacity_events),
            task_failures / sum(row["planned"] for row in group),
            request_errors / max(1, sum(row["request_count"] for row in group)),
            -mean(row["observed_goodput"] for row in group),
            group[0]["policy"]["k"],
            group[0]["policy"]["name"],
        )

    return [group[0]["policy"] for group in sorted(grouped.values(), key=key)]


def finished_rows(out):
    return [read_json(p) for p in sorted(out.glob("*/complete.json"))]


def publish_summary(out):
    rows = finished_rows(out)
    write_json(out / "summary.json", rows)
    if not rows:
        return
    columns = ["condition", "scene", "seed", "K", "planned", "scored_tasks", "successful_tasks",
               "on_time_scored", "on_time_successes", "unfinished_at_cutoff", "observed_goodput", "capacity_events", "capacity_http_errors", "http_errors",
               "task_e2e_p50_s", "task_e2e_p95_s", "request_queue_p95_ms", "peak_gpu_gib",
               "peak_cgroup_gib", "estimation_fallbacks", "generation_overruns"]
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_args(parser, args):
    if args.fifo_smoke_from is not None and args.stage != "start":
        parser.error("--fifo-smoke-from applies only to start")
    if args.stage in ("heldout", "stress") and args.selection is None:
        parser.error("--selection must point to completed dev selection.json")
    if args.stage != "heldout" and (args.heldout_scene is not None or args.heldout_seed is not None):
        parser.error("--heldout-scene and --heldout-seed apply only to heldout")
    if not all(math.isfinite(x) and x > 0 for x in (args.low_rate, args.near_rate, args.drain)):
        parser.error("rates and drain must be positive and finite")
    if args.near_rate <= args.low_rate or args.n < 1 or args.backend_port == args.gateway_port:
        parser.error("near rate must exceed low rate, N must be positive, and ports must differ")
    if not args.tau2_root.joinpath("src/tau2").is_dir():
        parser.error("--tau2-root must point to the benchmark checkout")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY must be in the environment before detaching")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "dev", "heldout", "stress"))
    for name in ("out", "tau2-root", "server", "model"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).expanduser().resolve(), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--heldout-scene", choices=SCENARIOS, help="Run one original held-out scene")
    parser.add_argument("--heldout-seed", choices=(401, 402), type=int, help="Run one original held-out seed")
    parser.add_argument("--fifo-smoke-from", type=lambda path: Path(path).expanduser().resolve(),
                        help="Reuse a matching, independently reviewed FIFO smoke attempt")
    parser.add_argument("--low-rate", type=float, default=0.25, help="tasks/minute")
    parser.add_argument("--near-rate", type=float, default=1.0, help="tasks/minute")
    parser.add_argument("--drain", type=float, default=3600, help="seconds added to planned arrival window")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--backend-port", type=int, default=18180)
    parser.add_argument("--gateway-port", type=int, default=18181)
    args = parser.parse_args()
    check_args(parser, args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # A second detached launch must not run the same conditions concurrently.
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    out = args.out
    jobs = conditions(args)
    command = read_json(REFERENCE / "backend-command.json")
    command[0] = str(args.server)
    command[command.index("-m") + 1] = str(args.model)
    source = Path(__file__).parent
    source_hashes = {p.name: digest(p) for p in sorted(source.glob("*.py"))}
    model_sha = digest(args.model)
    if model_sha != read_json(REFERENCE / "model-verified.json")["sha256"]:
        raise RuntimeError("Model SHA256 differs from the frozen Phase 1 model")
    server_version = subprocess.check_output([str(args.server), "--version"], text=True,
                                             stderr=subprocess.STDOUT, timeout=15)
    if "2cbca389f" not in server_version:
        raise RuntimeError("Use the frozen Phase 1 llama.cpp commit 2cbca389f")
    import_root = out / "source"
    protocol = {
        "stage": args.stage, "jobs": jobs, "low_rate": args.low_rate, "near_rate": args.near_rate,
        "drain": args.drain, "n": args.n, "source_hashes": source_hashes, "model_sha256": model_sha,
        "server_version": server_version.strip(), "base_backend_command": command,
        "library_path": os.environ.get("LD_LIBRARY_PATH"), "tls_ca_file": os.environ.get("SSL_CERT_FILE"),
        "tau2_root": str(args.tau2_root),
        "allocation": subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
        "ports": [args.backend_port, args.gateway_port],
        "fifo_smoke_from": str(args.fifo_smoke_from) if args.fifo_smoke_from else None,
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise RuntimeError("Frozen protocol differs; use the original configuration or a new output directory")
    snapshot = import_root / "agentserve"
    snapshot.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.py"):
        saved = snapshot / path.name
        if not saved.exists():
            shutil.copy2(path, saved)
        if digest(saved) != source_hashes[path.name]:
            raise RuntimeError(f"Frozen source changed: {saved}")
    write_json(protocol_path, protocol)
    args.source_root = import_root

    def state(status, **extra):
        write_json(out / "status.json", {"pid": os.getpid(), "updated_utc": now_iso(), "status": status,
                                         "planned_conditions": len(jobs), **extra})

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    if args.fifo_smoke_from and not (out / jobs[0]["name"] / "complete.json").is_file():
        import_fifo_smoke(out, args.fifo_smoke_from, jobs[0], protocol)
    for job in jobs:
        folder = out / job["name"]
        if (folder / "complete.json").is_file():
            continue
        folder.mkdir(exist_ok=True)
        attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
        attempt.mkdir()
        state("running", condition=job["name"], attempt=str(attempt), conditions_complete=len(finished_rows(out)))
        try:
            run_condition(args, job, attempt, command.copy())
            row = summarize_trial(attempt, job)
            if job["scene"] == "smoke":
                validate_smoke(row, token_budget=job["policy"]["tokens"] is not None)
            write_json(folder / "complete.json", row)
            publish_summary(out)
        except (Exception, KeyboardInterrupt) as exc:
            state("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                  condition=job["name"], attempt=str(attempt), error=str(exc),
                  conditions_complete=len(finished_rows(out)))
            raise
        print(job["name"], "finished", row["successful_tasks"], "successful", flush=True)

    rows = finished_rows(out)
    publish_summary(out)
    if args.stage == "dev":
        fixed_candidates = rank_policies(rows, token_budget=False)
        budget_candidates = rank_policies(rows, token_budget=True)
        write_json(out / "selection.json", {
            "fixed_k": fixed_candidates[0]["k"],
            "fixed_k_candidates": sorted(p["k"] for p in fixed_candidates),
            "budget": budget_candidates[0],
            "budget_candidates": budget_candidates,
            "development_scenes": sorted({row["scene"] for row in rows}),
            "low_rate": args.low_rate, "near_rate": args.near_rate, "drain": args.drain, "n": args.n,
        })
    state("complete", conditions_complete=len(rows))


if __name__ == "__main__":
    main()
