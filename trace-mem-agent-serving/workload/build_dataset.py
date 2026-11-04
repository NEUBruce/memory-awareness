#!/usr/bin/env python3
"""Turn the proxy's recorded tau2-bench traffic into the replay dataset.

Input
  --bodies  logs/bodies_<NAME>.jsonl   (written by proxy --log-bodies during workload/collect.sh)
  --sims    tau2 results JSON(s)        (optional; adds task_id / reward / termination reason)

Output (in --out, default data/)
  traces.jsonl          one line per agent LLM call: the exact messages + tools that were sent,
                        prompt/completion token counts, whether it ended in a tool call
  tasks.csv             one row per agent task: steps, context growth, tokens, reward, split, class
  mixes/*.json          frozen workload mixes: dev_{short,long,mixed}, heldout_{short,long,mixed}
  dataset_stats.json    summary numbers for the report
  fig_dataset.png       CDFs, steps per task, context growth curves

How tasks are reconstructed: tau2 is stateless toward the server, so every agent
call re-sends the whole conversation. Call n+1 of a task therefore starts with
exactly the messages of call n. We group calls by that prefix relation, which
also works when several simulations ran concurrently. Requests from the user
simulator (system prompt with <scenario>, no tools) are not agent steps and are
only used for timing statistics.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def system_text(messages):
    for m in messages or []:
        if m.get("role") == "system":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def is_agent_request(req):
    if req.get("tools"):
        return True
    sys_txt = system_text(req.get("messages"))
    if "<policy>" in sys_txt:
        return True
    return False


def canon(m):
    tcs = m.get("tool_calls") or []
    tc_key = json.dumps([
        ((tc.get("function") or {}).get("name") or tc.get("name"),
         (tc.get("function") or {}).get("arguments") or tc.get("arguments"))
        for tc in tcs], sort_keys=True, ensure_ascii=False)
    c = m.get("content")
    if not isinstance(c, str):
        c = json.dumps(c, ensure_ascii=False) if c is not None else ""
    return (m.get("role"), c, tc_key, m.get("tool_call_id") or "")


def first_user_text(messages):
    for m in messages or []:
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return None


def load_entries(paths):
    entries = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("status") == 200 and isinstance(e.get("request"), dict) and isinstance(e.get("response"), dict):
                    entries.append(e)
    entries.sort(key=lambda e: e["t_arrive"])
    return entries


def group_tasks(agent_entries):
    """Assign each agent call to a task by the message-prefix relation."""
    tasks = []  # each: {"last": [canon...], "steps": [entry...]}
    for e in agent_entries:
        msgs = [canon(m) for m in e["request"]["messages"]]
        best, best_len = None, -1
        for t in tasks:
            last = t["last"]
            if len(last) <= len(msgs) and msgs[:len(last)] == last and len(last) > best_len:
                best, best_len = t, len(last)
        if best is None:
            tasks.append({"last": msgs, "steps": [e]})
        elif best_len == len(msgs):
            best["steps"][-1] = e  # identical re-send (client retry): keep the latest
        else:
            best["last"] = msgs
            best["steps"].append(e)
    return tasks


def load_sims(paths):
    """first-user-message text -> list of simulation summaries (in file order)."""
    index = {}
    for p in paths:
        try:
            data = json.load(open(p))
        except Exception as ex:
            print(f"[dataset] could not read {p}: {ex}")
            continue
        for s in data.get("simulations", []):
            key = first_user_text(s.get("messages"))
            if key is None:
                continue
            reward = (s.get("reward_info") or {}).get("reward")
            index.setdefault(key, []).append({
                "task_id": str(s.get("task_id")), "reward": reward,
                "termination_reason": s.get("termination_reason"), "trial": s.get("trial"),
            })
    return index


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))
    return xs[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bodies", nargs="+", default=["logs/bodies_collect_airline.jsonl"])
    ap.add_argument("--sims", nargs="*", default=[], help="tau2 results JSON file(s); globs allowed")
    ap.add_argument("--out", default="data")
    ap.add_argument("--min-steps", type=int, default=2, help="drop tasks with fewer agent calls")
    args = ap.parse_args()

    sim_paths = []
    for s in args.sims:
        sim_paths += glob.glob(os.path.expanduser(s))
    entries = load_entries(args.bodies)
    agent_entries = [e for e in entries if is_agent_request(e["request"])]
    user_entries = [e for e in entries if not is_agent_request(e["request"])]
    print(f"[dataset] {len(entries)} OK requests: {len(agent_entries)} agent, {len(user_entries)} user-simulator")
    if not agent_entries:
        sys.exit("[dataset] no agent requests found — did collection go through the proxy with --log-bodies?")

    groups = group_tasks(agent_entries)
    sim_index = load_sims(sim_paths)
    if sim_paths:
        print(f"[dataset] loaded {sum(len(v) for v in sim_index.values())} tau2 simulations from {len(sim_paths)} file(s)")

    tasks = []
    seen_ids = {}
    for gi, g in enumerate(groups):
        steps = g["steps"]
        if len(steps) < args.min_steps:
            continue
        key_txt = first_user_text(steps[0]["request"]["messages"])
        info = {}
        if key_txt is not None and sim_index.get(key_txt):
            info = sim_index[key_txt].pop(0)
        task_id = info.get("task_id") or f"g{gi:03d}"
        n = seen_ids.get(task_id, 0)
        seen_ids[task_id] = n + 1
        task_key = task_id if n == 0 else f"{task_id}_t{n}"
        rec_steps = []
        for i, e in enumerate(steps):
            req, resp = e["request"], e["response"]
            usage = resp.get("usage") or {}
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            timings = resp.get("timings") or {}
            gap = None
            if i + 1 < len(steps):
                gap = steps[i + 1]["t_arrive"] - e["t_done"]
            rec_steps.append({
                "task_key": task_key, "task_id": task_id, "step": i, "n_steps": len(steps),
                "messages": req.get("messages"), "tools": req.get("tools"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "ends_with_tool_call": bool(msg.get("tool_calls")),
                "finish_reason": choice.get("finish_reason"),
                "observed_latency_s": round(e["t_done"] - e["t_dispatch"], 4),
                "observed_prompt_ms": timings.get("prompt_ms"),
                "observed_predicted_ms": timings.get("predicted_ms"),
                "gap_after_s": round(gap, 4) if gap is not None else None,
            })
        pts = [s["prompt_tokens"] or 0 for s in rec_steps]
        cts = [s["completion_tokens"] or 0 for s in rec_steps]
        tasks.append({
            "task_key": task_key, "task_id": task_id, "n_steps": len(rec_steps),
            "n_tool_steps": sum(s["ends_with_tool_call"] for s in rec_steps),
            "first_prompt_tokens": pts[0], "final_prompt_tokens": max(pts),
            "total_prompt_tokens": sum(pts), "total_completion_tokens": sum(cts),
            "mean_completion_tokens": round(sum(cts) / len(cts), 1),
            "wall_time_s": round(steps[-1]["t_done"] - steps[0]["t_arrive"], 2),
            "reward": info.get("reward"), "termination_reason": info.get("termination_reason"),
            "steps": rec_steps,
        })
    if not tasks:
        sys.exit("[dataset] no tasks with enough steps")

    # ---- stratified dev / held-out split, then short / long by global median final context
    tasks.sort(key=lambda t: (t["final_prompt_tokens"], t["task_key"]))
    for i in range(0, len(tasks), 2):
        pair = tasks[i:i + 2]
        pair.sort(key=lambda t: hashlib.md5(t["task_key"].encode()).hexdigest())
        for j, t in enumerate(pair):
            t["split"] = "dev" if j == 0 else "heldout"
    if len(tasks) % 2 == 1:
        tasks[-1]["split"] = "dev" if hashlib.md5(tasks[-1]["task_key"].encode()).digest()[0] % 2 == 0 else "heldout"
    median_final = statistics.median(t["final_prompt_tokens"] for t in tasks)
    for t in tasks:
        t["length_class"] = "short" if t["final_prompt_tokens"] <= median_final else "long"

    os.makedirs(os.path.join(args.out, "mixes"), exist_ok=True)
    with open(os.path.join(args.out, "traces.jsonl"), "w") as f:
        for t in tasks:
            for s in t["steps"]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    cols = ["task_key", "task_id", "split", "length_class", "n_steps", "n_tool_steps",
            "first_prompt_tokens", "final_prompt_tokens", "total_prompt_tokens",
            "total_completion_tokens", "mean_completion_tokens", "wall_time_s", "reward", "termination_reason"]
    with open(os.path.join(args.out, "tasks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in tasks:
            w.writerow({c: t.get(c) for c in cols})
    mixes = {}
    for split in ("dev", "heldout"):
        in_split = [t for t in tasks if t["split"] == split]
        mixes[f"{split}_short"] = [t["task_key"] for t in in_split if t["length_class"] == "short"]
        mixes[f"{split}_long"] = [t["task_key"] for t in in_split if t["length_class"] == "long"]
        mixes[f"{split}_mixed"] = [t["task_key"] for t in in_split]
    for name, keys in mixes.items():
        with open(os.path.join(args.out, "mixes", f"{name}.json"), "w") as f:
            json.dump({"name": name, "task_keys": keys}, f, indent=1)

    # ---- statistics
    all_steps = [s for t in tasks for s in t["steps"]]
    pts = [s["prompt_tokens"] or 0 for s in all_steps]
    cts = [s["completion_tokens"] or 0 for s in all_steps]
    long_final = [t["final_prompt_tokens"] for t in tasks if t["length_class"] == "long"]
    short_final = [t["final_prompt_tokens"] for t in tasks if t["length_class"] == "short"]
    user_lat = [e["t_done"] - e["t_dispatch"] for e in user_entries]
    tool_gaps = [s["gap_after_s"] for s in all_steps if s["ends_with_tool_call"] and s["gap_after_s"] is not None]
    text_gaps = [s["gap_after_s"] for s in all_steps if not s["ends_with_tool_call"] and s["gap_after_s"] is not None]
    rewards = [t["reward"] for t in tasks if t["reward"] is not None]
    stats = {
        "n_tasks": len(tasks), "n_agent_steps": len(all_steps),
        "n_user_sim_requests": len(user_entries),
        "split_sizes": {k: len(v) for k, v in mixes.items()},
        "median_final_prompt_tokens": median_final,
        "steps_per_task": {"p50": pct([t["n_steps"] for t in tasks], 50), "p90": pct([t["n_steps"] for t in tasks], 90),
                           "max": max(t["n_steps"] for t in tasks)},
        "prompt_tokens_per_step": {"p50": pct(pts, 50), "p90": pct(pts, 90), "max": max(pts)},
        "completion_tokens_per_step": {"p50": pct(cts, 50), "p90": pct(cts, 90), "max": max(cts)},
        "final_context_short": {"p50": pct(short_final, 50), "p90": pct(short_final, 90)},
        "final_context_long": {"p50": pct(long_final, 50), "p90": pct(long_final, 90), "max": max(long_final) if long_final else None},
        "input_output_token_ratio": round(sum(pts) / max(1, sum(cts)), 1),
        "tool_call_step_fraction": round(sum(s["ends_with_tool_call"] for s in all_steps) / len(all_steps), 3),
        "observed_user_sim_latency_s": {"p50": pct(user_lat, 50), "p90": pct(user_lat, 90)},
        "observed_gap_after_tool_call_s": {"p50": pct(tool_gaps, 50)},
        "observed_gap_after_text_reply_s": {"p50": pct(text_gaps, 50)},
        "mean_reward": round(sum(rewards) / len(rewards), 3) if rewards else None,
        "n_tasks_with_reward": len(rewards),
    }
    with open(os.path.join(args.out, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))
    if long_final:
        p50 = pct(long_final, 50)
        print(f"\n[dataset] long tasks end at ~{p50} prompt tokens (p50).")
        for ctx in (16384, 32768, 65536):
            print(f"          -c {ctx}: about {ctx // max(1, p50)} long agents fit at their final step")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
        from plots import plot_dataset
        fig = plot_dataset(tasks, os.path.join(args.out, "fig_dataset.png"))
        print(f"[dataset] wrote {fig}")
    except Exception as e:
        print(f"[dataset] plotting skipped: {e!r}")
    print(f"[dataset] wrote {args.out}/traces.jsonl, tasks.csv, mixes/, dataset_stats.json")


if __name__ == "__main__":
    main()
