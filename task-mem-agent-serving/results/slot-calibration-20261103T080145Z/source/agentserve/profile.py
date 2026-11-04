"""Sequential, cold-backend task profiling across tau2 domains."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

import httpx
import yaml

from .analyze import percentile
from .common import append_jsonl, read_jsonl


def select_tasks(data_root, domains, count, seed):
    if count != 6:
        raise ValueError('This protocol selects exactly two tasks in each of three action-count strata')
    rng = random.Random(seed)
    selected = []
    for domain in domains:
        folder = Path(data_root)/'tau2'/'domains'/domain
        train = set(json.loads((folder/'split_tasks.json').read_text())['train'])
        tasks = [t for t in json.loads((folder/'tasks.json').read_text()) if t['id'] in train]
        rng.shuffle(tasks)
        tasks.sort(key=lambda t: len((t.get('evaluation_criteria') or {}).get('actions') or []))
        for i, stratum in enumerate(['lower_actions', 'middle_actions', 'upper_actions']):
            group = tasks[len(tasks)*i//3:len(tasks)*(i+1)//3]
            for task in rng.sample(group, 2):
                selected.append({'domain': domain, 'task_id': task['id'], 'split': 'train',
                                 'selection_stratum': stratum,
                                 'expected_action_count': len((task.get('evaluation_criteria') or {}).get('actions') or [])})
    rng.shuffle(selected)
    for i, task in enumerate(selected):
        task['instance_id'] = f"{task['domain']}-{i:02d}-{hashlib.sha256(task['task_id'].encode()).hexdigest()[:8]}"
        task['arrival_s'] = 0.0
    return selected


def stop_process(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def wait_ready(url, proc):
    with httpx.Client(timeout=2) as client:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError('Backend exited before readiness; inspect backend log')
            try:
                response = client.get(url)
                if response.status_code == 200:
                    return response.json()
            except httpx.HTTPError:
                pass
            time.sleep(1)
    raise RuntimeError('Backend readiness timeout')


def resource_samples(stop, out, instance):
    keys = ['id', 'n_ctx', 'is_processing', 'id_task', 'n_prompt_tokens',
            'n_prompt_tokens_processed', 'n_prompt_tokens_cache']
    with httpx.Client(timeout=2) as client:
        while not stop.is_set():
            start = time.perf_counter()
            record = {'epoch': time.time(), 'task_instance_id': instance}
            for name in ['memory.current', 'memory.max', 'memory.events', 'cpu.stat']:
                try:
                    text = (Path('/sys/fs/cgroup')/name).read_text().strip()
                    record[name] = int(text) if text.isdigit() else text
                except OSError:
                    pass
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True)
            record['gpu_csv'] = gpu.stdout.strip()
            record['gpu_returncode'] = gpu.returncode
            try:
                slots = client.get('http://127.0.0.1:8080/slots')
                slots.raise_for_status()
                record['slots'] = [{**{k: s.get(k) for k in keys},
                                    'n_decoded': (s.get('next_token') or [{}])[0].get('n_decoded')}
                                   for s in slots.json()]
            except (httpx.HTTPError, ValueError, TypeError, IndexError):
                record['slots_error'] = True
            record['sample_wall_ms'] = (time.perf_counter()-start)*1000
            append_jsonl(out, record)
            stop.wait(max(0.0, 1.0-(time.perf_counter()-start)))


def _total(rows, field):
    values = [r[field] for r in rows if isinstance(r.get(field), (int, float))]
    return sum(values) if values else None


def summarize_task(root, event, *, persist=True):
    folder = root/event['instance_id']
    tasks = read_jsonl(folder/'tasks.jsonl')
    task = tasks[0] if tasks else {'status': 'driver_error', 'success': None, 'scored': False}
    requests = sorted(read_jsonl(folder/'requests.jsonl'), key=lambda r: r.get('step_index') or 0)
    tools = read_jsonl(folder/'tools.jsonl')
    calls = read_jsonl(folder/'llm_calls.jsonl')
    agent_calls = [r for r in calls if r['caller'] == 'agent']
    user_calls = [r for r in calls if r['caller'] == 'user']
    agent_tools = [r for r in tools if r['requestor'] == 'assistant']
    user_tools = [r for r in tools if r['requestor'] == 'user']
    tokens = [r['prompt_tokens'] for r in requests if isinstance(r.get('prompt_tokens'), (int, float))]
    memory = read_jsonl(folder/'memory.jsonl')
    resource = read_jsonl(root/(event['instance_id']+'-resources.jsonl'))
    gpu_used, gpu_util = [], []
    for sample in resource:
        for line in sample.get('gpu_csv', '').splitlines():
            try:
                parts = line.split(',')
                gpu_used.append(float(parts[1])/1024)
                gpu_util.append(float(parts[3]))
            except (ValueError, IndexError):
                pass
    result = None
    if task.get('tau2_result_path'):
        path = Path(task['tau2_result_path'])
        if path.exists():
            target = folder/'tau2-result.json'
            shutil.copy2(path, target)
            result = next((s for s in json.loads(path.read_text()).get('simulations', [])
                           if str(s.get('task_id')) == event['task_id']), None)
    reward_info = (result or {}).get('reward_info') or {}
    raw_tool_count = len(tools)
    scope = 'unfiltered_without_simulation_window'
    if result and result.get('start_time') and result.get('end_time'):
        begin = datetime.fromisoformat(result['start_time']).timestamp()
        end = datetime.fromisoformat(result['end_time']).timestamp()
        tools = [r for r in tools if begin <= r.get('started_epoch', -1) <= end]
        calls = [r for r in calls if begin <= r.get('started_epoch', -1) <= end]
        scope = 'simulation_time_window_excludes_evaluator_replay'
        agent_calls = [r for r in calls if r['caller'] == 'agent']
        user_calls = [r for r in calls if r['caller'] == 'user']
        agent_tools = [r for r in tools if r['requestor'] == 'assistant']
        user_tools = [r for r in tools if r['requestor'] == 'user']
    logical_context = [r['prompt_tokens']+r['completion_tokens'] for r in requests
                       if isinstance(r.get('prompt_tokens'), int) and isinstance(r.get('completion_tokens'), int)]
    ordered_calls = sorted(agent_calls, key=lambda r: r.get('started_epoch', 0))
    gaps = [b['started_epoch']-a['finished_epoch'] for a,b in zip(ordered_calls, ordered_calls[1:])
            if a.get('finished_epoch') is not None and b.get('started_epoch') is not None]
    runtime = read_jsonl(folder/'runtime.jsonl')
    entry_epoch = next((r['epoch'] for r in runtime if r.get('event') == 'entry'), None)
    ready_epoch = next((r['epoch'] for r in runtime if r.get('event') == 'cli_ready'), None)
    row = {**event, 'status': task['status'], 'scored': task['scored'], 'success': task['success'],
           'reward': task.get('reward'), 'termination_reason': task.get('termination_reason'),
           'task_wall_s': task.get('task_wall_s'), 'sim_duration_s': task.get('sim_duration_s'),
           'entry_to_cli_ready_s': ready_epoch-entry_epoch if ready_epoch is not None and entry_epoch is not None else None,
           'pre_simulation_s': begin-task['dispatch_epoch'] if scope.startswith('simulation') and task.get('dispatch_epoch') is not None else None,
           'post_simulation_s': task['finished_epoch']-end if scope.startswith('simulation') and task.get('finished_epoch') is not None else None,
           'llm_steps': len(requests), 'agent_client_calls': len(agent_calls), 'user_llm_calls': len(user_calls),
           'agent_tool_calls': len(agent_tools), 'user_tool_calls': len(user_tools),
           'tool_timing_scope': scope, 'raw_tool_record_count': raw_tool_count,
           'excluded_tool_records': raw_tool_count-len(tools),
           'tool_error_count': sum(bool(r.get('tool_error')) or r.get('status') == 'error' for r in tools),
           'initial_prompt_tokens': tokens[0] if tokens else None,
           'max_prompt_tokens': max(tokens) if tokens else None,
           'prompt_growth_tokens': tokens[-1]-tokens[0] if tokens else None,
           'max_logical_request_context_tokens': max(logical_context) if logical_context else None,
           'prompt_tokens_total': _total(requests, 'prompt_tokens'),
           'completion_tokens_total': _total(requests, 'completion_tokens'),
           'median_completion_tokens': percentile([r.get('completion_tokens') for r in requests], 50),
           'max_completion_tokens': max([r['completion_tokens'] for r in requests if r.get('completion_tokens') is not None], default=None),
           'cached_tokens_total_reported': _total(requests, 'cached_tokens_reported'),
           'request_queue_s': (_total(requests, 'queue_ms') or 0)/1000,
           'backend_http_s': (_total(requests, 'backend_ms') or 0)/1000,
           'prefill_s_reported': _total(requests, 'prompt_ms'),
           'decode_s_reported': _total(requests, 'predicted_ms'),
           'agent_client_s': _total(agent_calls, 'wall_s'), 'user_client_s': _total(user_calls, 'wall_s'),
           'agent_step_gap_median_s': percentile(gaps, 50),
           'agent_step_gap_max_s': max(gaps) if gaps else None,
           'agent_step_gap_total_s': sum(gaps) if gaps else None,
           'agent_tool_s': _total(agent_tools, 'tool_wall_s'), 'user_tool_s': _total(user_tools, 'tool_wall_s'),
           'reasoning_chars_agent': _total(agent_calls, 'reasoning_chars'),
           'truncated_requests': sum(r.get('finish_reason') == 'length' for r in requests),
           'request_errors': sum(r.get('status') != 'ok' for r in requests),
           'llm_client_errors': sum(r.get('status') != 'ok' for r in calls),
           'peak_backend_rss_gib': max([r['process_rss_bytes']/2**30 for r in memory if r.get('process_rss_bytes') is not None], default=None),
           'peak_gpu_gib': max(gpu_used) if gpu_used else None,
           'mean_gpu_util_percent': sum(gpu_util)/len(gpu_util) if gpu_util else None,
           'peak_cgroup_memory_gib': max([r['memory.current']/2**30 for r in resource if isinstance(r.get('memory.current'), int)], default=None),
           'slots_sample_count': sum('slots' in r for r in resource),
           'reward_breakdown': reward_info.get('reward_breakdown'),
           'result_path': str(folder/'tau2-result.json') if result else None}
    for k in ['prefill_s_reported', 'decode_s_reported']:
        if row[k] is not None:
            row[k] /= 1000
    if row['truncated_requests']:
        row['outcome_category'] = 'truncated_output_or_context'
    elif row['scored'] and row['termination_reason'] == 'max_steps':
        row['outcome_category'] = 'step_limit_scored_failure'
    elif row['scored']:
        row['outcome_category'] = 'successful' if row['success'] else 'scored_task_failure'
    elif row['status'] == 'timeout':
        row['outcome_category'] = 'timeout'
    elif any(r.get('status') == 'error' for r in user_calls):
        row['outcome_category'] = 'user_llm_error'
    elif row['request_errors'] or any(r.get('status') == 'error' for r in agent_calls):
        row['outcome_category'] = 'agent_llm_or_backend_error'
    else:
        row['outcome_category'] = 'runner_or_model_output_error'
    row['step_limit_reached'] = row['termination_reason'] == 'max_steps'
    row['complete_uncensored_trace'] = bool(row['scored'] and not row['truncated_requests'] and not row['request_errors']
                                          and row['termination_reason'] not in ('max_steps', 'too_many_errors'))
    if row['sim_duration_s'] is not None:
        accounted = sum(row[k] or 0 for k in ['agent_client_s', 'user_client_s', 'agent_tool_s', 'user_tool_s'])
        row['simulation_unattributed_s'] = row['sim_duration_s']-accounted
    if persist:
        append_jsonl(root/'profiles.jsonl', row)
    return row


def write_summary(out):
    rows = read_jsonl(out/'profiles.jsonl')
    if not rows:
        return
    with (out/'profiles.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for domain in sorted({r['domain'] for r in rows}):
        tasks = [r for r in rows if r['domain'] == domain]
        summary.append({'domain': domain, 'tasks': len(tasks), 'scored': sum(r['scored'] for r in tasks),
                        'successful': sum(r['success'] is True for r in tasks),
                        **{key+'_median': percentile([r.get(key) for r in tasks], 50) for key in
                           ['task_wall_s', 'sim_duration_s', 'llm_steps', 'agent_tool_calls', 'user_tool_calls',
                            'initial_prompt_tokens', 'max_prompt_tokens', 'completion_tokens_total',
                            'max_completion_tokens', 'agent_client_s', 'user_client_s', 'peak_gpu_gib']},
                        'truncated_requests': sum(r['truncated_requests'] for r in tasks),
                        'request_errors': sum(r['request_errors'] for r in tasks)})
    (out/'domain-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (out/'domain-summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--baseline', default='results/qwen3-baseline-32k-20261103T042745Z')
    parser.add_argument('--seed', type=int, default=300)
    parser.add_argument('--per-domain', type=int, default=6)
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--manifest', help='Reuse a frozen task manifest, e.g. for a separate step-limit sensitivity run')
    parser.add_argument('--max-steps', type=int)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if args.summarize_only:
        events = json.loads((out/'manifest.json').read_text())
        rows = [summarize_task(out, event, persist=False) for event in events
                if (out/event['instance_id']/'tasks.jsonl').exists()]
        temp = out/'profiles.rebuilt.jsonl'
        temp.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
        temp.replace(out/'profiles.jsonl')
        write_summary(out)
        return
    if out.exists():
        raise FileExistsError('Use a new output directory')
    baseline = Path(args.baseline).resolve()
    cfg = yaml.safe_load((baseline/'workload.yaml').read_text())
    root = Path(cfg['tau2']['root'])
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError('max-steps must be positive')
        cfg['tau2']['max_steps'] = args.max_steps
    events = json.loads(Path(args.manifest).read_text()) if args.manifest else select_tasks(root/'data', ['airline', 'retail', 'telecom'], args.per_domain, args.seed)
    if not events:
        raise ValueError('Task manifest must be nonempty')
    command = json.loads((baseline/'backend-command.json').read_text())
    command += ['--slots', '--perf']
    if not Path(command[command.index('-m')+1]).exists():
        raise FileNotFoundError('Model weights missing')
    for port in [8001, 8080]:
        import socket
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Port {port} is already occupied')
    out.mkdir(parents=True)
    (out/'manifest.json').write_text(json.dumps(events, ensure_ascii=False, indent=2))
    (out/'backend-command.json').write_text(json.dumps(command, indent=2))
    shutil.copy2(baseline/'model.json', out/'model.json')
    (out/'python-packages.json').write_text(json.dumps({d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}, indent=2))
    protocol = {'purpose': 'Low-load development-task profiling; not a load/scheduling comparison',
                'selection_seed': args.seed, 'selection': ('Reused frozen manifest: '+str(Path(args.manifest).resolve())) if args.manifest else 'Two train tasks sampled from each rank tertile of expected action count, per domain; randomized execution order.',
                'K': 1, 'N': 1, 'S': 4, 'ctx_per_slot': 32768, 'tool_delay_s': 0,
                'cold_start': 'Backend restarted before every task; no previous task prefix retained.',
                'tau2_commit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
                'llama_commit': subprocess.check_output(['git', '-C', str(Path(command[0]).parents[2]), 'rev-parse', 'HEAD'], text=True).strip(),
                'cpu_max': Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                'memory_max': Path('/sys/fs/cgroup/memory.max').read_text().strip(),
                'max_steps': cfg['tau2']['max_steps'], 'timeout_s': cfg['workload']['timeout_s'],
                'sampling': cfg['tau2']['agent_args'], 'note': 'Each task is an independent subprocess. Keep failures and capacity truncation in the profile.'}
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    for name in ['driver.py', 'tau2_entry.py', 'instrumentation.py', 'gateway.py', 'monitor.py', 'profile.py']:
        target = out/'source'/'agentserve'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).parent/name, target)
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    print('Profile directory:', out, flush=True)
    for i, event in enumerate(events):
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg['tau2']['domain'] = event['domain']
        trial_cfg['tau2']['task_split'] = 'train'
        trial_cfg['workload'].update(max_agent_tasks=1, tool_delay_s=0, tasks=[event])
        config = out/(event['instance_id']+'.yaml')
        config.write_text(yaml.safe_dump(trial_cfg, sort_keys=False))
        server = None
        done = threading.Event()
        thread = None
        try:
            with (out/(event['instance_id']+'-llama.log')).open('w') as log:
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            wait_ready('http://127.0.0.1:8080/v1/models', server)
            thread = threading.Thread(target=resource_samples,
                                      args=(done, out/(event['instance_id']+'-resources.jsonl'), event['instance_id']))
            thread.start()
            print(f"[{i+1}/{len(events)}] {event['domain']} {event['instance_id']} start", flush=True)
            with (out/(event['instance_id']+'-driver.log')).open('w') as log:
                run = subprocess.run(['bash', 'scripts/run_k.sh', '1', str(config), str(out/event['instance_id'])],
                                     env=env|{'LLAMA_PID': str(server.pid)}, stdout=log, stderr=subprocess.STDOUT)
            done.set()
            thread.join()
            row = summarize_task(out, event)
            write_summary(out)
            print(f"[{i+1}/{len(events)}] status={row['status']} success={row['success']} "
                  f"steps={row['llm_steps']} wall={row['task_wall_s']} user_s={row['user_client_s']}", flush=True)
            if run.returncode and not (out/event['instance_id']/'tasks.jsonl').exists():
                raise RuntimeError('Driver did not produce task records')
        finally:
            done.set()
            if thread:
                thread.join(timeout=10)
            stop_process(server)
    print('All domain profiles finished:', out, flush=True)


if __name__ == '__main__':
    main()
