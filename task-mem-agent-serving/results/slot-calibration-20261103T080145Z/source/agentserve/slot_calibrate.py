"""Paired real-agent burst calibration of unified-KV slot capacity."""
from __future__ import annotations

import argparse
import copy
import csv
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
import psutil
import yaml

from .analyze import summarize
from .common import append_jsonl, read_jsonl
from .profile import resource_samples, stop_process, wait_ready


def sample_workers_and_gateway(stop, out, root_pid):
    root = psutil.Process(root_pid)
    with httpx.Client(timeout=2) as client:
        while not stop.is_set():
            start = time.perf_counter()
            record = {'epoch': time.time()}
            try:
                response = client.get('http://127.0.0.1:8001/scheduler/status')
                response.raise_for_status()
                record['gateway'] = response.json()
            except (httpx.HTTPError, ValueError):
                record['gateway_unavailable'] = True
            workers = []
            try:
                children = root.children(recursive=True)
            except psutil.Error:
                children = []
            for child in children:
                try:
                    if 'agentserve.tau2_entry' not in child.cmdline():
                        continue
                    mem = child.memory_info()
                    cpu = child.cpu_times()
                    item = {'pid': child.pid, 'rss_bytes': mem.rss,
                            'cpu_s': cpu.user+cpu.system}
                    try:
                        item['uss_bytes'] = child.memory_full_info().uss
                    except (psutil.Error, AttributeError):
                        item['uss_bytes'] = None
                    workers.append(item)
                except psutil.Error:
                    pass
            record['workers'] = workers
            record['worker_count'] = len(workers)
            record['worker_rss_sum_bytes'] = sum(w['rss_bytes'] for w in workers)
            record['worker_uss_sum_bytes'] = sum(w['uss_bytes'] for w in workers) if all(w['uss_bytes'] is not None for w in workers) else None
            record['sample_wall_ms'] = (time.perf_counter()-start)*1000
            append_jsonl(out, record)
            stop.wait(max(0, 1-(time.perf_counter()-start)))


def metrics_dict(text):
    result = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        try:
            key, value = line.split(None, 1)
            result[key] = float(value)
        except ValueError:
            continue
    return result


def summarize_condition(root, name, slots, k):
    folder = root/name
    row = summarize(folder)
    requests = read_jsonl(folder/'requests.jsonl')
    tasks = read_jsonl(folder/'tasks.jsonl')
    resources = read_jsonl(root/(name+'-resources.jsonl'))
    workers = read_jsonl(root/(name+'-workers.jsonl'))
    memory = read_jsonl(folder/'memory.jsonl')
    events = [(r['admitted_epoch'], 1) for r in requests if r.get('admitted_epoch') is not None]
    events += [(r['finished_epoch'], -1) for r in requests if r.get('admitted_epoch') is not None and r.get('finished_epoch') is not None]
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    gpu = []
    for resource in resources:
        for line in resource.get('gpu_csv', '').splitlines():
            try:
                gpu.append(float(line.split(',')[1])/1024)
            except (ValueError, IndexError):
                pass
    totals = sum(r.get('prompt_tokens') or 0 for r in requests)
    cached = sum(r.get('cached_tokens_reported') or 0 for r in requests)
    row.update(S=slots, mode='unified', N=8, seed=300,
               observed_peak_gateway_active=peak,
               sampled_peak_busy_slots=max([sum(bool(s.get('is_processing')) for s in r.get('slots', [])) for r in resources], default=None),
               sampled_peak_backend_processing=max([r['llamacpp_requests_processing'] for r in memory if r.get('llamacpp_requests_processing') is not None], default=None),
               sampled_peak_backend_deferred=max([r['llamacpp_requests_deferred'] for r in memory if r.get('llamacpp_requests_deferred') is not None], default=None),
               sampled_peak_gateway_waiting=max([r['gateway']['waiting'] for r in workers if r.get('gateway')], default=None),
               peak_gpu_gib=max(gpu) if gpu else None,
               peak_cgroup_gib=max([r['memory.current']/2**30 for r in resources if isinstance(r.get('memory.current'), int)], default=None),
               peak_worker_count=max([r['worker_count'] for r in workers], default=None),
               peak_worker_uss_sum_gib=max([r['worker_uss_sum_bytes']/2**30 for r in workers if r.get('worker_uss_sum_bytes') is not None], default=None),
               request_errors=sum(r.get('status') != 'ok' for r in requests),
               truncated_requests=sum(r.get('finish_reason') == 'length' for r in requests),
               step_limit_tasks=sum(t.get('termination_reason') == 'max_steps' for t in tasks),
               cached_prompt_fraction=cached/totals if totals else None,
               output_tokens_per_observed_s=row['output_tokens_total']/row['observed_span_s'] if row['observed_span_s'] else None,
               max_logical_request_context=max([r['prompt_tokens']+r['completion_tokens'] for r in requests if isinstance(r.get('prompt_tokens'), int) and isinstance(r.get('completion_tokens'), int)], default=None))
    target = folder/'tau2-results'
    target.mkdir(exist_ok=True)
    for task in tasks:
        if task.get('tau2_result_path'):
            source = Path(task['tau2_result_path'])
            if source.exists():
                shutil.copy2(source, target/(task['task_instance_id']+'.json'))
    append_jsonl(root/'conditions.jsonl', row)
    all_rows = read_jsonl(root/'conditions.jsonl')
    with (root/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(all_rows)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='Prepared directory with manifest.json and preflight-status.json')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if (out/'conditions.jsonl').exists():
        raise FileExistsError('Calibration already has results; use a new directory')
    preflight = json.loads((out/'preflight-status.json').read_text())
    if not preflight['passed_input_capacity'] or not preflight['passed_concurrent_tools']:
        raise RuntimeError('Preflight did not demonstrate required capacity')
    reference = Path('results/qwen3-baseline-32k-20261103T042745Z')
    cfg = yaml.safe_load((reference/'workload.yaml').read_text())
    cfg['tau2'].update(task_split='train', max_steps=120, seed=300)
    cfg['workload'].update(max_agent_tasks=8, timeout_s=1800, tool_delay_s=0,
                           tasks=json.loads((out/'manifest.json').read_text()))
    (out/'workload.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    base = json.loads((reference/'backend-command.json').read_text())
    conditions = [('S4K4',4,4), ('S8K4',8,4), ('S8K8',8,8)]
    random.Random(300).shuffle(conditions)
    runner_limits = {'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'NUMEXPR_NUM_THREADS':'1'}
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    (out/'protocol.json').write_text(json.dumps({
        'purpose':'Three-condition burst calibration, not a statistical baseline or a sustained-arrival capacity estimate',
        'selection':'3 airline and 3 retail tasks at minimum/upper-median/maximum profiled duration; 2 telecom at duration extremes. No success-based selection.',
        'task_count':8,'arrivals':'All at 0 seconds, same frozen task order for every condition',
        'order':conditions,'seed':300,'N':8,'max_steps':120,'execution_timeout_s':1800,
        'timeout_note':'Existing driver subprocess timeout; no waiting for Agent capacity because exactly N tasks are submitted.',
        'kv':'f16 unified, total 131072 tokens, per-slot maximum 32768, RAM prompt cache 0',
        'runner_env':runner_limits,'note':'Server retains original thread flags; runner BLAS/OpenMP limits applied identically in all conditions. Independent agent paths can vary.'},indent=2))
    shutil.copy2(reference/'model.json',out/'model.json')
    source = out/'source'/'agentserve'
    source.mkdir(parents=True, exist_ok=True)
    for name in ['slot_calibrate.py','profile.py','driver.py','gateway.py','admission.py','monitor.py','tau2_entry.py','instrumentation.py','analyze.py','common.py']:
        shutil.copy2(Path(__file__).parent/name,source/name)
    for name,slots,k in conditions:
        server = None
        run = None
        stop = threading.Event()
        threads = []
        try:
            command = base.copy()
            command[command.index('--parallel')+1] = str(slots)
            command += ['--kv-unified','--kv-unified-per-slot','32768','--slots','--perf','--cache-type-k','f16','--cache-type-v','f16']
            (out/(name+'-backend-command.json')).write_text(json.dumps(command,indent=2))
            with (out/(name+'-llama.log')).open('w') as log:
                server = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            wait_ready('http://127.0.0.1:8080/v1/models',server)
            status = httpx.get('http://127.0.0.1:8080/slots',timeout=5).json()
            assert len(status)==slots and all(s['n_ctx']==32768 for s in status)
            (out/(name+'-initial-slots.json')).write_text(json.dumps(status,indent=2))
            threads.append(threading.Thread(target=resource_samples,args=(stop,out/(name+'-resources.jsonl'),name)))
            threads[0].start()
            print(name,'ready; launching 8 real agent tasks',flush=True)
            with (out/(name+'-driver.log')).open('w') as log:
                run = subprocess.Popen(['bash','scripts/run_k.sh',str(k),str(out/'workload.yaml'),str(out/name)],
                                       env=env|runner_limits|{'LLAMA_PID':str(server.pid)},stdout=log,stderr=subprocess.STDOUT)
            threads.append(threading.Thread(target=sample_workers_and_gateway,args=(stop,out/(name+'-workers.jsonl'),run.pid)))
            threads[-1].start()
            rc = run.wait()
            stop.set()
            for thread in threads:thread.join(timeout=10)
            final = httpx.get('http://127.0.0.1:8080/metrics',timeout=5)
            (out/(name+'-final-metrics.txt')).write_text(final.text)
            (out/(name+'-final-metrics.json')).write_text(json.dumps(metrics_dict(final.text),indent=2))
            row = summarize_condition(out,name,slots,k)
            print(name,json.dumps({key:row[key] for key in ['scored_tasks','successful_tasks','observed_span_s','task_e2e_p50_s','peak_gpu_gib','observed_peak_gateway_active','sampled_peak_busy_slots','request_errors','truncated_requests']}),flush=True)
            if rc:
                raise RuntimeError('Driver failed; inspect preserved logs')
        finally:
            stop.set()
            if run and run.poll() is None:
                try:
                    descendants = psutil.Process(run.pid).children(recursive=True)
                except psutil.Error:
                    descendants=[]
                for child in reversed(descendants):
                    try:child.terminate()
                    except psutil.Error:pass
                stop_process(run)
            for thread in threads:thread.join(timeout=10)
            stop_process(server)
    print('Calibration complete:',out,flush=True)


if __name__=='__main__':
    main()
