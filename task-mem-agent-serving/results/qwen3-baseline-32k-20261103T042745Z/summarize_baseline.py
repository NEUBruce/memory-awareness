import json,csv,shutil
from pathlib import Path
from agentserve.analyze import summarize,percentile
OUT=Path(__file__).resolve().parent

def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []

rows=[];details=[]
for label in ['pilot','K1','K2','K4']:
    folder=OUT/label
    if not (folder/'metadata.json').exists():continue
    row=summarize(folder)
    req=read(folder/'requests.jsonl');tasks=read(folder/'tasks.jsonl');tools=read(folder/'tools.jsonl')
    events=[]
    for r in req:
        if r.get('admitted_epoch') and r.get('finished_epoch'):
            events.extend([(r['admitted_epoch'],1),(r['finished_epoch'],-1)])
    active=peak=0
    for _,d in sorted(events):active+=d;peak=max(active,peak)
    gpu=[]
    for r in read(OUT/(label+'-gpu.jsonl')):
        for line in r.get('csv','').splitlines():
            try:gpu.append(float(line.split(',')[1])/1024)
            except (ValueError,IndexError):pass
    row.update(observed_peak_active=peak,peak_device_gpu_gib=max(gpu) if gpu else None,
               request_errors=sum(r.get('status')!='ok' for r in req),
               truncated_requests=sum(r.get('finish_reason')=='length' for r in req),
               usage_missing_requests=sum(r.get('prompt_tokens') is None or r.get('completion_tokens') is None for r in req))
    cached=[r['cached_tokens_reported'] for r in req if isinstance(r.get('cached_tokens_reported'),(int,float))]
    row['cached_tokens_total_reported']=sum(cached) if cached else None
    row['cached_prompt_fraction_reported']=sum(cached)/row['input_tokens_total'] if cached and row['input_tokens_total'] else None
    rows.append(row)
    result_dir=folder/'tau2-results';result_dir.mkdir(exist_ok=True)
    for t in tasks:
        tid=t['task_instance_id'];tr=[r for r in req if r.get('task_instance_id')==tid]
        tr.sort(key=lambda r:r.get('step_index') or 0)
        tool=[r for r in tools if r.get('task_instance_id')==tid and r.get('requestor')=='assistant']
        details.append({'run':label,'instance_id':tid,'task_id':t['task_id'],'status':t['status'],'scored':t['scored'],'success':t['success'],'reward':t.get('reward'),'task_wall_s':t['task_wall_s'],'sim_duration_s':t.get('sim_duration_s'),'termination_reason':t.get('termination_reason'),'llm_steps':len(tr),'tool_calls':len(tool),'first_prompt_tokens':tr[0].get('prompt_tokens') if tr else None,'max_prompt_tokens':max([r.get('prompt_tokens') or 0 for r in tr],default=None),'completion_tokens':sum(r.get('completion_tokens') or 0 for r in tr),'queue_sum_s':sum(r.get('queue_ms') or 0 for r in tr)/1000,'backend_sum_s':sum(r.get('backend_ms') or 0 for r in tr)/1000})
        if t.get('tau2_result_path'):shutil.copy2(t['tau2_result_path'],result_dir/(tid+'.json'))
for name,data in [('extended-summary',rows),('task-details',details)]:
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2))
    if data:
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print(json.dumps(rows,indent=2))
