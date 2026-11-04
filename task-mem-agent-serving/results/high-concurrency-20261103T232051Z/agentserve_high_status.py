from pathlib import Path
import json,time,psutil
from agentserve.common import read_jsonl
out=Path(Path('/tmp/agentserve-high-path').read_text())
info={'out':str(out),'completed':(out/'completed.json').exists()}
try:
 p=psutil.Process(int((out/'orchestrator-pid').read_text()));info['orchestrator_status']=p.status()
except psutil.Error:info['orchestrator_status']='gone'
for stage in ['A-S8','B-S16']:
 folder=out/stage
 if not folder.exists():continue
 completed=read_jsonl(folder/'conditions.jsonl')if(folder/'conditions.jsonl').exists()else[]
 info[stage]={'completed':[{'run':r['run'],'tasks':r['num_tasks'],'scored':r['scored_tasks'],'success':r['successful_tasks'],'span_s':round(r['observed_span_s'],1),'gw_peak':r['observed_peak_gateway_active'],'busy_peak':r['sampled_peak_busy_slots'],'deferred_peak':r['sampled_peak_backend_deferred'],'errors':r['request_errors']}for r in completed]}
 for d in sorted(folder.glob('S*K*')):
  if not d.is_dir()or d.name in {r['run']for r in completed}:continue
  tasks=read_jsonl(d/'tasks.jsonl')if(d/'tasks.jsonl').exists()else[]
  req=read_jsonl(d/'requests.jsonl')if(d/'requests.jsonl').exists()else[]
  rpath=folder/(d.name+'-resources.jsonl');res=read_jsonl(rpath)if rpath.exists()else[]
  wpath=folder/(d.name+'-workers.jsonl');workers=read_jsonl(wpath)if wpath.exists()else[]
  last=workers[-1]if workers else{}
  info[stage]['running']={'condition':d.name,'task_rows':len(tasks),'success':sum(t.get('success')is True for t in tasks),'request_rows':len(req),'request_errors':sum(r.get('status')!='ok'for r in req),'elapsed_sample_s':round(res[-1]['epoch']-res[0]['epoch'])if res else None,'gateway':last.get('gateway'),'workers':last.get('worker_count'),'worker_uss_gib':round((last.get('worker_uss_sum_bytes')or 0)/2**30,2),'busy':sum(bool(s.get('is_processing'))for s in res[-1].get('slots',[]))if res else None,'gpu_csv':res[-1].get('gpu_csv')if res else None}
info['memory.events']=Path('/sys/fs/cgroup/memory.events').read_text().strip()
info['console_tail']=(out/'console.log').read_text().splitlines()[-2:]
print(json.dumps(info,ensure_ascii=False))
