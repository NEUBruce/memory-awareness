import json,hashlib,random,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
root=Path.cwd();out=root/'results'/('high-concurrency-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));out.mkdir()
Path('/tmp/agentserve-high-path').write_text(str(out))
ref=root/'results/qwen3-baseline-32k-20261103T042745Z'
model=json.loads((ref/'model.json').read_text());part=Path(model['path']+'.part')
h=hashlib.sha256()
with part.open('rb') as f:
 for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
assert h.hexdigest()==model['sha256'];assert part.stat().st_size==model['size'];part.rename(model['path'])
(out/'model.json').write_text(json.dumps(model,indent=2))
data=Path('/home/hal217/private/tau2-bench-verified/data/tau2/domains')
old=json.loads((root/'results/domain-profile-20261103T050752Z/manifest.json').read_text());rng=random.Random(300);selected=list(old)
for domain in ['airline','retail','telecom']:
 folder=data/domain;train=set(json.loads((folder/'split_tasks.json').read_text())['train'])
 tasks=[t for t in json.loads((folder/'tasks.json').read_text()) if t['id'] in train]
 existing={e['task_id'] for e in old if e['domain']==domain}
 rng.shuffle(tasks);tasks.sort(key=lambda t:len((t.get('evaluation_criteria')or{}).get('actions')or[]))
 # Add one low and one high action-count task, supplementing the two-per-tertile profile.
 for i in [0,2]:
  group=[t for t in tasks[len(tasks)*i//3:len(tasks)*(i+1)//3] if t['id'] not in existing]
  task=rng.choice(group);existing.add(task['id'])
  selected.append(dict(domain=domain,task_id=task['id'],split='train',selection_stratum=['lower_actions','middle_actions','upper_actions'][i],expected_action_count=len((task.get('evaluation_criteria')or{}).get('actions')or[])))
rng.shuffle(selected)
for i,e in enumerate(selected):
 e['instance_id']=f"{e['domain']}-{i:02d}-{hashlib.sha256(e['task_id'].encode()).hexdigest()[:8]}";e['arrival_s']=0.0
assert len(selected)==24 and len({(e['domain'],e['task_id']) for e in selected})==24
(out/'manifest.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
selection={'seed':300,'description':'Retain 18 original train profile tasks; add one lower-action and one upper-action rank-tertile train task per domain, excluding prior selections. Randomize frozen order. No success-based selection.','counts':{d:sum(e['domain']==d for e in selected)for d in ['airline','retail','telecom']}}
(out/'selection.json').write_text(json.dumps(selection,indent=2))
meta={'created_utc':datetime.now(timezone.utc).isoformat(),'hardware_changed_from_previous_A30':True,'gpu_smi':subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout,'gpu_smi_L':subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True).stdout,'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'memory_max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),'memory_events_initial':Path('/sys/fs/cgroup/memory.events').read_text(),'llama_commit':subprocess.check_output(['git','-C','../llama.cpp','rev-parse','HEAD'],text=True).strip(),'tau2_commit':subprocess.check_output(['git','-C','/home/hal217/private/tau2-bench-verified','rev-parse','HEAD'],text=True).strip()}
(out/'environment.json').write_text(json.dumps(meta,indent=2));print(out)
