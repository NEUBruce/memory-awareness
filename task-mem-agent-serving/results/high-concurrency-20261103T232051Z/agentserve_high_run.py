import json,os,subprocess,sys,shutil,time
from pathlib import Path
out=Path(Path('/tmp/agentserve-high-path').read_text());root=Path.cwd()
sys.executable=str(root/'.venv/bin/python')
base=json.loads((root/'results/qwen3-baseline-32k-20261103T042745Z/backend-command.json').read_text());base[0]='/tmp/agentserve-llama-compatible/bin/llama-server'
os.environ['LD_LIBRARY_PATH']='/tmp/agentserve-llama-compatible/bin'+os.pathsep+os.environ.get('LD_LIBRARY_PATH','')
(out/'backend-command.json').write_text(json.dumps(base,indent=2))
for source in ['agentserve/slot_calibrate.py','agentserve/capacity_probe.py','agentserve/gpu.py','agentserve/profile.py']:
 target=out/'source'/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
for source in ['/tmp/agentserve_high_prepare.py','/tmp/agentserve_runner_warmup.py','/tmp/agentserve_high_run.py']:
 shutil.copy2(source,out/Path(source).name)
shutil.copy2('/tmp/agentserve-llama-portable-build/CMakeCache.txt',out/'CMakeCache.txt')
(out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
protocol={'purpose':'Single-seed 24-task burst diagnostic, not a steady-state baseline','S':[8,16],'K':[8,12,16],'N':24,'seed':300,'max_steps':120,'subprocess_timeout_s':3600,'total_ctx':131072,'per_slot_cap':32768,'kv':'f16 unified','compatibility_library_path':os.environ['LD_LIBRARY_PATH'],'hardware':'RTX PRO 6000 Blackwell MIG 1g.24gb; cannot compare wall times with historical A30','condition_policy':'Stage A and stage B randomized independently with seed 300; B only after preflight. No optional K24 or extra repeats in this exploratory batch.'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
for slots,label in [(8,'A-S8'),(16,'B-S16')]:
 print('Capacity preflight S=',slots,flush=True)
 pre=out/f'preflight-S{slots}'
 if (pre/'preflight-status.json').exists():
  status=json.loads((pre/'preflight-status.json').read_text())
  rc=0 if status['passed_concurrent_tools'] and status['passed_input_capacity'] and status['observed_peak_busy_slots']>=slots else 1
 else:
  rc=subprocess.call([sys.executable,'-u','-m','agentserve.capacity_probe','--out',str(pre),'--slots',str(slots),'--backend-command',str(out/'backend-command.json')])
 if rc:
  (out/f'{label}-blocked.json').write_text(json.dumps({'reason':'Capacity preflight failed; see raw logs','returncode':rc,'epoch':time.time()},indent=2))
  raise SystemExit(rc)
 stage=out/label;stage.mkdir()
 for filename in ['manifest.json','selection.json','model.json']:
  shutil.copy2(out/filename,stage/filename)
 shutil.copy2(pre/'preflight-status.json',stage/'preflight-status.json')
 print('Starting stage',label,flush=True)
 with (out/f'{label}-console.log').open('w')as log:
  rc=subprocess.call([sys.executable,'-u','-m','agentserve.slot_calibrate','--out',str(stage),'--conditions',','.join(f'{slots}:{k}'for k in [8,12,16]),'--n','24','--seed','300','--timeout','3600','--backend-command',str(out/'backend-command.json')],stdout=log,stderr=subprocess.STDOUT)
 if rc:raise SystemExit(rc)
 print('Completed',label,flush=True)
(out/'completed.json').write_text(json.dumps({'epoch':time.time(),'note':'Both stages completed; analyze failures/quality before further runs.'},indent=2))
print('All six conditions complete',flush=True)
