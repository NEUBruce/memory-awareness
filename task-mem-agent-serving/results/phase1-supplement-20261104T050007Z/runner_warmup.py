import os,json,subprocess,sys,time,signal
from pathlib import Path
import psutil
out=Path(Path('/tmp/agentserve-supplement-path').read_text());manifest=json.loads((out/'manifest.json').read_text())
worker='''import json,sys,time\nfrom pathlib import Path\nfrom tau2 import cli\nfrom tau2.registry import registry\nenv=registry.get_env_constructor(sys.argv[1])()\ntasks=registry.get_tasks_loader(sys.argv[1])('train')\nPath(sys.argv[2]).write_text(json.dumps({'domain':sys.argv[1],'loaded_tasks':len(tasks)}))\nrelease=Path(sys.argv[3])\nfor _ in range(2400):\n if release.exists():break\n time.sleep(.1)\n'''
(out/'runner-warmup-worker.py').write_text(worker)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
for n in [16,24]:
 d=out/f'runner-warmup-N{n}';d.mkdir();release=d/'release';processes=[];before=Path('/sys/fs/cgroup/memory.events').read_text();start=time.time();samples=[]
 try:
  for i,e in enumerate(manifest[:n]):
   with (d/f'{i}.log').open('w') as log:
    processes.append(subprocess.Popen([sys.executable,str(out/'runner-warmup-worker.py'),e['domain'],str(d/f'{i}.ready.json'),str(release)],env=env,stdout=log,stderr=subprocess.STDOUT))
  stable=0
  while time.time()-start<180:
   count=sum((d/f'{i}.ready.json').exists()for i in range(n));rss=uss=0
   for p in processes:
    if p.poll()is not None:raise RuntimeError('Warmup worker exited early')
    try:
     mem=psutil.Process(p.pid).memory_full_info();rss+=mem.rss;uss+=mem.uss
    except psutil.NoSuchProcess:pass
   sample={'epoch':time.time(),'ready_count':count,'worker_uss_sum_bytes':uss,'worker_rss_sum_bytes':rss,'memory.current':int(Path('/sys/fs/cgroup/memory.current').read_text()),'cpu.stat':Path('/sys/fs/cgroup/cpu.stat').read_text()};samples.append(sample)
   with(d/'resources.jsonl').open('a')as f:f.write(json.dumps(sample)+'\n')
   if count==n:stable+=1
   if stable>=5:break
   time.sleep(1)
  else:raise RuntimeError('Warmup readiness timeout')
  after=Path('/sys/fs/cgroup/memory.events').read_text()
  parse=lambda s:{k:int(v)for k,v in (line.split()for line in s.splitlines())}
  delta={k:v-parse(before)[k]for k,v in parse(after).items()}
  status={'N':n,'passed':delta['oom']==0 and delta['oom_kill']==0,'duration_s':time.time()-start,'peak_uss_gib':max(r['worker_uss_sum_bytes']for r in samples)/2**30,'peak_rss_gib':max(r['worker_rss_sum_bytes']for r in samples)/2**30,'peak_cgroup_gib':max(r['memory.current']for r in samples)/2**30,'memory_events_delta':delta,'note':'Imports CLI and initializes real domain DB/tasks, no model/API calls; excludes model loaded memory and full simulation growth.'}
  (d/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
  if not status['passed']:raise RuntimeError('N resource precheck failed')
 finally:
  release.touch()
  for p in processes:
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:p.kill();p.wait()
