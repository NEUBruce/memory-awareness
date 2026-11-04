import json, os, subprocess, sys, time, signal, threading, urllib.request
from pathlib import Path
import httpx

PROJECT=Path.cwd()
OUT=Path(__file__).resolve().parent
SERVER=PROJECT.parent/'llama.cpp/build/bin/llama-server'
MODEL=Path('/tmp/agentserve-models/Qwen3-8B-Q4_K_M/Qwen3-8B-Q4_K_M.gguf')
ENV=os.environ.copy()
ENV['PATH']=str(PROJECT/'.venv/bin')+os.pathsep+ENV['PATH']
ARGS=[str(SERVER),'-m',str(MODEL),'--alias','edge-agent','--jinja','--host','127.0.0.1','--port','8080','--parallel','8','--ctx-size','131072','--gpu-layers','all','--fit','off','--flash-attn','on','--cache-ram','0','--no-context-shift','--threads','6','--threads-batch','6','--metrics','--chat-template-kwargs','{"enable_thinking":true}','--reasoning-format','deepseek','--temp','0.6','--top-p','0.95','--top-k','20','--min-p','0','--seed','300']
(OUT/'backend-command.json').write_text(json.dumps(ARGS,indent=2))

def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:p.kill();p.wait()

def ready(url,p):
    for _ in range(180):
        if p.poll() is not None:raise RuntimeError('Process exited before ready; inspect log')
        try:
            r=httpx.get(url,timeout=2)
            if r.status_code==200:return r.json()
        except httpx.HTTPError:pass
        time.sleep(1)
    raise RuntimeError('Readiness timeout: '+url)

PAYLOAD={'model':'edge-agent','messages':[{'role':'user','content':'Call get_weather to get the weather for San Diego. Use the tool now.'}],'tools':[{'type':'function','function':{'name':'get_weather','description':'Get weather for a city','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],'tool_choice':'auto','temperature':0.6,'top_p':0.95,'seed':300,'max_tokens':2048}

def smoke(url,name):
    r=httpx.post(url,json=PAYLOAD,timeout=120)
    data=r.json()
    (OUT/(name+'.json')).write_text(json.dumps({'status':r.status_code,'response':data},indent=2))
    r.raise_for_status()
    calls=data['choices'][0]['message'].get('tool_calls') or []
    assert calls and calls[0]['function']['name']=='get_weather', 'No parsed tool call'
    assert json.loads(calls[0]['function']['arguments']).get('city'), 'Missing tool argument'
    print(name,'HTTP 200, parsed tool call',flush=True)

def gpu_samples(stop_event,path):
    with path.open('w') as f:
        while not stop_event.is_set():
            r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
            f.write(json.dumps({'epoch':time.time(),'csv':r.stdout.strip(),'returncode':r.returncode})+'\n');f.flush()
            stop_event.wait(1)

for label,k,config in [('pilot',1,'pilot.yaml'),('K1',1,'workload.yaml'),('K2',2,'workload.yaml'),('K4',4,'workload.yaml'),('K8',8,'workload.yaml')]:
    server=None
    event=threading.Event()
    try:
        with (OUT/(label+'-llama.log')).open('w') as log:
            server=subprocess.Popen(ARGS,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        models=ready('http://127.0.0.1:8080/v1/models',server)
        (OUT/(label+'-models.json')).write_text(json.dumps(models,indent=2))
        print(label,'backend ready PID',server.pid,flush=True)
        if label=='pilot':
            smoke('http://127.0.0.1:8080/v1/chat/completions','smoke-direct-tools')
            gwenv=ENV|{'AGENT_K':'1','AGENT_UPSTREAM':'http://127.0.0.1:8080','AGENT_REQUEST_LOG':str(OUT/'smoke-requests.jsonl')}
            with (OUT/'smoke-gateway.log').open('w') as log:
                gateway=subprocess.Popen([sys.executable,'-m','uvicorn','agentserve.gateway:app','--host','127.0.0.1','--port','8001'],env=gwenv,stdout=log,stderr=subprocess.STDOUT)
            try:
                ready('http://127.0.0.1:8001/healthz',gateway)
                smoke('http://127.0.0.1:8001/task/debug/v1/chat/completions','smoke-gateway-tools')
            finally:stop(gateway)
            # Restart after smoke so the pilot also starts with a cold cache.
            stop(server)
            with (OUT/(label+'-llama.log')).open('a') as log:
                server=subprocess.Popen(ARGS,env=ENV,stdout=log,stderr=subprocess.STDOUT)
            ready('http://127.0.0.1:8080/v1/models',server)
        env=ENV|{'LLAMA_PID':str(server.pid)}
        thread=threading.Thread(target=gpu_samples,args=(event,OUT/(label+'-gpu.jsonl')))
        thread.start()
        print(label,'starting real tau2 workload',flush=True)
        with (OUT/(label+'-driver.log')).open('w') as log:
            run=subprocess.run(['bash','scripts/run_k.sh',str(k),str(OUT/config),str(OUT/label)],env=env,stdout=log,stderr=subprocess.STDOUT)
        event.set();thread.join()
        if run.returncode:raise RuntimeError(label+' driver failed')
        tasks=[json.loads(line) for line in (OUT/label/'tasks.jsonl').read_text().splitlines()]
        print(label,[(t['task_instance_id'],t['status'],t['scored'],t['success']) for t in tasks],flush=True)
        if not all(t['status']=='exited' and t['scored'] for t in tasks):raise RuntimeError(label+' had infrastructure/unscored tasks; stop sweep')
        if label=='pilot' and not any(t['success'] for t in tasks):raise RuntimeError('Pilot was scored but model did not succeed; inspect model quality before sweep')
    finally:
        event.set()
        stop(server)
subprocess.run([sys.executable,'-m','agentserve.analyze','--runs',*[str(OUT/x) for x in ['K1','K2','K4','K8']],'--out',str(OUT/'summary.csv'),'--plot'],check=True)
print('Baseline completed',OUT,flush=True)
