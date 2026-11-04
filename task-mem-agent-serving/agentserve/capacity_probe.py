"""Capacity-only local smoke; output caps never propagate to real task workloads."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import threading
import time

import httpx

from .common import read_jsonl
from .profile import resource_samples, stop_process, wait_ready


def probe(out, slots, backend_command, seed=300):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'preflight-command.json').exists():
        raise FileExistsError('Preflight already attempted; preserve evidence and use a new directory')
    command = json.loads(Path(backend_command).read_text())
    command[command.index('--parallel')+1] = str(slots)
    command += ['--kv-unified', '--kv-unified-per-slot', '32768', '--slots', '--perf',
                '--cache-type-k', 'f16', '--cache-type-v', 'f16']
    (out/'preflight-command.json').write_text(json.dumps(command, indent=2))
    stop = threading.Event()
    server = thread = None
    status = {'slots': slots, 'total_ctx': 131072, 'per_slot_limit': 32768,
              'passed_concurrent_tools': False, 'passed_input_capacity': False,
              'note': 'Capacity-only probes, explicit output caps do not apply to real tasks.'}
    async def tool_calls():
        async with httpx.AsyncClient(timeout=300) as client:
            async def one(i):
                body = {'model':'edge-agent', 'messages':[{'role':'user','content':f'Call get_weather for city TestCity{i} now.'}],
                        'tools':[{'type':'function','function':{'name':'get_weather','description':'Get city weather','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],
                        'temperature':0.6,'top_p':0.95,'seed':seed,'max_tokens':1024}
                begin=time.time()
                r=await client.post('http://127.0.0.1:8080/v1/chat/completions',json=body)
                data=r.json()
                (out/f'tool-{i}.json').write_text(json.dumps({'started_epoch':begin,'finished_epoch':time.time(),'status':r.status_code,'response':data},indent=2))
                r.raise_for_status()
                tools=data['choices'][0]['message'].get('tool_calls') or []
                assert tools and tools[0]['function']['name']=='get_weather'
                assert json.loads(tools[0]['function']['arguments']).get('city')
            await asyncio.gather(*(one(i) for i in range(slots)))
    try:
        with (out/'preflight-llama.log').open('w') as log:
            server=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        wait_ready('http://127.0.0.1:8080/v1/models',server)
        initial=httpx.get('http://127.0.0.1:8080/slots',timeout=5).json()
        assert len(initial)==slots and all(s['n_ctx']==32768 for s in initial)
        (out/'preflight-slots.json').write_text(json.dumps(initial,indent=2))
        thread=threading.Thread(target=resource_samples,args=(stop,out/'preflight-resources.jsonl','preflight'))
        thread.start()
        asyncio.run(tool_calls())
        status['passed_concurrent_tools']=True
        r=httpx.post('http://127.0.0.1:8080/v1/chat/completions',json={'model':'edge-agent','messages':[{'role':'user','content':'Capacity check.\n'+' hello'*18000+'\nPlease reply OK.'}],'temperature':0.6,'top_p':0.95,'seed':seed,'max_tokens':512},timeout=300)
        data=r.json()
        (out/'long-context.json').write_text(json.dumps({'status':r.status_code,'response':data},indent=2))
        r.raise_for_status()
        assert data['usage']['prompt_tokens']>16384
        status.update(passed_input_capacity=True,long_prompt_tokens=data['usage']['prompt_tokens'],long_completion_tokens=data['usage']['completion_tokens'],long_finish_reason=data['choices'][0]['finish_reason'],long_generation_limit=512)
    except Exception as exc:
        status['error_type']=type(exc).__name__
        status['error']=str(exc)
        raise
    finally:
        stop.set()
        if thread:thread.join(timeout=10)
        stop_process(server)
        samples=read_jsonl(out/'preflight-resources.jsonl') if (out/'preflight-resources.jsonl').exists() else []
        status['observed_peak_busy_slots']=max([sum(bool(s.get('is_processing')) for s in r.get('slots',[])) for r in samples],default=0)
        (out/'preflight-status.json').write_text(json.dumps(status,indent=2))
    if status['observed_peak_busy_slots']<slots:
        raise RuntimeError('Concurrent smoke did not demonstrate required busy slots')
    print(json.dumps(status),flush=True)
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--slots',type=int,required=True)
    parser.add_argument('--backend-command',required=True)
    args=parser.parse_args()
    probe(args.out,args.slots,args.backend_command)


if __name__=='__main__':
    main()
