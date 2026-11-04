import asyncio,json,os,subprocess,threading,time
from pathlib import Path
from datetime import datetime,timezone
import httpx
from agentserve.profile import wait_ready,stop_process,resource_samples

root=Path.cwd();out=root/'results'/('slot-calibration-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir();Path('/tmp/agentserve-slot-calibration-path').write_text(str(out))
base=json.loads((root/'results/qwen3-baseline-32k-20261103T042745Z/backend-command.json').read_text())
cmd=base.copy();cmd[cmd.index('--parallel')+1]='8'
cmd+=['--kv-unified','--kv-unified-per-slot','32768','--slots','--perf','--cache-type-k','f16','--cache-type-v','f16']
(out/'preflight-command.json').write_text(json.dumps(cmd,indent=2))
done=threading.Event();server=None;thread=None
async def calls():
    cities=['San Diego','Tokyo','Paris','London','Berlin','Sydney','Toronto','Singapore']
    async with httpx.AsyncClient(timeout=180) as client:
        async def one(city):
            body={'model':'edge-agent','messages':[{'role':'user','content':f'Call get_weather for {city} now.'}],
                  'tools':[{'type':'function','function':{'name':'get_weather','description':'Get city weather','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],
                  'temperature':0.6,'top_p':0.95,'seed':300,'max_tokens':512}
            start=time.time();r=await client.post('http://127.0.0.1:8080/v1/chat/completions',json=body)
            data=r.json();result={'city':city,'started_epoch':start,'finished_epoch':time.time(),'status':r.status_code,'response':data}
            (out/('smoke-'+city.replace(' ','-')+'.json')).write_text(json.dumps(result,indent=2))
            r.raise_for_status();tool=data['choices'][0]['message'].get('tool_calls') or []
            assert tool and tool[0]['function']['name']=='get_weather',city
            assert json.loads(tool[0]['function']['arguments']).get('city'),city
            return {'city':city,'status':r.status_code,'usage':data.get('usage'),'finish_reason':data['choices'][0]['finish_reason']}
        return await asyncio.gather(*(one(c) for c in cities))
try:
    with (out/'preflight-llama.log').open('w') as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    model=wait_ready('http://127.0.0.1:8080/v1/models',server)
    slots=httpx.get('http://127.0.0.1:8080/slots',timeout=5).json()
    assert len(slots)==8 and all(s['n_ctx']==32768 for s in slots),slots
    (out/'preflight-slots.json').write_text(json.dumps(slots,indent=2))
    thread=threading.Thread(target=resource_samples,args=(done,out/'preflight-resources.jsonl','preflight'))
    thread.start()
    result=asyncio.run(calls())
    (out/'preflight-tools-summary.json').write_text(json.dumps(result,indent=2))
    print('8 concurrent tool requests passed',flush=True)
    payload={'model':'edge-agent','messages':[{'role':'user','content':'Capacity check.\n'+' hello'*18000+'\nPlease reply OK.'}],
             'temperature':0.6,'top_p':0.95,'seed':300,'max_tokens':512}
    response=httpx.post('http://127.0.0.1:8080/v1/chat/completions',json=payload,timeout=180)
    data=response.json();(out/'preflight-long-context.json').write_text(json.dumps({'status':response.status_code,'response':data},indent=2))
    response.raise_for_status();assert data['usage']['prompt_tokens']>16384
    # This is a capacity probe; reaching the explicit smoke generation cap is not context exhaustion.
    print('Long request passed: prompt_tokens',data['usage']['prompt_tokens'],flush=True)
    (out/'preflight-status.json').write_text(json.dumps({
        'passed_concurrent_tools':True, 'passed_input_capacity':True,
        'slots':8, 'per_slot_limit':32768, 'total_ctx':131072,
        'long_prompt_tokens':data['usage']['prompt_tokens'],
        'long_completion_tokens':data['usage']['completion_tokens'],
        'long_finish_reason':data['choices'][0]['finish_reason'],
        'long_generation_limit':512,
        'note':'Capacity-only probe; explicit smoke output cap does not apply to macrobenchmark tasks.'},indent=2))
finally:
    done.set()
    if thread:thread.join(timeout=10)
    stop_process(server)
status=json.loads((out/'preflight-status.json').read_text())
samples=[json.loads(line) for line in (out/'preflight-resources.jsonl').read_text().splitlines()]
status['observed_peak_busy_slots']=max([sum(bool(slot.get('is_processing')) for slot in sample.get('slots',[])) for sample in samples],default=0)
(out/'preflight-status.json').write_text(json.dumps(status,indent=2))
print('Results:',out,flush=True)
