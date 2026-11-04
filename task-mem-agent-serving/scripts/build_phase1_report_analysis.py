"""Audit and figures for the Phase 1 report; reads preserved data only."""
import collections
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from agentserve.common import read_jsonl
from agentserve.analyze import percentile
from agentserve.supplement_report import idle_fraction

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/high-concurrency-20261103T232051Z'
NEW=ROOT/'results/phase1-supplement-20261104T050007Z'
OUT=ROOT/'results/phase1-report-analysis'
OUT.mkdir(exist_ok=True)
rows=[];requests=[];traces=[]
def savefig(fig,name):
    fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=170);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)
for source,summary in [('initial',OLD/'extended-summary.json'),('supplement',NEW/'summary.json')]:
    for original in json.loads(summary.read_text()):
        r=dict(original);r['source']=source
        parent=OLD/('A-S8'if r['S']==8 else'B-S16') if source=='initial'else NEW/r['job']
        folder=parent/r['run'];task=read_jsonl(folder/'tasks.jsonl');req=read_jsonl(folder/'requests.jsonl');tools=read_jsonl(folder/'tools.jsonl');calls=read_jsonl(folder/'llm_calls.jsonl')
        manifest=json.loads((parent/'manifest.json').read_text());ids={e['instance_id']for e in manifest}
        assert len(task)==len(manifest)==len({t['task_instance_id']for t in task}) and {t['task_instance_id']for t in task}==ids
        assert r['num_tasks']==len(task) and r['scored_tasks']==sum(t['scored']for t in task)
        events=json.loads((parent/(r['run']+'-resource-events.json')).read_text())['delta'];assert not any(events['memory.events'].values())
        log=(parent/(r['run']+'-llama.log')).read_text(errors='replace')
        r['KV_warnings']=log.count('failed to find free space in the KV cache')
        r['fatal_KV_events']=sum('Context size has been exceeded.'in l and 'off ='in l and 'n_batch ='in l and 'ret ='in l for l in log.splitlines())
        r['error_attempts']=sum(t['status']!='ok'for t in req)
        assert r['request_errors']==r['error_attempts']
        r['max_length_tokens']=[t['prompt_tokens']+t['completion_tokens']for t in req if t.get('finish_reason')=='length']
        assert all(n==32768 for n in r['max_length_tokens'])
        r['agent_llm_final_errors']=sum(c['caller']=='agent'and c['status']!='ok'for c in calls)
        r['user_llm_final_errors']=sum(c['caller']=='user'and c['status']!='ok'for c in calls)
        r['decode_reported_s']=sum(t.get('predicted_ms')or 0 for t in req)/1000
        r['prefill_reported_s']=sum(t.get('prompt_ms')or 0 for t in req)/1000
        r['decode_share_of_successful_request_timing']=r['decode_reported_s']/(r['decode_reported_s']+r['prefill_reported_s'])
        if r.get('family')=='tools':
            res=read_jsonl(parent/(r['run']+'-resources.jsonl'));start=min(t['received_epoch']for t in req);end=max(t['finished_epoch']for t in req)
            r['idle_agent_window']=idle_fraction(res,start,end)
            r['post_agent_tail_s']=max(t['finished_epoch']for t in task)-end
            execution=[t for t in tools if t.get('phase')=='execution' and t.get('requestor')in ['assistant','agent']]
            assert all(t['controlled_delay_s']==r['tool_delay_s'] and t['tool_wall_s']+.002>=r['tool_delay_s']for t in execution)
            assert all(not t['controlled_delay_s']for t in tools if t.get('phase')=='state_replay')
            r['user_wall_total_s']=sum(c['wall_s']for c in calls if c['caller']=='user')
        rows.append(r)
        requests.extend(dict(t,condition=r['run'],source=source,job=r.get('job'))for t in req)
        for t in task:
            valid=[q for q in req if q['task_instance_id']==t['task_instance_id']and q.get('prompt_tokens')is not None]
            if valid:
                ordered=sorted(valid,key=lambda q:q['received_epoch'])
                traces.append({'source':source,'job':r.get('job'),'condition':r['run'],'seed':r['seed'],'instance_id':t['task_instance_id'],'domain':t['domain'],'prompt_tokens':[q['prompt_tokens']for q in ordered],'success':t['success']})
valid=[r for r in requests if r['status']=='ok'and isinstance(r.get('prompt_tokens'),int)]
paired=[r for r in rows if (r['source']=='initial'and r['S']==16 and r['K']in [8,12])or(r.get('family')=='repeat')]
assert len(paired)==6
aggregate={}
for k in [8,12]:
    group=[r for r in paired if r['K']==k]
    aggregate[str(k)]={'runs':len(group),'seeds':[r['seed']for r in group],'submitted':sum(r['num_tasks']for r in group),'success':sum(r['successful_tasks']for r in group),'mean_run_goodput':statistics.mean(r['successful_goodput_per_min']for r in group),'run_goodput_min':min(r['successful_goodput_per_min']for r in group),'run_goodput_max':max(r['successful_goodput_per_min']for r in group),'pooled_goodput':60*sum(r['successful_tasks']for r in group)/sum(r['observed_span_s']for r in group),'http_errors':sum(r['request_errors']for r in group),'request_attempts':sum(r['request_count']for r in group)}
metrics={'notes':'Descriptive paired development workload analysis; no new inference; requests are not independent task samples. Cross-allocation runs not concatenated into one K curve.','executions':sum(r['num_tasks']for r in rows),'scored':sum(r['scored_tasks']for r in rows),'conditions':len(rows),'request_attempts':len(requests),'successful_request_observations':len(valid),'error_attempts':len(requests)-len(valid),'length_requests':sum(len(r['max_length_tokens'])for r in rows),'paired_repeats':aggregate,'rows':rows,'coverage':{key:{str(p):percentile((r[key]for r in valid),p)for p in [0,25,50,75,95,100]}for key in ['prompt_tokens','completion_tokens']}}
assert metrics['executions']==312 and metrics['scored']==306
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
# Matched repeated points, no unsupported confidence intervals.
fig,axes=plt.subplots(2,2,figsize=(11,8))
colors={300:'#4c78a8',301:'#f58518',302:'#54a24b'}
for seed in [300,301,302]:
    pair=sorted([r for r in paired if r['seed']==seed],key=lambda r:r['K'])
    for ax,key,scale,title in [(axes[0,0],'successful_goodput_per_min',1,'Successful tasks / min'),(axes[0,1],'observed_span_s',1/60,'Batch wall time (min)'),(axes[1,0],'task_e2e_p95_s',1/60,'Task E2E P95 (min; 24 tasks/run)'),(axes[1,1],'output_tokens_total',1/1000,'Output tokens (thousands)')]:
        ax.plot([r['K']for r in pair],[r[key]*scale for r in pair],'-o',label=f'seed {seed}',color=colors[seed]);ax.set_title(title);ax.set_xticks([8,12]);ax.set_xlabel('Gateway K');ax.grid(alpha=.2)
axes[0,0].legend();fig.suptitle('S16, N24, shared KV 128k: seed300 on allocation A; seeds301/302 on B')
savefig(fig,'paired-repeats')
# Relative length coverage and actual prompt growth on one full, error-free group.
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,key,title in [(axes[0],'prompt_tokens','Prompt tokens: observed coverage'),(axes[1],'completion_tokens','Completion tokens (incl. thinking)')]:
    values=np.sort([r[key]for r in valid]);ax.plot(values,np.arange(1,len(values)+1)/len(values));ax.set_title(title);ax.set_ylabel('Empirical CDF');ax.set_xlabel('Tokens');ax.grid(alpha=.2)
axes[1].set_xscale('log')
for t in traces:
    if t['source']=='supplement'and t['job']=='repeat-seed301'and t['condition']=='S16K8':
        axes[2].plot(range(1,len(t['prompt_tokens'])+1),t['prompt_tokens'],alpha=.45,linewidth=1)
axes[2].set_title('All 24 task traces: K8, seed301');axes[2].set_xlabel('Agent request index');axes[2].set_ylabel('Prompt tokens');axes[2].grid(alpha=.2)
fig.suptitle('Coverage is descriptive; repeated requests are not independent task samples')
savefig(fig,'workload-and-growth')
# Controlled tool delays. Task paths differ: show outputs and success beside wall time.
tools=sorted([r for r in rows if r.get('family')=='tools'],key=lambda r:r['tool_delay_s'])
fig,axes=plt.subplots(1,3,figsize=(13,4));x=np.arange(3);labels=[str(int(r['tool_delay_s']))for r in tools]
axes[0].bar(x,[100*r['backend_empty_fraction_agent_to_task_end']for r in tools],label='First Agent request to last task end');axes[0].plot(x,[100*r['idle_agent_window']for r in tools],'o',color='black',label='First to last Agent request');axes[0].set_ylabel('No busy backend slots (%)');axes[0].legend(fontsize=7)
axes[1].bar(x,[r['observed_span_s']/60 for r in tools]);axes[1].set_ylabel('Batch wall time (min)')
axes[2].bar(x,[r['output_tokens_total']/1000 for r in tools]);axes[2].set_ylabel('Output tokens (thousands)')
for i,r in enumerate(tools):axes[2].text(i,r['output_tokens_total']/1000,f"success {r['successful_tasks']}/8",ha='center',va='bottom',fontsize=8)
for ax in axes:ax.set_xticks(x,labels);ax.set_xlabel('Extra delay per Agent tool call (s)')
fig.suptitle('S16, K=N=8; fixed 8-task subset; seed300; one run per delay')
savefig(fig,'tool-delay')
# K12 can also exhaust the shared pool; no physical OOM is required.
folder=NEW/'repeat-seed302/S16K12';req=read_jsonl(folder/'requests.jsonl');first=min(r['finished_epoch']for r in req if r['status']!='ok');res=read_jsonl(NEW/'repeat-seed302/S16K12-resources.jsonl');window=[r for r in res if first-90<=r['epoch']<=first+90]
fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True);x=[r['epoch']-first for r in window]
axes[0].plot(x,[sum(s.get('n_prompt_tokens')or 0 for s in r['slots'])for r in window],label='Sum of logical slot counters (proxy)');axes[0].axhline(131072,color='red',ls='--',label='Pool budget 131072');axes[0].set_ylabel('Logical tokens');axes[0].legend()
axes[1].plot(x,[sum(bool(s['is_processing'])for s in r['slots'])for r in window],label='Busy slots');axes[1].set_ylabel('Busy slots');axes[1].set_xlabel('Seconds relative to first HTTP 500');axes[1].legend()
for ax in axes:ax.axvline(0,color='black',ls=':');ax.grid(alpha=.2)
fig.suptitle('S16/K12, seed302: one shared-KV failure; 12 HTTP 500 attempts; all tasks recover\nLogical counters may include pending tokens/shared prefixes; not exact physical KV occupancy')
savefig(fig,'k12-capacity-failure')
print(json.dumps({k:metrics[k]for k in ['executions','scored','conditions','request_attempts','successful_request_observations','error_attempts','length_requests','paired_repeats','coverage']},indent=2))
