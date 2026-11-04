"""Post-run audit using only preserved measurements; no inference/API calls."""
import json,collections,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agentserve.common import read_jsonl
from agentserve.analyze import percentile
out=Path('results/high-concurrency-20261103T232051Z').resolve()
manifest=json.loads((out/'manifest.json').read_text());expected={r['instance_id']for r in manifest}
rows=json.loads((out/'extended-summary.json').read_text());audit=[]
for row in rows:
 stage='A-S8'if row['S']==8 else'B-S16';folder=out/stage/row['run']
 tasks=read_jsonl(folder/'tasks.jsonl');req=read_jsonl(folder/'requests.jsonl');calls=read_jsonl(folder/'llm_calls.jsonl')
 assert len(tasks)==24 and {r['task_instance_id']for r in tasks}==expected
 assert len({r['task_instance_id']for r in tasks})==24
 task_map={r['task_instance_id']:r for r in tasks}
 errors=[r for r in req if r.get('status')!='ok'];length=[r for r in req if r.get('finish_reason')=='length']
 log=(out/stage/(row['run']+'-llama.log')).read_text(errors='replace')
 user=[r['wall_s']for r in calls if r.get('caller')=='user']
 events=json.loads((out/stage/(row['run']+'-resource-events.json')).read_text())['delta']
 rec={'condition':row['run'],'declared_tasks':24,'recorded_tasks':len(tasks),'scored_tasks':sum(r.get('scored')is True for r in tasks),'status_counts':dict(collections.Counter(r['status']for r in tasks)),
      'http_status_counts':dict(collections.Counter(str(r.get('http_status'))for r in req)),
      'error_attempts':len(errors),'tasks_with_error_attempts':len({r['task_instance_id']for r in errors}),
      'failed_llm_client_calls':sum(r.get('caller')=='agent' and r.get('status')!='ok'for r in calls),
      'kv_batch_shrink_warning_count':log.count('failed to find free space in the KV cache'),
      'fatal_kv_decoder_episodes':sum('Context size has been exceeded.'in l and 'off ='in l and 'n_batch ='in l and 'ret ='in l for l in log.splitlines()),
      'user_wall_p50_s':percentile(user,50),'user_wall_p95_s':percentile(user,95),
      'mean_cpu_cores_cgroup':events['cpu.stat']['usage_usec']/1e6/row['observed_span_s'],
      'cpu_throttled_period_fraction':events['cpu.stat']['nr_throttled']/events['cpu.stat']['nr_periods'],
      'memory_events_delta':events['memory.events'],
      'length_records':[{'task_instance_id':r['task_instance_id'],'prompt_tokens':r['prompt_tokens'],'completion_tokens':r['completion_tokens'],'total':r['prompt_tokens']+r['completion_tokens'],'task_success':task_map[r['task_instance_id']]['success'],'task_termination':task_map[r['task_instance_id']].get('termination_reason')}for r in length]}
 audit.append(rec)
# Failure-window logical slot counters are a proxy, not a physical KV allocation measurement.
req=read_jsonl(out/'B-S16/S16K16/requests.jsonl');errors=[r for r in req if r.get('status')!='ok'];first=min(r['finished_epoch']for r in errors)
res=read_jsonl(out/'B-S16/S16K16-resources.jsonl');near=[s for s in res if first-6<=s['epoch']<first]
window=[s for s in res if first-90<=s['epoch']<=first+90]
proxies=[{'epoch':s['epoch'],'relative_to_first_500_s':s['epoch']-first,'busy':sum(bool(r['is_processing'])for r in s['slots']),
          'logical_tokens_sum':sum(r.get('n_prompt_tokens')or 0 for r in s['slots']),
          'largest_slot_logical_tokens':max(r.get('n_prompt_tokens')or 0 for r in s['slots'])}for s in window]
report={'groups':audit,'total_task_executions':sum(r['recorded_tasks']for r in audit),'total_scored':sum(r['scored_tasks']for r in audit),'first_error_epoch':first,'failure_proxy_nearest_before':next(r for r in reversed(proxies)if r['epoch']<first),'proxy_note':'Sum of runtime logical slot token counters; may include pending batch tokens and duplicate shared prefixes. Not exact physical KV occupancy.','failure_window_proxy':proxies}
(out/'audited-analysis.json').write_text(json.dumps(report,indent=2))
fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
x=[r['relative_to_first_500_s']for r in proxies]
axes[0].plot(x,[r['logical_tokens_sum']for r in proxies],label='Sum of logical slot token counters');axes[0].axhline(131072,color='red',ls='--',label='Configured total pool (131072)');axes[0].set_ylabel('Logical tokens (proxy)');axes[0].legend(loc='upper left')
axes[1].plot(x,[r['largest_slot_logical_tokens']for r in proxies],label='Largest individual slot');axes[1].axhline(32768,color='red',ls='--',label='Per-slot cap (32768)');axes[1].set_ylabel('Logical tokens');axes[1].legend(loc='upper left')
axes[2].plot(x,[r['busy']for r in proxies],label='Busy slots')
bins=collections.Counter(math.floor((r['finished_epoch']-first)/5)*5 for r in errors if -90<=r['finished_epoch']-first<=90)
axes[2].bar(list(bins),list(bins.values()),width=4,alpha=.4,label='HTTP 500 attempts / 5s');axes[2].set_ylabel('Requests / slots');axes[2].set_xlabel('Seconds relative to first HTTP 500 response');axes[2].legend(loc='upper left')
for ax in axes:ax.axvline(0,color='black',ls=':',alpha=.5);ax.grid(alpha=.2)
fig.suptitle('S16/K16: shared KV pressure and correlated request failures\nLogical counters are not physical KV allocation; GPU memory stays preallocated')
fig.tight_layout();fig.savefig(out/'kv-failure-window.png',dpi=160);plt.close(fig)
print(json.dumps({'executions':report['total_task_executions'],'scored':report['total_scored'],'nearest_before_failure':report['failure_proxy_nearest_before'],'groups':[{'condition':r['condition'],'KV_warnings':r['kv_batch_shrink_warning_count'],'fatal_episodes':r['fatal_kv_decoder_episodes'],'lengths':len(r['length_records'])}for r in audit]},indent=2))
