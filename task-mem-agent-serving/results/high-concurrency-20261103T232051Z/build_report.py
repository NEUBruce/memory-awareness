import json,csv,math,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agentserve.common import read_jsonl
from agentserve.analyze import percentile
out=Path(sys.argv[1])if len(sys.argv)>1 else Path(Path('/tmp/agentserve-high-path').read_text())
rows=[]; task_rows=[]
def mean_interval(samples,fn):
 pairs=[(a,b)for a,b in zip(samples,samples[1:])if b['epoch']>a['epoch']]
 span=sum(b['epoch']-a['epoch']for a,b in pairs)
 return sum(fn(a)*(b['epoch']-a['epoch'])for a,b in pairs)/span if span else None
for stage in ['A-S8','B-S16']:
 folder=out/stage
 if not(folder/'conditions.jsonl').exists():continue
 for original in read_jsonl(folder/'conditions.jsonl'):
  r=dict(original);name=r['run'];d=folder/name
  tasks=read_jsonl(d/'tasks.jsonl');req=read_jsonl(d/'requests.jsonl');res=read_jsonl(folder/(name+'-resources.jsonl'));mem=read_jsonl(d/'memory.jsonl');workers=read_jsonl(folder/(name+'-workers.jsonl'))
  r['mean_busy_slots']=mean_interval(res,lambda a:sum(bool(s.get('is_processing'))for s in a.get('slots',[])))
  r['mean_gateway_active']=mean_interval(workers,lambda a:(a.get('gateway')or{}).get('active',0))
  r['mean_gateway_waiting']=mean_interval(workers,lambda a:(a.get('gateway')or{}).get('waiting',0))
  r['mean_backend_deferred']=mean_interval(mem,lambda a:a.get('llamacpp_requests_deferred')or 0)
  r['request_queue_ms_total']=sum(a.get('queue_ms')or 0 for a in req)
  r['request_backend_ms_total']=sum(a.get('backend_ms')or 0 for a in req)
  r['prefill_reported_s_total']=sum(a.get('prompt_ms')or 0 for a in req)/1000
  r['decode_reported_s_total']=sum(a.get('predicted_ms')or 0 for a in req)/1000
  r['domain_results']={domain:{'submitted':sum(e['domain']==domain for e in tasks),'scored':sum(e['domain']==domain and e.get('scored',False)for e in tasks),'success':sum(e['domain']==domain and e.get('success')is True for e in tasks)}for domain in ['airline','retail','telecom']}
  event_path=folder/(name+'-resource-events.json')
  r['resource_events']=json.loads(event_path.read_text())if event_path.exists()else None
  calls=read_jsonl(d/'llm_calls.jsonl')
  r['user_call_count']=sum(c.get('caller')=='user'for c in calls)
  r['user_error_count']=sum(c.get('caller')=='user' and c.get('status') != 'ok'for c in calls)
  r['user_call_total_s']=sum(c.get('wall_s')or 0 for c in calls if c.get('caller')=='user')
  for t in tasks:
   treq=[a for a in req if a.get('task_instance_id')==t['task_instance_id']]
   task_rows.append(dict(condition=name,instance_id=t['task_instance_id'],domain=t['domain'],task_id=t['task_id'],status=t['status'],scored=t.get('scored'),success=t.get('success'),termination_reason=t.get('termination_reason'),task_wall_s=t['task_wall_s'],request_count=len(treq),prompt_tokens=sum(a.get('prompt_tokens')or 0 for a in treq),output_tokens=sum(a.get('completion_tokens')or 0 for a in treq)))
  rows.append(r)
rows.sort(key=lambda r:(r['S'],r['K']))
(out/'extended-summary.json').write_text(json.dumps(rows,indent=2))
for filename,records in [('extended-summary.csv',rows),('per-task.csv',task_rows)]:
 if records:
  with(out/filename).open('w',newline='')as f:
   writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
lines=['# K>8 高并发开发校准','', '**硬件变更：本轮为 RTX PRO 6000 Blackwell 的 MIG 1g.24gb 实例（24192 MiB），不是上一轮 A30。不得把两轮墙钟耗时直接计算提速比。**','', '本轮为单 seed、24 任务、突发到达的诊断；不代表稳定到达率容量或统计显著性。','', '## 固定协议','', '- Qwen3-8B Q4_K_M 固定 revision/SHA，thinking on；llama.cpp 同一 commit，因旧 native 构建在新 CPU 上 SIGILL，仅重建 CPU 后端为 AVX2 兼容版本，复用同 commit 的原始服务器与 CUDA 库。CUDA 12.0、sm80 PTX 前向兼容构建；命令、CMakeCache 和原失败日志均保留。','- KV f16 unified，总池131072、单请求 cap32768；S=8/16，K=8/12/16，N=24。每个阶段内 seed300 随机化 K 顺序，每组冷启动后端，组内正常 prefix reuse。','- 三领域各8个唯一 train 任务，保留原18画像任务并分层补6个；全部arrival_s=0，max_steps120，子进程保护超时3600秒，无额外工具延迟；真实任务不设置 smoke 输出上限。','- 首轮六条件144次执行；具体完成数和错误见下表。未自动加入K24、额外seed或持续到达率矩阵。','', '## 运行器预检','']
for n in [16,24]:
 f=out/f'runner-warmup-N{n}'/'status.json'
 if f.exists():
  r=json.loads(f.read_text());lines.append(f"- N={n}: 初始化通过={r['passed']}，worker USS峰值{r['peak_uss_gib']:.2f} GiB，cgroup峰值{r['peak_cgroup_gib']:.2f} GiB，memory.events增量={r['memory_events_delta']}。此预检仅导入CLI和真实领域DB/tasks，无模型/API调用，不代表完整仿真峰值。")
lines+=['','## 真实任务结果','','| S/K | 已记录/计划 | 已评分 | 成功 | 批次秒 | E2E P50/P95秒 | 输出tokens | 输出tokens/s | cached prompt | GW/busy峰值 | deferred峰值 | GPU GiB |','|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|']
for r in rows:
 def f(key,default=0):return r.get(key)or default
 lines.append(f"| {r['S']}/{r['K']} | {f('num_tasks')}/24 | {f('scored_tasks')} | {f('successful_tasks')} | {f('observed_span_s'):.1f} | {f('task_e2e_p50_s'):.1f}/{f('task_e2e_p95_s'):.1f} | {f('output_tokens_total')} | {f('output_tokens_per_observed_s'):.1f} | {100*f('cached_prompt_fraction'):.1f}% | {f('observed_peak_gateway_active')}/{f('sampled_peak_busy_slots')} | {f('sampled_peak_backend_deferred')} | {f('peak_gpu_gib'):.2f} |")
lines+=['','任务成功是tau2 reward>=1；正常进程退出不等于业务成功。P95每组只有24样本，应查看逐任务和重复间变化。平均busy/deferred等为采样近似，backend_ms包括后端排队和执行，不能据此分解精确后端等待。','', '## 错误、资源与质量','']
for r in rows:
 delta=(r.get('resource_events')or{}).get('delta',{}).get('memory.events',{})
 lines.append(f"- {r['run']}: 请求错误={r.get('request_errors')}，输出length={r.get('truncated_requests')}，step-limit={r.get('step_limit_tasks')}；worker USS峰值={r.get('peak_worker_uss_sum_gib',0):.2f} GiB；cgroup events增量={delta}；领域评分={r['domain_results']}。")
lines+=['','## 图表','','![六条件概览](overview.png)','','![并发时间线](concurrency.png)','','## 可追溯文件','','- manifest.json / selection.json / protocol.json / environment.json / model.json：冻结输入及硬件/协议。','- preflight-S8、preflight-S16：容量预检及原始响应。预检输出cap只验证功能，不是完整Agent任务。','- A-S8、B-S16：逐组任务、请求、工具、LLM调用、runtime、memory、GPU/cgroup/slot/worker时间线、完整评分副本。','- *-resource-events.json：每组memory.events及CPU计数器增量；显存使用来自MIG NVML，设备利用率计数器未暴露，不能报告GPU utilization曲线。','- extended-summary.json/csv、per-task.csv：派生结果；build_report.py及source/、CMakeCache.txt：报告与执行源码。','- 原兼容性失败日志保留。六条件均已结束；completed.json仅表示执行矩阵结束，不表示144次任务全部成功或有效评分。']
lines += ['', '## 配对描述（单次观测）', '']
by_name = {r['run']:r for r in rows}
for first, second in [('S8K8','S8K12'),('S8K8','S8K16'),('S8K8','S16K8'),('S16K8','S16K12'),('S16K8','S16K16')]:
 if first in by_name and second in by_name:
  a,b=by_name[first],by_name[second]
  wall=100*(b['observed_span_s']/a['observed_span_s']-1)
  tokens=100*(b['output_tokens_total']/a['output_tokens_total']-1) if a['output_tokens_total'] else float('nan')
  lines.append(f"- {first} → {second}: 批次耗时变化 {wall:+.1f}%，输出tokens变化 {tokens:+.1f}%；成功 {a['successful_tasks']}/24 → {b['successful_tasks']}/24；busy峰值 {a['sampled_peak_busy_slots']} → {b['sampled_peak_busy_slots']}，deferred峰值 {a['sampled_peak_backend_deferred']} → {b['sampled_peak_backend_deferred']}。")
lines += ['', '这些差异不能消除生成路径和外部API波动的影响；增大K的结论需要结合成功goodput、工作量与实际busy/deferred，必要时重复。', '', '实时执行状态见 [STATUS.md](STATUS.md) 与 status.json。']
interpret=out/'interpretation.md'
if interpret.exists():lines+=['',interpret.read_text()]
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
if rows:
 labels=[r['run']for r in rows];fig,axes=plt.subplots(2,2,figsize=(12,8))
 for ax,key,title in [(axes[0,0],'observed_span_s','Batch wall time (s)'),(axes[0,1],'successful_goodput_per_min','Successful tasks / min'),(axes[1,0],'output_tokens_per_observed_s','Output tokens / batch second'),(axes[1,1],'mean_busy_slots','Mean busy slots (sampled)')]:
  values=[r.get(key)or 0 for r in rows]
  ax.bar(labels,values,color=['#4c78a8'if r['S']==8 else '#f58518'for r in rows]);ax.set_title(title);ax.tick_params(axis='x',rotation=25)
 fig.suptitle('Qwen3-8B thinking; Blackwell MIG 24GB; N=24; shared KV 128k; seed 300')
 fig.tight_layout();fig.savefig(out/'overview.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(len(rows),1,figsize=(12,max(3,2.5*len(rows))),squeeze=False)
 for ax,r in zip(axes[:,0],rows):
  stage='A-S8'if r['S']==8 else'B-S16';p=out/stage;name=r['run'];res=read_jsonl(p/(name+'-resources.jsonl'));workers=read_jsonl(p/(name+'-workers.jsonl'));mem=read_jsonl(p/name/'memory.jsonl');start=min(a['epoch']for a in res)
  ax.plot([a['epoch']-start for a in res],[sum(bool(s.get('is_processing'))for s in a.get('slots',[]))for a in res],label='busy slots')
  ax.plot([a['epoch']-start for a in workers],[(a.get('gateway')or{}).get('active',0)for a in workers],label='Gateway active',alpha=.7)
  ax.plot([a['epoch']-start for a in mem],[a.get('llamacpp_requests_deferred')or 0 for a in mem],label='backend deferred',alpha=.7)
  ax.set_title(name);ax.set_ylabel('requests');ax.legend(loc='upper right',ncol=3)
 axes[-1,0].set_xlabel('Seconds since resource sampler start');fig.tight_layout();fig.savefig(out/'concurrency.png',dpi=150);plt.close(fig)
print('Report updated:',out/'REPORT.md')
