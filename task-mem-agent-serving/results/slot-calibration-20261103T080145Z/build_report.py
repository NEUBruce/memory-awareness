import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agentserve.common import read_jsonl
from agentserve.analyze import percentile

out=Path(sys.argv[1]).resolve()
rows=read_jsonl(out/'conditions.jsonl')
preflight=json.loads((out/'preflight-status.json').read_text())
for row in rows:
    tasks=read_jsonl(out/row['run']/'tasks.jsonl')
    req=read_jsonl(out/row['run']/'requests.jsonl')
    busy_phase=[r for r in req if r.get('admitted_epoch') is not None and sum(t['dispatch_epoch']<=r['admitted_epoch']<t['finished_epoch'] for t in tasks)>4]
    total=sum(r.get('prompt_tokens') or 0 for r in busy_phase)
    known=all(isinstance(r.get('cached_tokens_reported'),(int,float)) for r in busy_phase)
    row['requests_while_more_than_4_live_tasks']=len(busy_phase)
    row['cached_fraction_while_more_than_4_live_tasks']=sum(r['cached_tokens_reported'] for r in busy_phase)/total if total and known else None
    row['reported_prefill_seconds_sum']=sum(r.get('prompt_ms') or 0 for r in req)/1000
    final_metrics=json.loads((out/(row['run']+'-final-metrics.json')).read_text())
    row['runtime_mean_busy_slots_per_decode']=final_metrics.get('llamacpp:n_busy_slots_per_decode')
(out/'extended-summary.json').write_text(json.dumps(rows,indent=2))
import csv
if rows:
    with (out/'extended-summary.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
fmt=lambda x,n=2:'—' if x is None else f'{x:.{n}f}'
labels=[r['run'] for r in rows]
fig,axes=plt.subplots(1,3,figsize=(12,3.8))
for ax,key,title in zip(axes,['observed_span_s','output_tokens_per_observed_s','peak_gpu_gib'],['Burst makespan (seconds)','Output tokens / batch wall second','Sampled device GPU peak (GiB)']):
 vals=[r.get(key) for r in rows]
 ax.bar(labels,[v if v is not None else 0 for v in vals],color=['#4c78a8','#f58518','#54a24b'][:len(rows)])
 ax.set_title(title,fontsize=10)
 for i,v in enumerate(vals):
  if v is not None:ax.annotate(f'{v:.1f}',(i,v),ha='center',va='bottom',fontsize=8)
 ax.set_ylim(top=max([v or 0 for v in vals],default=1)*1.2)
fig.suptitle('Same 8 development tasks; one repetition; generated work can differ',fontsize=10)
fig.tight_layout();fig.savefig(out/'calibration-overview.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(len(rows),1,figsize=(10,2.5*len(rows)),squeeze=False)
for ax,r in zip(axes[:,0],rows):
 resources=read_jsonl(out/(r['run']+'-resources.jsonl'))
 workers=read_jsonl(out/(r['run']+'-workers.jsonl'))
 tasks=read_jsonl(out/r['run']/'tasks.jsonl')
 start=min(t['arrival_epoch'] for t in tasks)
 ax.plot([s['epoch']-start for s in resources],[sum(bool(z.get('is_processing')) for z in s.get('slots',[])) for s in resources],label='Backend busy slots')
 gw=[s for s in workers if s.get('gateway')]
 ax.plot([s['epoch']-start for s in gw],[s['gateway']['active'] for s in gw],alpha=.7,label='Gateway active')
 ax.plot([s['epoch']-start for s in gw],[s['gateway']['waiting'] for s in gw],alpha=.7,label='Gateway waiting')
 ax.set_title(r['run']);ax.set_ylabel('Requests');ax.set_ylim(bottom=0);ax.legend(fontsize=8)
axes[-1,0].set_xlabel('Seconds since task arrival')
fig.tight_layout();fig.savefig(out/'concurrency-timeline.png',dpi=160);plt.close(fig)

lines=['# 共享 KV 的 4/8-slot 校准','',
'本实验验证 8-slot 可行性及扩展并发范围。使用同一批真实 Agent 开发任务进行突发校准，**不是稳定到达率容量估计或正式统计基线**。','',
'## 固定条件','',
'- Qwen3-8B Q4_K_M、thinking on、f16 KV；总 context=131072，单 slot 上限=32768；共享 KV、RAM prompt cache=0、fit/context shift off；模型与采样沿用已验证配置。',
'- 8 个真实开发任务，3 airline / 3 retail / 2 telecom，全部在 t=0 计划到达，完整任务上限 N=8，max_steps=120，子进程 timeout=1800 秒，额外工具延迟=0。',
'- 任务按低负载画像中的耗时排序选取短、中、长样本，不按成功率挑选；manifest 在运行前冻结。',
'- 各组重启后端，组内保留正常 prefix reuse；seed=300，仅一次重复。运行器 BLAS/OpenMP 线程统一限制为 1，模型服务端线程参数保持原值。',
'- S4/K4 与 S8/K4 对比 slot/retention 容量；S8/K4 与 S8/K8 对比 Gateway 并发上限。历史非共享 KV 数据不纳入此表。','',
'## 本地功能预检','',
f'- 启动 8 slots，接口报告每 slot 上限 32768；采样观察到 {preflight["observed_peak_busy_slots"]} 个 slot 同时处理。8 个并发 function-calling 请求均返回可解析工具调用。',
f'- 单请求输入 {preflight["long_prompt_tokens"]} tokens，超过 16k，HTTP 200；此容量 smoke 生成 {preflight["long_completion_tokens"]} tokens 后触及人为设置的 512-token 输出上限。它不证明自然回答完成，也不是 context 耗尽。最初过严的自然结束断言失败日志保留于 preflight-console.log。',
'- smoke 不作为宏基准性能结果，真实任务没有使用该输出上限。','',
'## 真实任务校准','',
'| 条件 | 有效评分 | 成功 | 批次耗时(s) | Task P50(s) | 正常退出任务/min | 成功任务/min | 输出tokens/s | GPU峰值(GiB) | 实际GW峰值 | busy slot峰值 |',
'|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
 lines.append(f'| {r["run"]} | {r["scored_tasks"]}/{r["num_tasks"]} | {r["successful_tasks"]}/{r["num_tasks"]} | {fmt(r["observed_span_s"])} | {fmt(r["task_e2e_p50_s"])} | {fmt(r["throughput_tasks_per_min"])} | {fmt(r["successful_goodput_per_min"])} | {fmt(r["output_tokens_per_observed_s"])} | {fmt(r["peak_gpu_gib"])} | {r["observed_peak_gateway_active"]} | {r["sampled_peak_busy_slots"]} |')
lines+=['','“正常退出”包含 reward=0 和步骤上限，不能当作成功业务完成。批次速度含子进程启动、User Simulator 与最后长任务的 drain；P95 只有 8 个样本，不作稳定尾延迟结论。','',
'![校准概览](calibration-overview.png)','',
'![并发时间线](concurrency-timeline.png)','',
'## 工作量、质量与资源核对','',
'| 条件 | LLM请求 | Prompt tokens | Output tokens | 缓存prompt占比 | HTTP错误 | 输出截断 | 步数触限任务 | peak workers | workers USS峰值(GiB) | cgroup峰值(GiB) |',
'|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
 lines.append(f'| {r["run"]} | {r["request_count"]} | {r["input_tokens_total"]} | {r["output_tokens_total"]} | {fmt(100*r["cached_prompt_fraction"] if r.get("cached_prompt_fraction") is not None else None)}% | {r["request_errors"]} | {r["truncated_requests"]} | {r["step_limit_tasks"]} | {r["peak_worker_count"]} | {fmt(r["peak_worker_uss_sum_gib"])} | {fmt(r["peak_cgroup_gib"])} |')
lines+=['','并发竞争阶段的缓存观测（按请求准入时仍在运行的任务数 >4 筛选；是逻辑 prompt 比例，不是物理 KV 占用）：','',
'| 条件 | 竞争阶段请求数 | 缓存prompt比例 | 全组报告prefill秒之和 | runtime每次decode平均busy slots |',
'|---|---|---|---|---|']
for r in rows:
 lines.append(f'| {r["run"]} | {r["requests_while_more_than_4_live_tasks"]} | {fmt(100*r["cached_fraction_while_more_than_4_live_tasks"] if r["cached_fraction_while_more_than_4_live_tasks"] is not None else None)}% | {fmt(r["reported_prefill_seconds_sum"])} | {fmt(r["runtime_mean_busy_slots_per_decode"])} |')
lines+=['','prefill 秒之和是请求级计时汇总，可能与其他请求的计算重叠，不能当作纯设备墙钟时间。竞争阶段和整组工作量均随生成轨迹变化。','', '各组逐任务结果：','',

'| 条件 | Instance | Domain | 评分 | 终止 | LLM请求 | 输出tokens | E2E(s) |',
'|---|---|---|---|---|---|---|---|']
for r in rows:
 req=read_jsonl(out/r['run']/'requests.jsonl')
 for t in read_jsonl(out/r['run']/'tasks.jsonl'):
  own=[q for q in req if q.get('task_instance_id')==t['task_instance_id']]
  lines.append(f'| {r["run"]} | {t["task_instance_id"]} | {t["domain"]} | {t.get("reward") if t.get("scored") else "未评分"} | {t.get("termination_reason",t["status"])} | {len(own)} | {sum(q.get("completion_tokens") or 0 for q in own)} | {fmt(t["task_wall_s"])} |')
lines+=['','## 解释范围','',
'- 共享池约 128k，单请求上限 32k，不保证同时容纳 8×32k。逻辑 token 数和物理显存占用不是同一个指标。',
'- GPU 是整张设备的采样值；workers USS 为采样的独立任务进程 USS 之和，cgroup 包含文件缓存。完整 CPU/内存事件保留在资源文件中。',
'- 各组可能产生不同对话、工具路径、输出量和质量。固定 seed 不能消除外部 API 或计算数值导致的轨迹波动；不把单次 successful goodput 差异全部归因于 slot 数。',
'- 此批只有 8 个任务、单次重复和突发到达；能证明实际并发与配置可行性，但不足以选定正式最优 K 或证明稳定到达率容量。',
'- 不把测试中出现的 context/KV 容量错误一律称为物理 OOM；服务错误、输出截断、步骤边界与质量分别保留。','',
'## 复现与数据','',
'- workload.yaml、manifest.json、protocol.json、model.json：冻结输入、参数与条件顺序。',
'- 每组目录中保存任务、请求、工具、LLM客户端、runtime、memory 日志及 tau2-results/ 评分副本。',
'- *-resources.jsonl：GPU/cgroup/脱敏 slot 采样；*-workers.jsonl：Gateway 队列、任务进程数量/USS/CPU；*-final-metrics.*：后端最终计数器。',
'- *-backend-command.json 与 *-llama.log：实际命令和后端日志；source/ 为执行时源码。',
'- 在新结果目录准备同一 manifest 与预检记录后，从项目根目录运行 python -m agentserve.slot_calibrate --out <新目录>；脚本拒绝覆盖已有 conditions.jsonl。预检过程见原始 preflight.py、修正版 preflight_revised.py 和保留的原始记录。','']
(out/'REPORT.md').write_text('\n'.join(lines))
print(out/'REPORT.md')

if (out/"interpretation.md").exists():
    with (out/"REPORT.md").open("a") as stream:stream.write((out/"interpretation.md").read_text())
