from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agentserve.common import read_jsonl
from agentserve.analyze import percentile

out=Path(sys.argv[1]).resolve()
rows=read_jsonl(out/'profiles.jsonl')
manifest=json.loads((out/'manifest.json').read_text())
protocol=json.loads((out/'protocol.json').read_text())
max_steps=protocol['max_steps']
is_followup=protocol['selection'].startswith('Reused frozen manifest:')
domains=['airline','retail','telecom']
fmt=lambda x,n=1:'—' if x is None else f'{x:.{n}f}'

# Timings describe sequential client calls, not isolated device execution.
fig,ax=plt.subplots(figsize=(11,5))
for i,r in enumerate(rows):
    bottom=0
    for key,color,label in [('agent_client_s','#4c78a8','Agent client'),('user_client_s','#f58518','User simulator client'),('agent_tool_s','#54a24b','Agent tools'),('user_tool_s','#b279a2','User tools')]:
        value=r.get(key) or 0
        ax.bar(i,value,bottom=bottom,color=color,label=label if i==0 else None)
        bottom+=value
    if r.get('task_wall_s') is not None:
        ax.plot(i,r['task_wall_s'],'k_',markersize=10)
ax.set_xticks(range(len(rows)),[r['instance_id'] for r in rows],rotation=65,ha='right',fontsize=8)
ax.set_ylabel('Seconds');ax.set_title('Low-load task timing; black marker = task wall time')
ax.legend(loc='upper left');fig.tight_layout();fig.savefig(out/'timing-breakdown.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,domain in zip(axes,domains):
    for r in rows:
        if r['domain']!=domain:continue
        req=read_jsonl(out/r['instance_id']/'requests.jsonl')
        req.sort(key=lambda x:x.get('step_index') or 0)
        y=[v.get('prompt_tokens') for v in req]
        ax.plot(range(1,len(y)+1),y,marker='.',label=r['instance_id'].split('-')[1])
    ax.set_title(domain);ax.set_xlabel('LLM request index');ax.legend(title='Instance',fontsize=7)
axes[0].set_ylabel('API prompt tokens');fig.tight_layout();fig.savefig(out/'prompt-growth.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10,4))
for i,domain in enumerate(domains):
    group=[r for r in rows if r['domain']==domain]
    for j,r in enumerate(group):
        marker='s' if r.get('step_limit_reached') else 'o' if r['success'] is True else 'x' if r['scored'] else '^'
        x=i+(j-(len(group)-1)/2)*0.06
        if r.get('max_prompt_tokens') is not None:axes[0].scatter(x,r['max_prompt_tokens'],marker=marker,color=f'C{i}')
        if r.get('max_completion_tokens') is not None:axes[1].scatter(x,r['max_completion_tokens'],marker=marker,color=f'C{i}')
for ax,title in zip(axes,['Maximum prompt per task','Maximum output per request (includes thinking)']):
    ax.set_xticks(range(3),domains);ax.set_ylabel('Tokens');ax.set_title(title)
fig.suptitle('o = success, x = scored failure, square = step limit, triangle = unscored',fontsize=10)
fig.tight_layout();fig.savefig(out/'length-distributions.png',dpi=160);plt.close(fig)

lines=['# 三领域低负载画像','',
f'已记录 {len(rows)}/{len(manifest)} 个任务。此批用于开发集工作负载画像，不是并发吞吐对比，也不是整个领域的能力评测。','',
'## 配置与采样','',
'- Qwen3-8B Q4_K_M，thinking 开启；采样沿用已验证 Pilot（temperature=0.6、top_p=0.95、top_k=20、min_p=0、seed=300）。',
'- Gateway K=1、完整任务 N=1；后端 S=4，总 context=131072，每 slot=32768，f16 KV、全 GPU offload、FlashAttention on；未缩短输出。',
'- 每任务重启后端；无跨任务 prefix 复用，任务内部允许正常 prefix 复用。开启 slots/perf 观测。模型加载在任务提交前完成。',
('- 补跑重用主批次触及步骤上限的任务清单，不重新抽样；结果单独保留，不替换主批次评分。' if is_followup else '- 每领域从 train 集按预期动作数排名分三档，各固定随机抽 2 个任务；随后随机化 18 个任务的执行顺序。完整清单与 strata 见 manifest.json。'),
f'- 预期动作数不是实际步骤数或上下文长度；不根据成功率筛选任务。额外工具延迟为 0，max_steps={max_steps}，timeout=900 秒。',
'- Agent 与 User Simulator 的客户端调用分别计时，包含客户端处理和内部重试，不是纯设备执行或纯网络时间。工具记录按 simulation 时间窗过滤评测阶段重放。','',
'## 分领域汇总','',
'以下中位数来自各领域已记录任务；小样本单次结果不代表总体分布，失败与截断不会被丢弃。','',
'| Domain | 有效评分/执行 | 成功 | E2E 中位数(s) | 步数中位数 | 最大prompt中位数 | 最长单次输出中位数 | Agent调用中位数(s) | User调用中位数(s) |',
'|---|---|---|---|---|---|---|---|---|']
for d in domains:
    g=[r for r in rows if r['domain']==d]
    med=lambda k:percentile([r.get(k) for r in g],50)
    lines.append(f'| {d} | {sum(r["scored"] for r in g)}/{len(g)} | {sum(r["success"] is True for r in g)} | {fmt(med("task_wall_s"))} | {fmt(med("llm_steps"))} | {fmt(med("max_prompt_tokens"),0)} | {fmt(med("max_completion_tokens"),0)} | {fmt(med("agent_client_s"))} | {fmt(med("user_client_s"))} |')
lines+=['','## 逐任务结果','',
'| Instance | 预期动作数 | 评分 | E2E(s) | LLM步数 | Agent/User工具数 | 初始→最大prompt | 最长输出 | 截断数 |',
'|---|---|---|---|---|---|---|---|---|']
for r in rows:
    score='成功' if r['success'] is True else '评分失败（步骤上限）' if r.get('step_limit_reached') else '评分失败' if r['scored'] else r['status']+'（未评分）'
    lines.append(f'| {r["instance_id"]} | {r["expected_action_count"]} | {score} | {fmt(r.get("task_wall_s"))} | {r["llm_steps"]} | {r["agent_tool_calls"]}/{r["user_tool_calls"]} | {r.get("initial_prompt_tokens")}→{r.get("max_prompt_tokens")} | {r.get("max_completion_tokens")} | {r["truncated_requests"]} |')
lines+=['','## 时间与上下文图','',
'![任务时间分解](timing-breakdown.png)','',
'黑色标记为 Task wall time。堆叠为客户端调用和工具耗时；进程启动、初始化、评测及未分解工作不强行归入某类。未评分任务的部分执行也保留。','',
'![上下文增长](prompt-growth.png)','',
'![长度分布](length-distributions.png)','',
'## 有效性与解释边界','']
for d in domains:
    g=[r for r in rows if r['domain']==d]
    lines.append(f'- {d}：请求错误 {sum(r["request_errors"] for r in g)}，客户端调用错误 {sum(r["llm_client_errors"] for r in g)}，步骤上限 {sum(bool(r.get("step_limit_reached")) for r in g)}，截断请求 {sum(r["truncated_requests"] for r in g)}；实际 Agent 工具 {sum(r["agent_tool_calls"] for r in g)}，User 工具 {sum(r["user_tool_calls"] for r in g)}；排除非 simulation 工具记录 {sum(r.get("excluded_tool_records",0) for r in g)}。')
lines+=['',
'- reward=0 是有效任务失败；进程错误、超时和缺少有效评分保持 success=null。工具返回 error 与进程/HTTP 错误分别统计。',
'- API prompt/completion tokens 用于描述逻辑上下文与工作量，不是精确物理 KV 占用。thinking token 数仅在 API 暴露时可直接测量；reasoning_chars 是文本长度，不能替代 token 数。',
'- GPU 为整张设备采样。cgroup 内存包含文件缓存；宿主机可用内存不能作为容器剩余内存。',
'- 触及 max_steps 的轨迹是受限观测，其步骤数和长度不能解释为自然完成所需工作量；complete_uncensored_trace 字段标明可用于完整轨迹分析的样本。不能把所有这类失败直接归结为模型能力。',
'- 单次、每领域六个样本不足以稳定估计 P95 或比较领域总体能力。当前 train 任务用于开发画像，后续正式比较另用冻结评估集合。',
'- 时间窗过滤依赖同一机器的 τ² start/end 时间戳；原始重放记录保留。无有效 simulation 结果时，工具统计标记为未过滤的部分运行，不用于完整时长归因。',
'- 各领域采样只是动作数排名的粗分层，不保证覆盖最极端任务；不得将动作数直接称为短/长上下文。','',
'## 数据文件','',
'- manifest.json：完整任务 ID、domain、抽样档位、预期动作数和执行顺序。',
'- profiles.jsonl / profiles.csv：逐任务质量、长度、时间分解、工具及资源统计。',
'- domain-summary.json / domain-summary.csv：分领域汇总。',
'- 每个 instance 目录：tasks、requests、tools、llm_calls、runtime、memory JSONL，stdout/stderr，metadata 和 tau2-result.json。',
'- *-llama.log / *-resources.jsonl：后端日志和每秒 GPU、cgroup、脱敏 slots 采样。',
'- protocol.json、backend-command.json、model.json、python-packages.json、source/：冻结条件与采集源码；主目录 analysis-source/ 保存最终分析及重放延迟修复后的代码。','',
'## 重建统计','',
'```bash',f'python -m agentserve.profile --out {out} --summarize-only',f'python {out}/build_report.py {out}','```','']
(out/'REPORT.md').write_text('\n'.join(lines))
print(out/'REPORT.md')

if not is_followup:
    clean=[r for r in rows if r.get('complete_uncensored_trace')]
    simulation=sum(r.get('sim_duration_s') or 0 for r in clean)
    agent=sum(r.get('agent_client_s') or 0 for r in clean)
    user=sum(r.get('user_client_s') or 0 for r in clean)
    tools=sum((r.get('agent_tool_s') or 0)+(r.get('user_tool_s') or 0) for r in clean)
    backend=sum(r.get('backend_http_s') or 0 for r in clean)
    decode=sum(r.get('decode_s_reported') or 0 for r in clean)
    matched=retained=0
    for event in manifest:
        calls=[r for r in read_jsonl(out/event['instance_id']/'llm_calls.jsonl') if r['caller']=='user']
        for sample in read_jsonl(out/(event['instance_id']+'-resources.jsonl')):
            if any(c['started_epoch']<=sample['epoch']<=c['finished_epoch'] for c in calls):
                matched+=1
                retained+=any(not s.get('is_processing') and (s.get('n_prompt_tokens') or 0)>0 for s in sample.get('slots',[]))
    findings=['','## 可用于下一轮配置的发现','',
      f'1. **当前低负载以本地生成耗时为主。** 在 {len(clean)} 条未触及边界的轨迹中，Agent 客户端调用合计占 simulation 时长约 {100*agent/simulation:.1f}%，User Simulator 约 {100*user/simulation:.1f}%；后端报告的 decode 时间占 backend HTTP 时间约 {100*decode/backend:.1f}%。这描述本批低负载，不能直接推断高并发下的瓶颈，也不能区分 GPU 算力与带宽瓶颈。',
      f'2. **自然工具等待太短，不足以覆盖长等待场景。** 上述轨迹实际领域工具合计约 {tools*1000:.0f} 毫秒。后续需要受控延迟敏感性实验；可先试 0/1/5 秒，再看其相对模型服务时间的比例。采集过程中发现并修复了 get_response 包装会延迟状态重放的问题：当前实现为初始化/评测重放标记 phase，不再注入工具延迟。此批用修复前的零延迟采集版本，不受额外等待污染；按 simulation 时间窗剔除重放记录。旧日志没有 phase 时，应使用本画像分析器，而不是将通用分析器的原始工具记录数当作实际调用数。',
      f'3. **空闲计算与逻辑上下文保留可以同时存在。** 外部 User 调用期间共采到 {matched} 个资源样本，其中 {retained} 个观察到闲置 slot 仍报告正的 prompt tokens。这是运行时逻辑状态证据，不是每 Agent 物理 KV 字节数；释放这些状态是否改善吞吐仍需负载实验。',
      '4. **先校准执行边界，再选择任务 mix。** 本批三个 Telecom 任务触及 60 步；max_steps 是 τ² 编排步数，不是 LLM 请求数。120 步补跑单独保留，不用它替换主批次成功率。正常评分失败也可能涉及 Agent/User Simulator 的互动，需检查轨迹，不能直接全归因于本地模型。',
      '5. **按实测特征选长短任务，不按领域或预期动作数猜测。** 例如本批预期动作数为 0 的 retail 样本耗时约 110 秒，而预期动作数为 6 的样本约 76 秒。后续应同时使用初始/最大 prompt、每次输出长度和请求次数分层。',
      '6. **这些数据用于开发画像，不是 Phase 2 机制胜出的证据。** 下一步固定后端参数，增加同时存在的完整任务和持续到达负载，再观察排队、prefix miss/prefill、slot 容量与任务质量；低负载下 prefill 份额较小，不能预设缓存策略会有明显收益。','']
    comparison=out/'step-limit-comparison.json'
    if comparison.exists():
        findings+=['## 步数上限补跑（不替换原评分）','',
          '| Instance | 60步：终止/成功/LLM请求/E2E(s) | 120步：终止/成功/LLM请求/E2E(s) |',
          '|---|---|---|']
        for r in json.loads(comparison.read_text()):
            findings.append(f'| {r["instance_id"]} | {r["original_termination"]}/{r["original_success"]}/{r["original_llm_steps"]}/{r["original_wall_s"]:.1f} | {r["followup_termination"]}/{r["followup_success"]}/{r["followup_llm_steps"]}/{r["followup_wall_s"]:.1f} |')
        findings+=['','提高上限后的运行是独立重执行，不是从第 60 步续跑。即便固定 seed，外部 API 和生成轨迹仍可能变化，因此不能将每项差异全归因于 max_steps。三项补跑详情见 [独立报告](step-limit-120/REPORT.md)。','']
    with (out/'REPORT.md').open('a') as stream:stream.write('\n'.join(findings))
