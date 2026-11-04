import json,shlex
from pathlib import Path
out=Path(__file__).resolve().parent
rows=json.loads((out/'extended-summary.json').read_text())
details=json.loads((out/'task-details.json').read_text())
protocol=json.loads((out/'protocol.json').read_text())
model=json.loads((out/'model.json').read_text())
condition=[r for r in rows if r['run'] in ['K1','K2','K4']]
complete=len(condition)==3 and all(r['num_tasks']==4 for r in condition)
fmt=lambda x,n=2:'—' if x is None else f'{x:.{n}f}'
lines=['# Qwen3-8B Phase 1 baseline','', '状态：'+('K=1/2/4 小规模 baseline 已完成。' if complete else '实验尚未完整完成；以下仅为已记录数据。'),'',
'## 固定实验条件','',
'- 模型：Qwen3-8B，官方 Q4_K_M GGUF；thinking 开启。',
f'- Model revision：`{model["revision"]}`；SHA256：`{model["sha256"]}`。',
'- 模型暂存 `/tmp/agentserve-models/`，因为 home 个人配额不足；临时磁盘清理后需要重新下载。',
f'- llama.cpp commit：`{protocol["llama_commit"]}`；NVIDIA A30 24 GB。容器实际配额为 8 核 CPU / 16 GiB RAM。',
'- 后端固定 S=4，总 context=131072，每 slot=32768；全部层 GPU offload，f16 KV，FlashAttention on，fit off，context shift off。',
'- RAM slot cache=0；每组重启后端，以冷进程开始；组内运行时仍可复用 slot prefix。',
'- Agent 采样固定 temperature=0.6、top_p=0.95、top_k=20、min_p=0、seed=300；沿用原任务内容，未设置更短的输出上限。',
'- User Simulator：`openai/api-glm-5.3-flash`，配置中的 TritonAI API，temperature=0。',
'- 相同 4 个任务实例：ID 1/2/3/1，到达时间 0/2/4/6 秒；额外 tool delay=0，task timeout=900 秒，max steps=60。',
'- 执行顺序 K=1、2、4，每个条件 1 次。当前 N=4、S=4，未跑 K=8。',
'- Qwen thinking 与采样设置参考 [官方模型说明](https://huggingface.co/Qwen/Qwen3-8B)。','',
'## 实测结果','',
'| K | 有评分/提交 | 成功 | Task E2E P50 (s) | Task E2E P95 (s) | 成功任务/min | Queue P95 (ms) | GPU peak (GiB) | 实际峰值并发 |',
'|---|---|---|---|---|---|---|---|---|']
for r in condition:
 lines.append(f'| {r["K"]} | {r["scored_tasks"]}/{r["num_tasks"]} | {r["successful_tasks"]}/{r["num_tasks"]} | {fmt(r["task_e2e_p50_s"])} | {fmt(r["task_e2e_p95_s"])} | {fmt(r["successful_goodput_per_min"])} | {fmt(r["request_queue_p95_ms"])} | {fmt(r["peak_device_gpu_gib"])} | {r["observed_peak_active"]} |')
lines+=['','P95 仅描述这 4 个样本，不能作为稳定的尾延迟估计。GPU 为整张设备的 nvidia-smi 采样值；RSS/USS 与完整字段见 `extended-summary.csv`。','',
'## 数据有效性','']
for r in condition:
 lines.append(f'- K={r["K"]}：{r["request_count"]} 次 LLM 请求，{r["tool_call_count"]} 次工具记录；服务请求错误 {r["request_errors"]}，task infra/timeout {r["infra_errors_or_timeouts"]}，输出截断 {r["truncated_requests"]}，usage 缺失 {r["usage_missing_requests"]}；RSS 峰值 {fmt(r["peak_process_rss_gib"])} GiB，后端报告缓存 prompt 占比 {fmt(100*r["cached_prompt_fraction_reported"] if r["cached_prompt_fraction_reported"] is not None else None)}%。')
lines+=['','`success=false` 表示有效评分失败；未获评分的任务保持 `success=null`。实际并发按请求 admitted/finished 时间重建。','',
'## 初始容量失败记录','',
f'此前 S=8、每 slot=16384 的探测在 `{protocol["previous_capacity_probe"]}` 单独保留。一次请求 prompt=7463，completion=8921，耗尽 slot context，HTTP 200 但 finish_reason=length；thinking 没有最终 content/tool call，τ² 因空 AssistantMessage 报错。该失败不是已证实的 OOM。该组未继续 K 扫描，也未纳入本表。重新选择 S=4 后，全部正式条件采用相同后端配置。','',
'## 解释范围','',
'- 本轮可验证真实 Agent/工具/评测链路和固定 K 控制。只有 3 个唯一 task ID、4 个实例和单次重复，不能据此选定正式实验的最佳 K。',
'- 不同条件的模型输出、工具路径、成功率和输出 token 数可能不同。耗时差异包含工作量与质量变化，不能全部归因于调度。详见 `task-details.csv` 与 token 总量。',
'- Task wall time 包含子进程启动和外部 User Simulator 时间；外部 API 延迟尚未独立采集。Gateway queue 已包含在 Task E2E 中，不能再次相加。',
'- 内存包含预分配 KV；不能用整机/进程内存直接代表每 Agent KV 占用。Monitor 的 system_available_bytes 来自宿主机，不能当作容器剩余内存。结束时 cgroup memory.events 的 oom/oom_kill 均为 0；该计数为容器累计值，详见 cgroup-final.json。',
'- 正式比较需要扩充任务和到达负载，多次重复，随机化 K 顺序，并对照质量和自然输出长度。','',
'## 图表','', '![Successful goodput](successful_goodput_per_min.png)','', '![Gateway request queue](request_queue_p95_ms.png)','', '## 原始数据与复现','',
'- `workload.yaml`、`backend-command.json`、`model.json`、`protocol.json`、`python-packages.json` 固定本轮输入与环境。',
'- `K1/`、`K2/`、`K4/` 下包含 task/request/tool/memory JSONL、stdout/stderr、metadata 和 `tau2-results/` 评分副本。',
'- `K*-llama.log` 为后端日志，`K*-gpu.jsonl` 为 GPU 采样；`pilot/` 和 `smoke-*.json` 为前置验证。',
'- `source/` 保存本轮框架源码；`run_baseline.py` 为执行脚本，`summarize_baseline.py` 为扩展汇总脚本。',
'- 重跑时必须新建结果目录，将 `workload.yaml`、`pilot.yaml`、`run_baseline.py` 复制到新目录，再从项目根目录用 `.venv/bin/python <新目录>/run_baseline.py` 执行。先确认模型路径仍存在，User Simulator 密钥只通过环境变量提供。','',
'后端启动命令：','', '```bash',shlex.join(json.loads((out/'backend-command.json').read_text())),'```','',
'## 为实验修复的框架问题','',
'- `driver.py`：修正结果 Path 被错误解包；用输出目录路径的哈希区分同名 K/pilot 目录，防止复用历史 τ² 结果。',
'- `run_k.sh`：实验前验证模型后端 ready，并拒绝覆盖已有 run/helper 日志。',
'- `gateway.py`：记录 finish_reason、tool_call_count、reasoning_tokens，识别长输出截断。',
'- `analyze.py`：修正分位数在单样本和最大端点的插值；`test_analyze.py` 覆盖这些边界。',
'- `test_driver.py`：加入子进程退出后写入有效评分记录的回归测试；离线测试 12 passed；修正了单样本/100th percentile 被算为 0 的统计边界错误，并重新生成分析结果。','']
(out/'REPORT.md').write_text('\n'.join(lines))
print(out/'REPORT.md')
