# 三领域低负载画像

已记录 3/3 个任务。此批用于开发集工作负载画像，不是并发吞吐对比，也不是整个领域的能力评测。

## 配置与采样

- Qwen3-8B Q4_K_M，thinking 开启；采样沿用已验证 Pilot（temperature=0.6、top_p=0.95、top_k=20、min_p=0、seed=300）。
- Gateway K=1、完整任务 N=1；后端 S=4，总 context=131072，每 slot=32768，f16 KV、全 GPU offload、FlashAttention on；未缩短输出。
- 每任务重启后端；无跨任务 prefix 复用，任务内部允许正常 prefix 复用。开启 slots/perf 观测。模型加载在任务提交前完成。
- 补跑重用主批次触及步骤上限的任务清单，不重新抽样；结果单独保留，不替换主批次评分。
- 预期动作数不是实际步骤数或上下文长度；不根据成功率筛选任务。额外工具延迟为 0，max_steps=120，timeout=900 秒。
- Agent 与 User Simulator 的客户端调用分别计时，包含客户端处理和内部重试，不是纯设备执行或纯网络时间。工具记录按 simulation 时间窗过滤评测阶段重放。

## 分领域汇总

以下中位数来自各领域已记录任务；小样本单次结果不代表总体分布，失败与截断不会被丢弃。

| Domain | 有效评分/执行 | 成功 | E2E 中位数(s) | 步数中位数 | 最大prompt中位数 | 最长单次输出中位数 | Agent调用中位数(s) | User调用中位数(s) |
|---|---|---|---|---|---|---|---|---|
| airline | 0/0 | 0 | — | — | — | — | — | — |
| retail | 0/0 | 0 | — | — | — | — | — | — |
| telecom | 3/3 | 1 | 234.8 | 26.0 | 12840 | 1221 | 216.3 | 12.3 |

## 逐任务结果

| Instance | 预期动作数 | 评分 | E2E(s) | LLM步数 | Agent/User工具数 | 初始→最大prompt | 最长输出 | 截断数 |
|---|---|---|---|---|---|---|---|---|
| telecom-06-4740f931 | 8 | 评分失败 | 81.8 | 9 | 6/5 | 7214→8461 | 1054 | 0 |
| telecom-09-e20f2a6e | 4 | 评分失败 | 234.8 | 26 | 14/7 | 7214→12840 | 1221 | 0 |
| telecom-13-bb2cfe7d | 7 | 成功 | 320.6 | 30 | 15/20 | 7214→14549 | 2175 | 0 |

## 时间与上下文图

![任务时间分解](timing-breakdown.png)

黑色标记为 Task wall time。堆叠为客户端调用和工具耗时；进程启动、初始化、评测及未分解工作不强行归入某类。未评分任务的部分执行也保留。

![上下文增长](prompt-growth.png)

![长度分布](length-distributions.png)

## 有效性与解释边界

- airline：请求错误 0，客户端调用错误 0，步骤上限 0，截断请求 0；实际 Agent 工具 0，User 工具 0；排除非 simulation 工具记录 0。
- retail：请求错误 0，客户端调用错误 0，步骤上限 0，截断请求 0；实际 Agent 工具 0，User 工具 0；排除非 simulation 工具记录 0。
- telecom：请求错误 0，客户端调用错误 0，步骤上限 0，截断请求 0；实际 Agent 工具 35，User 工具 32；排除非 simulation 工具记录 67。

- reward=0 是有效任务失败；进程错误、超时和缺少有效评分保持 success=null。工具返回 error 与进程/HTTP 错误分别统计。
- API prompt/completion tokens 用于描述逻辑上下文与工作量，不是精确物理 KV 占用。thinking token 数仅在 API 暴露时可直接测量；reasoning_chars 是文本长度，不能替代 token 数。
- GPU 为整张设备采样。cgroup 内存包含文件缓存；宿主机可用内存不能作为容器剩余内存。
- 触及 max_steps 的轨迹是受限观测，其步骤数和长度不能解释为自然完成所需工作量；complete_uncensored_trace 字段标明可用于完整轨迹分析的样本。不能把所有这类失败直接归结为模型能力。
- 单次、每领域六个样本不足以稳定估计 P95 或比较领域总体能力。当前 train 任务用于开发画像，后续正式比较另用冻结评估集合。
- 时间窗过滤依赖同一机器的 τ² start/end 时间戳；原始重放记录保留。无有效 simulation 结果时，工具统计标记为未过滤的部分运行，不用于完整时长归因。
- 各领域采样只是动作数排名的粗分层，不保证覆盖最极端任务；不得将动作数直接称为短/长上下文。

## 数据文件

- manifest.json：完整任务 ID、domain、抽样档位、预期动作数和执行顺序。
- profiles.jsonl / profiles.csv：逐任务质量、长度、时间分解、工具及资源统计。
- domain-summary.json / domain-summary.csv：分领域汇总。
- 每个 instance 目录：tasks、requests、tools、llm_calls、runtime、memory JSONL，stdout/stderr，metadata 和 tau2-result.json。
- *-llama.log / *-resources.jsonl：后端日志和每秒 GPU、cgroup、脱敏 slots 采样。
- protocol.json、backend-command.json、model.json、python-packages.json、source/：冻结条件与采集源码；主目录 analysis-source/ 保存最终分析及重放延迟修复后的代码。

## 重建统计

```bash
python -m agentserve.profile --out /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z/step-limit-120 --summarize-only
python /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z/step-limit-120/build_report.py /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z/step-limit-120
```
