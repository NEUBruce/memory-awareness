# 三领域低负载画像

已记录 18/18 个任务。此批用于开发集工作负载画像，不是并发吞吐对比，也不是整个领域的能力评测。

## 配置与采样

- Qwen3-8B Q4_K_M，thinking 开启；采样沿用已验证 Pilot（temperature=0.6、top_p=0.95、top_k=20、min_p=0、seed=300）。
- Gateway K=1、完整任务 N=1；后端 S=4，总 context=131072，每 slot=32768，f16 KV、全 GPU offload、FlashAttention on；未缩短输出。
- 每任务重启后端；无跨任务 prefix 复用，任务内部允许正常 prefix 复用。开启 slots/perf 观测。模型加载在任务提交前完成。
- 每领域从 train 集按预期动作数排名分三档，各固定随机抽 2 个任务；随后随机化 18 个任务的执行顺序。完整清单与 strata 见 manifest.json。
- 预期动作数不是实际步骤数或上下文长度；不根据成功率筛选任务。额外工具延迟为 0，max_steps=60，timeout=900 秒。
- Agent 与 User Simulator 的客户端调用分别计时，包含客户端处理和内部重试，不是纯设备执行或纯网络时间。工具记录按 simulation 时间窗过滤评测阶段重放。

## 分领域汇总

以下中位数来自各领域已记录任务；小样本单次结果不代表总体分布，失败与截断不会被丢弃。

| Domain | 有效评分/执行 | 成功 | E2E 中位数(s) | 步数中位数 | 最大prompt中位数 | 最长单次输出中位数 | Agent调用中位数(s) | User调用中位数(s) |
|---|---|---|---|---|---|---|---|---|
| airline | 6/6 | 1 | 143.0 | 12.0 | 7356 | 2122 | 131.0 | 5.9 |
| retail | 6/6 | 2 | 104.2 | 12.0 | 7757 | 1220 | 92.1 | 6.6 |
| telecom | 6/6 | 3 | 150.6 | 18.0 | 10680 | 1225 | 126.8 | 10.7 |

## 逐任务结果

| Instance | 预期动作数 | 评分 | E2E(s) | LLM步数 | Agent/User工具数 | 初始→最大prompt | 最长输出 | 截断数 |
|---|---|---|---|---|---|---|---|---|
| retail-00-c837649c | 0 | 评分失败 | 110.2 | 9 | 4/0 | 4920→6570 | 2232 | 0 |
| airline-01-4523540f | 3 | 评分失败 | 160.6 | 10 | 5/0 | 4982→7270 | 2751 | 0 |
| telecom-02-0163b9a6 | 1 | 成功 | 97.3 | 12 | 8/3 | 7203→9309 | 1285 | 0 |
| retail-03-a46e3763 | 1 | 评分失败 | 66.4 | 8 | 4/0 | 4977→7143 | 1105 | 0 |
| retail-04-98010bd9 | 6 | 成功 | 75.9 | 11 | 4/0 | 4951→7777 | 630 | 0 |
| airline-05-76a50887 | 1 | 成功 | 45.2 | 4 | 2/0 | 4959→5567 | 1307 | 0 |
| telecom-06-4740f931 | 8 | 评分失败（步骤上限） | 238.7 | 24 | 15/6 | 7214→12164 | 1400 | 0 |
| retail-07-41cfc0d1 | 5 | 评分失败 | 153.6 | 15 | 9/0 | 4965→9794 | 1335 | 0 |
| airline-08-aea92132 | 2 | 评分失败 | 125.2 | 14 | 6/0 | 4942→6988 | 1376 | 0 |
| telecom-09-e20f2a6e | 4 | 评分失败（步骤上限） | 146.8 | 19 | 5/11 | 7215→10178 | 756 | 0 |
| telecom-10-d29a1dc0 | 5 | 成功 | 154.5 | 17 | 9/8 | 7208→11183 | 1165 | 0 |
| retail-11-da4ea2a5 | 7 | 评分失败 | 98.3 | 13 | 6/0 | 4956→7737 | 908 | 0 |
| airline-12-535fa30d | 4 | 评分失败 | 412.6 | 21 | 13/0 | 4962→13395 | 5471 | 0 |
| telecom-13-bb2cfe7d | 7 | 评分失败（步骤上限） | 257.5 | 22 | 11/8 | 7214→12164 | 2175 | 0 |
| airline-14-86e50149 | 0 | 评分失败 | 125.5 | 9 | 6/0 | 4967→7442 | 1864 | 0 |
| telecom-15-8fddbc8e | 1 | 成功 | 48.2 | 5 | 4/0 | 7225→7980 | 1105 | 0 |
| airline-16-6f4b6612 | 2 | 评分失败 | 247.5 | 22 | 12/0 | 4938→11562 | 2381 | 0 |
| retail-17-3d914f93 | 10 | 成功 | 181.5 | 14 | 10/0 | 4989→11298 | 3948 | 0 |

## 时间与上下文图

![任务时间分解](timing-breakdown.png)

黑色标记为 Task wall time。堆叠为客户端调用和工具耗时；进程启动、初始化、评测及未分解工作不强行归入某类。未评分任务的部分执行也保留。

![上下文增长](prompt-growth.png)

![长度分布](length-distributions.png)

## 有效性与解释边界

- airline：请求错误 0，客户端调用错误 0，步骤上限 0，截断请求 0；实际 Agent 工具 44，User 工具 0；排除非 simulation 工具记录 44。
- retail：请求错误 0，客户端调用错误 0，步骤上限 0，截断请求 0；实际 Agent 工具 37，User 工具 0；排除非 simulation 工具记录 37。
- telecom：请求错误 0，客户端调用错误 0，步骤上限 3，截断请求 0；实际 Agent 工具 52，User 工具 36；排除非 simulation 工具记录 32。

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
python -m agentserve.profile --out /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z --summarize-only
python /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z/build_report.py /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1/results/domain-profile-20261103T050752Z
```

## 可用于下一轮配置的发现

1. **当前低负载以本地生成耗时为主。** 在 15 条未触及边界的轨迹中，Agent 客户端调用合计占 simulation 时长约 94.5%，User Simulator 约 5.2%；后端报告的 decode 时间占 backend HTTP 时间约 96.3%。这描述本批低负载，不能直接推断高并发下的瓶颈，也不能区分 GPU 算力与带宽瓶颈。
2. **自然工具等待太短，不足以覆盖长等待场景。** 上述轨迹实际领域工具合计约 50 毫秒。后续需要受控延迟敏感性实验；可先试 0/1/5 秒，再看其相对模型服务时间的比例。采集过程中发现并修复了 get_response 包装会延迟状态重放的问题：当前实现为初始化/评测重放标记 phase，不再注入工具延迟。此批用修复前的零延迟采集版本，不受额外等待污染；按 simulation 时间窗剔除重放记录。旧日志没有 phase 时，应使用本画像分析器，而不是将通用分析器的原始工具记录数当作实际调用数。
3. **空闲计算与逻辑上下文保留可以同时存在。** 外部 User 调用期间共采到 149 个资源样本，其中 120 个观察到闲置 slot 仍报告正的 prompt tokens。这是运行时逻辑状态证据，不是每 Agent 物理 KV 字节数；释放这些状态是否改善吞吐仍需负载实验。
4. **先校准执行边界，再选择任务 mix。** 本批三个 Telecom 任务触及 60 步；max_steps 是 τ² 编排步数，不是 LLM 请求数。120 步补跑单独保留，不用它替换主批次成功率。正常评分失败也可能涉及 Agent/User Simulator 的互动，需检查轨迹，不能直接全归因于本地模型。
5. **按实测特征选长短任务，不按领域或预期动作数猜测。** 例如本批预期动作数为 0 的 retail 样本耗时约 110 秒，而预期动作数为 6 的样本约 76 秒。后续应同时使用初始/最大 prompt、每次输出长度和请求次数分层。
6. **这些数据用于开发画像，不是 Phase 2 机制胜出的证据。** 下一步固定后端参数，增加同时存在的完整任务和持续到达负载，再观察排队、prefix miss/prefill、slot 容量与任务质量；低负载下 prefill 份额较小，不能预设缓存策略会有明显收益。

## 步数上限补跑（不替换原评分）

| Instance | 60步：终止/成功/LLM请求/E2E(s) | 120步：终止/成功/LLM请求/E2E(s) |
|---|---|---|
| telecom-06-4740f931 | max_steps/False/24/238.7 | user_stop/False/9/81.8 |
| telecom-09-e20f2a6e | max_steps/False/19/146.8 | user_stop/False/26/234.8 |
| telecom-13-bb2cfe7d | max_steps/False/22/257.5 | user_stop/True/30/320.6 |

提高上限后的运行是独立重执行，不是从第 60 步续跑。即便固定 seed，外部 API 和生成轨迹仍可能变化，因此不能将每项差异全归因于 max_steps。三项补跑详情见 [独立报告](step-limit-120/REPORT.md)。
