# 共享 KV 的 4/8-slot 校准

本实验验证 8-slot 可行性及扩展并发范围。使用同一批真实 Agent 开发任务进行突发校准，**不是稳定到达率容量估计或正式统计基线**。

## 固定条件

- Qwen3-8B Q4_K_M、thinking on、f16 KV；总 context=131072，单 slot 上限=32768；共享 KV、RAM prompt cache=0、fit/context shift off；模型与采样沿用已验证配置。
- 8 个真实开发任务，3 airline / 3 retail / 2 telecom，全部在 t=0 计划到达，完整任务上限 N=8，max_steps=120，子进程 timeout=1800 秒，额外工具延迟=0。
- 任务按低负载画像中的耗时排序选取短、中、长样本，不按成功率挑选；manifest 在运行前冻结。
- 各组重启后端，组内保留正常 prefix reuse；seed=300，仅一次重复。运行器 BLAS/OpenMP 线程统一限制为 1，模型服务端线程参数保持原值。
- S4/K4 与 S8/K4 对比 slot/retention 容量；S8/K4 与 S8/K8 对比 Gateway 并发上限。历史非共享 KV 数据不纳入此表。

## 本地功能预检

- 启动 8 slots，接口报告每 slot 上限 32768；采样观察到 8 个 slot 同时处理。8 个并发 function-calling 请求均返回可解析工具调用。
- 单请求输入 18016 tokens，超过 16k，HTTP 200；此容量 smoke 生成 512 tokens 后触及人为设置的 512-token 输出上限。它不证明自然回答完成，也不是 context 耗尽。最初过严的自然结束断言失败日志保留于 preflight-console.log。
- smoke 不作为宏基准性能结果，真实任务没有使用该输出上限。

## 真实任务校准

| 条件 | 有效评分 | 成功 | 批次耗时(s) | Task P50(s) | 正常退出任务/min | 成功任务/min | 输出tokens/s | GPU峰值(GiB) | 实际GW峰值 | busy slot峰值 |
|---|---|---|---|---|---|---|---|---|---|---|
| S4K4 | 8/8 | 2/8 | 708.38 | 328.29 | 0.68 | 0.17 | 102.58 | 22.86 | 4 | 4 |
| S8K4 | 8/8 | 2/8 | 578.43 | 303.41 | 0.83 | 0.21 | 124.68 | 22.86 | 4 | 4 |
| S8K8 | 8/8 | 2/8 | 477.95 | 224.75 | 1.00 | 0.25 | 138.97 | 22.86 | 8 | 8 |

“正常退出”包含 reward=0 和步骤上限，不能当作成功业务完成。批次速度含子进程启动、User Simulator 与最后长任务的 drain；P95 只有 8 个样本，不作稳定尾延迟结论。

![校准概览](calibration-overview.png)

![并发时间线](concurrency-timeline.png)

## 工作量、质量与资源核对

| 条件 | LLM请求 | Prompt tokens | Output tokens | 缓存prompt占比 | HTTP错误 | 输出截断 | 步数触限任务 | peak workers | workers USS峰值(GiB) | cgroup峰值(GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| S4K4 | 84 | 604854 | 72667 | 59.54% | 0 | 0 | 0 | 8 | 1.96 | 16.00 |
| S8K4 | 91 | 702656 | 72117 | 90.35% | 0 | 0 | 0 | 8 | 2.00 | 16.00 |
| S8K8 | 85 | 605560 | 66420 | 89.17% | 0 | 0 | 0 | 8 | 1.98 | 15.95 |

并发竞争阶段的缓存观测（按请求准入时仍在运行的任务数 >4 筛选；是逻辑 prompt 比例，不是物理 KV 占用）：

| 条件 | 竞争阶段请求数 | 缓存prompt比例 | 全组报告prefill秒之和 | runtime每次decode平均busy slots |
|---|---|---|---|---|
| S4K4 | 50 | 22.83% | 112.58 | 2.21 |
| S8K4 | 49 | 81.44% | 39.26 | 2.80 |
| S8K8 | 53 | 83.09% | 43.81 | 3.31 |

prefill 秒之和是请求级计时汇总，可能与其他请求的计算重叠，不能当作纯设备墙钟时间。竞争阶段和整组工作量均随生成轨迹变化。

各组逐任务结果：

| 条件 | Instance | Domain | 评分 | 终止 | LLM请求 | 输出tokens | E2E(s) |
|---|---|---|---|---|---|---|---|
| S4K4 | telecom-15-8fddbc8e | telecom | 1.0 | user_stop | 5 | 2187 | 199.67 |
| S4K4 | telecom-13-bb2cfe7d | telecom | 0.0 | user_stop | 6 | 3090 | 226.40 |
| S4K4 | retail-03-a46e3763 | retail | 0.0 | user_stop | 6 | 2236 | 263.92 |
| S4K4 | airline-05-76a50887 | airline | 1.0 | user_stop | 5 | 5639 | 283.17 |
| S4K4 | retail-00-c837649c | retail | 0.0 | user_stop | 11 | 6892 | 373.42 |
| S4K4 | retail-17-3d914f93 | retail | 0.0 | user_stop | 14 | 7976 | 385.45 |
| S4K4 | airline-01-4523540f | airline | 0.0 | user_stop | 16 | 14348 | 488.19 |
| S4K4 | airline-12-535fa30d | airline | 0.0 | user_stop | 21 | 30299 | 708.38 |
| S8K4 | airline-05-76a50887 | airline | 1.0 | user_stop | 5 | 2813 | 155.56 |
| S8K4 | retail-03-a46e3763 | retail | 0.0 | user_stop | 6 | 2557 | 160.32 |
| S8K4 | telecom-15-8fddbc8e | telecom | 1.0 | user_stop | 5 | 3537 | 176.86 |
| S8K4 | retail-00-c837649c | retail | 0.0 | user_stop | 8 | 4003 | 217.49 |
| S8K4 | retail-17-3d914f93 | retail | 0.0 | user_stop | 12 | 10452 | 389.33 |
| S8K4 | airline-12-535fa30d | airline | 0.0 | user_stop | 9 | 13712 | 433.89 |
| S8K4 | airline-01-4523540f | airline | 0.0 | user_stop | 14 | 15347 | 473.64 |
| S8K4 | telecom-13-bb2cfe7d | telecom | 0.0 | user_stop | 32 | 19696 | 578.43 |
| S8K8 | airline-05-76a50887 | airline | 1.0 | user_stop | 3 | 2051 | 114.84 |
| S8K8 | telecom-15-8fddbc8e | telecom | 1.0 | user_stop | 6 | 2477 | 131.05 |
| S8K8 | retail-00-c837649c | retail | 0.0 | user_stop | 7 | 2716 | 144.51 |
| S8K8 | retail-03-a46e3763 | retail | 0.0 | user_stop | 11 | 4424 | 191.40 |
| S8K8 | telecom-13-bb2cfe7d | telecom | 0.0 | user_stop | 9 | 6267 | 258.09 |
| S8K8 | retail-17-3d914f93 | retail | 0.0 | user_stop | 14 | 10433 | 331.09 |
| S8K8 | airline-12-535fa30d | airline | 0.0 | user_stop | 13 | 18271 | 458.04 |
| S8K8 | airline-01-4523540f | airline | 0.0 | too_many_errors | 22 | 19781 | 477.95 |

## 解释范围

- 共享池约 128k，单请求上限 32k，不保证同时容纳 8×32k。逻辑 token 数和物理显存占用不是同一个指标。
- GPU 是整张设备的采样值；workers USS 为采样的独立任务进程 USS 之和，cgroup 包含文件缓存。完整 CPU/内存事件保留在资源文件中。
- 各组可能产生不同对话、工具路径、输出量和质量。固定 seed 不能消除外部 API 或计算数值导致的轨迹波动；不把单次 successful goodput 差异全部归因于 slot 数。
- 此批只有 8 个任务、单次重复和突发到达；能证明实际并发与配置可行性，但不足以选定正式最优 K 或证明稳定到达率容量。
- 不把测试中出现的 context/KV 容量错误一律称为物理 OOM；服务错误、输出截断、步骤边界与质量分别保留。

## 复现与数据

- workload.yaml、manifest.json、protocol.json、model.json：冻结输入、参数与条件顺序。
- 每组目录中保存任务、请求、工具、LLM客户端、runtime、memory 日志及 tau2-results/ 评分副本。
- *-resources.jsonl：GPU/cgroup/脱敏 slot 采样；*-workers.jsonl：Gateway 队列、任务进程数量/USS/CPU；*-final-metrics.*：后端最终计数器。
- *-backend-command.json 与 *-llama.log：实际命令和后端日志；source/ 为执行时源码。
- 在新结果目录准备同一 manifest 与预检记录后，从项目根目录运行 python -m agentserve.slot_calibrate --out <新目录>；脚本拒绝覆盖已有 conditions.jsonl。预检过程见原始 preflight.py、修正版 preflight_revised.py 和保留的原始记录。

## 校准结论与下一步

1. **8 slots 在当前预算下已通过功能和真实任务验证。** 总 KV 池保持 131072、单请求上限 32768、KV f16、模型权重不变，实际真实任务观察到 8 路执行。未启用 CUDA managed-memory 环境开关，不能将 KV unified 与显存不足时回退主存混为一谈。
2. **更多 slots 在相同 K 下改善了本批上下文复用。** S4/K4 到 S8/K4：整组缓存 prompt 比例由 59.5% 到 90.4%，超过四个任务存活的竞争阶段由 22.8% 到 81.4%。请求级报告的 prefill 秒之和由 112.6 到 39.3。两组输出量差约 -0.8%，批次耗时下降约 18.3%，成功数同为 2/8；这提供了上下文保留作用的初步证据，不是统计显著性证明。
3. **放宽至 K=8 扩大了可实际使用的并发。** S8/K4 到 S8/K8：批次耗时下降约 17.4%，输出 token 量也下降约 7.9%，因此不能将全部耗时差解释为调度收益。按批次墙钟归一化的输出 tokens/s 提升约 11.5%，仍需重复和持续到达率验证。
4. **建议正式候选配置采用 S=8 unified，总池 128k，单请求 cap=32k，主扫 K=1/2/4/8。** S=4 保留为匹配参考组。最佳 fixed-K 在开发集调优，必要时补测峰值邻近整数 K；不能默认 K=8 永远最佳。
5. **正式负载前再验证 N>8 的运行器资源。** 本批 N=8 实际 USS 峰值约 2 GiB，但 N=16 尚未实测；更大 N 与持续到达能进一步观察排队及 prefix 竞争。未测试 S=16，也没有保证 8 个请求都能同时用满各自 32k。

本次共 24 个宏基准任务执行，全部有效评分，HTTP/客户端错误和输出 token 截断为零，未触及 max_steps。框架测试 23 passed。原始数据没有与历史独立 KV 或低负载画像混合。
