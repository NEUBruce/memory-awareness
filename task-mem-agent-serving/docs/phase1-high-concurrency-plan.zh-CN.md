# Phase 1：K>8 的下一轮实验设计

状态：**首轮六条件已结束**，共144次执行、138次有效评分。S16/K16触发共享KV池容量失败，112次HTTP 500，6次任务infra失败；其他五组全部评分。详见[实测报告与人工复核](../results/high-concurrency-20261103T232051Z/REPORT.md)。本轮为Blackwell MIG 1g.24gb，与原A30不同，不跨硬件比较耗时。以下保留原执行设计；重复seed、K24及持续到达率矩阵尚未执行。

## 要回答的问题

1. 固定后端 S=8，把 Gateway K 提高到 12/16，是减少 GPU 空闲，还是把等待从 Gateway 转移到后端？
2. 相同总 KV 预算下，把 S 提高到 16，能否增加有效并发、上下文保留和成功工作量？
3. 更高并发的拐点来自 decode 饱和、KV 容量、上下文重算，还是 Agent 运行器及外部 User Simulator？

K 是 Gateway 已准入的 HTTP 请求上限；S 是后端 slot 数；N 是同时运行的完整 Agent 任务上限。当前任务内部按步骤串行调用 Agent 模型，因而实际并发通常不超过 min(K,S,N)，还会受工具及 User 等待影响。K>S 可以增加后端未分配 slot 的等待请求，但不增加可同时执行的 slots。不能把 Gateway active 当作 GPU 正在执行的请求数。

上一轮 N=8，直接修改 K 无法测试超过八路的实际 Agent 请求。`agentserve.slot_calibrate` 的条件、N 和汇总元数据也均写死，不能仅改启动命令后声称得到高并发实验。

## 固定条件

- Qwen3-8B Q4_K_M、thinking on；沿用权重 SHA、llama.cpp / tau2 commit、模板与采样参数。
- unified KV、f16；总池 **131072 tokens**，单请求上限 **32768 tokens**；保持全层 GPU offload、FlashAttention、线程、context shift、RAM cache 配置一致。
- 设备仍为 A30 24 GB；容器 16 GiB / 8 CPU；运行器 BLAS/OpenMP 每进程 1 线程。
- 所有组固定 **N=24**，先验收运行器资源；不能随 S/K 改 N。
- 首轮采用 **24 个唯一 train 任务，airline/retail/telecom 各 8 个**，不按成功率选择；沿用已有开发画像池，并按预期动作数分层补齐每领域两个任务，运行前冻结 manifest。预期动作数只是分层代理，仍记录真实 prompt、输出和步骤分布。
- 每组相同任务、相同顺序及 seed，全部 arrival_s=0；完整任务上限恰好等于任务数，避免 N 前的等待混入本轮比较。
- max_steps=120，工具额外延迟=0；不缩短输出、不截断输入。
- 子进程保护超时统一从 1800 放宽至 **3600 秒**，所有组一视同仁；记录计划到达、派发、结束时间。该参数仍不是从计划到达起算的完整任务 deadline。旧八任务批次只作背景，不与新批次直接计算提速比。
- 每组重启后端与 Gateway，组内保留正常 prefix reuse。外部 User Simulator 保持不变，单独统计其时延、错误及限流。

## 分阶段矩阵

| 阶段 | S | K | N | 目的 |
|---|---:|---|---:|---|
| A：排队位置 | 8 | 8、12、16 | 24 | 固定 slots，测超额准入及两层排队 |
| B：实际执行容量 | 16 | 8、12、16 | 24 | 同预算扩 slots，区分 retention 与实际并发 |
| C：可选边界 | 16 | 24 | 24 | 若 B 稳定且仍有收益，再测试超过 S 的准入 |

先做 A 的单次开发探测：**3×24=72 次任务执行**。S=16 通过预检后再做 B，合计 **144 次**。如六组可运行，再补 seed=301、302，核心六条件总计 **432 次**。各 seed 内随机化条件顺序，保存实际顺序；单次探测只作诊断，不声明显著性。

B 阶段后端关键参数为：

```text
--parallel 16
--ctx-size 131072
--kv-unified
--kv-unified-per-slot 32768
--cache-type-k f16
--cache-type-v f16
```

S=16 不代表保证 16×32k 同时驻留。总池除以 slot 数的粗略容量尺度从 16k 降至 8k，但这不是 unified 模式给每个 slot 的固定分区。画像请求常在 6–10k 以上，且还会生成 thinking，因此这一组可能暴露共享池压力。不能仅凭 prompt 相加预测真实 KV 分配、释放或失败；以运行时行为为准。

## 预检与执行顺序

1. **先验证运行器 N。** 从 N=16 到 N=24，检查领域初始化、USS/RSS、cgroup memory.current、memory.events 增量、CPU throttling、外部 User API。上一轮 N=8 的 worker USS 峰值约 2 GiB，不能线性外推为 N=24 已安全。保留后端模型加载与文件缓存的实际影响。若 N=24 不可行，统一改为 N=16，冻结后所有核心组重新匹配；取消 K=24，记录 N=16 已限制最大可产生请求数。
2. **S=8 完成阶段 A。** 确认 K=12/16 时实际 Gateway active 确实超过 8，以及 slot busy 峰值是否达到 8；未触发即标记“未充分施压”，不把平坦曲线解释为饱和。
3. **S=16 做独立功能预检。** 检查启动成功、16 个 slots、每 slot 上限 32768、8/12/16 路可解析工具调用，以及单请求大于 16k 的输入容量。容量 smoke 如设置输出限制，必须单列，不能作为真实任务完成结果。
4. **S=16 完成阶段 B。** 保留容量错误、deferred 和 KV 相关日志；发生 OOM、后端崩溃或失去健康响应时结束当前条件并完整记账。若 S=16 在相同预算下不可行，报告容量边界，停止该分支，不临时降低 KV 精度或扩大总池凑齐矩阵。
5. 六组复核成功率、输出量和运行器影响，再决定重复与阶段 C。不要因为一次更快就直接扩大 K。

## 必须采集与解释的指标

| 层次 | 指标 | 判读要点 |
|---|---|---|
| 完整任务 | 全部提交/评分/成功/失败数，成功任务每分钟，E2E P50/P95，批次耗时，长任务时延 | 24 样本 P95 不稳定，给出逐任务结果和重复间差异 |
| Gateway | queue_ms、active/waiting 时间线、实际并发峰值 | K>S 时 queue_ms 下降不一定代表任务更快 |
| 后端 | busy slots、requests_processing/deferred、cached tokens、prefill/decode timings | requests_processing 的运行时语义要与 busy slots 对照；后端等待不能被 backend_ms 单独识别 |
| 工作量与质量 | 每任务 reward、prompt/output tokens、步骤/工具调用数、finish_reason | 输出更少、早失败或路径变短不能直接算并发收益；token/s 只作辅助 |
| 资源与干扰 | GPU 使用/利用率，后端及 worker 内存，cgroup events，CPU throttling，User API 时延/限流 | 分清 KV 容量、物理 OOM、CPU 和外部 API 瓶颈 |

0.5–1 秒采样保留全程时间线；请求起止事件另用于并发积分，避免仅看峰值。计算平均 busy slots、GPU 空闲比例、Gateway/后端队列面积与请求延迟，突出任务仍有 backlog 的竞争阶段，并单列最后 drain 阶段。

当前 Gateway `backend_ms` 从准入到响应结束，包含后端排队、网络与执行。不能用它减去 runtime prefill/decode 的和声称得到精确后端排队时间。若能可靠对应运行时 request_id/slot 分配时间，再增加请求级后端等待；否则明确只报告计数/采样代理。

同时报告每组显存峰值和相对基线的 cgroup events 增量。预分配 KV 下显存峰值接近不变，并不说明没有上下文容量压力。逻辑 token 数、可复用 prefix 和实际物理 KV 字节不是同一个指标。

## 配对比较与决策

- **S8K8 → S8K12/16：** 若 Gateway 排队减少但 deferred 增多、E2E/goodput 无改善，说明等待位置转移；继续放宽 K 的价值小。若有改善，检查是否填补步骤间空闲以及是否伴随输出或质量变化。
- **S8K8 → S16K8：** 固定执行上限，主要检查更多 slots 的上下文保留/复用收益；不预设收益必然来自缓存。
- **S16K8 → S16K12/16：** 检验更多实际执行并发的收益和拐点；busy slots 必须确实超过 8。
- **S8K12/16 → S16K12/16：** 固定 Gateway 准入，检查增加后端 slots 是否改善 deferred、时延或吞吐，以及是否引入 KV 压力。

在开发任务上依据成功 goodput、任务完成时延、质量、失败与长任务公平性选择候选。不要只用 tokens/s 或批次耗时选最优 K；可在拐点补 K=10/14 等邻近整数。统一 runtime 配置后，正式评估中的 fixed-K 与未来 Phase 2 使用相同 S 和总预算。

首轮输出六条件的“任务 goodput / 时延 / 实际 busy / deferred / prefix reuse / 内存”图，以及逐任务评分和工作量表。突发实验定位拐点后，再在选定 S 下做持续到达率与受控工具等待；两者才能补齐 Phase 1 对过载、排队、上下文增长和步骤间 idle 的要求。

## 运行器需要的改动

执行前将校准入口参数化，至少支持 conditions、N、manifest、seed、timeout 和总池/单请求 cap；移除现有 N=8、三条件、seed=300 的硬编码。协议与汇总必须记录实际参数，不修改历史结果或历史源码快照。统一复用已验证的 worker/Gateway/GPU/cgroup/slot 采样，增加运行前后资源事件差值，保留每组全部失败任务与评分副本。

执行入口已支持条件、N、seed、保护超时与后端命令参数；本轮固定总池/单请求 cap，并复用冻结 manifest。首轮已启动真实任务及外部 User API。
