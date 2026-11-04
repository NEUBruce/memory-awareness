# K>8 高并发开发校准

**硬件变更：本轮为 RTX PRO 6000 Blackwell 的 MIG 1g.24gb 实例（24192 MiB），不是上一轮 A30。不得把两轮墙钟耗时直接计算提速比。**

本轮为单 seed、24 任务、突发到达的诊断；不代表稳定到达率容量或统计显著性。

## 固定协议

- Qwen3-8B Q4_K_M 固定 revision/SHA，thinking on；llama.cpp 同一 commit，因旧 native 构建在新 CPU 上 SIGILL，仅重建 CPU 后端为 AVX2 兼容版本，复用同 commit 的原始服务器与 CUDA 库。CUDA 12.0、sm80 PTX 前向兼容构建；命令、CMakeCache 和原失败日志均保留。
- KV f16 unified，总池131072、单请求 cap32768；S=8/16，K=8/12/16，N=24。每个阶段内 seed300 随机化 K 顺序，每组冷启动后端，组内正常 prefix reuse。
- 三领域各8个唯一 train 任务，保留原18画像任务并分层补6个；全部arrival_s=0，max_steps120，子进程保护超时3600秒，无额外工具延迟；真实任务不设置 smoke 输出上限。
- 首轮六条件144次执行；具体完成数和错误见下表。未自动加入K24、额外seed或持续到达率矩阵。

## 运行器预检

- N=16: 初始化通过=True，worker USS峰值3.53 GiB，cgroup峰值10.58 GiB，memory.events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}。此预检仅导入CLI和真实领域DB/tasks，无模型/API调用，不代表完整仿真峰值。
- N=24: 初始化通过=True，worker USS峰值5.43 GiB，cgroup峰值12.54 GiB，memory.events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}。此预检仅导入CLI和真实领域DB/tasks，无模型/API调用，不代表完整仿真峰值。

## 真实任务结果

| S/K | 已记录/计划 | 已评分 | 成功 | 批次秒 | E2E P50/P95秒 | 输出tokens | 输出tokens/s | cached prompt | GW/busy峰值 | deferred峰值 | GPU GiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| 8/8 | 24/24 | 24 | 8 | 3107.4 | 1866.2/3095.6 | 318941 | 102.6 | 49.6% | 8/8 | 0 | 22.84 |
| 8/12 | 24/24 | 24 | 9 | 2153.5 | 1230.8/2119.7 | 242292 | 112.5 | 54.4% | 12/8 | 4.0 | 22.84 |
| 8/16 | 24/24 | 24 | 11 | 2464.8 | 1493.7/2383.2 | 256032 | 103.9 | 40.2% | 16/8 | 8.0 | 22.84 |
| 16/8 | 24/24 | 24 | 11 | 2569.1 | 1531.2/2557.6 | 318630 | 124.0 | 84.4% | 8/8 | 0 | 22.84 |
| 16/12 | 24/24 | 24 | 10 | 2325.5 | 1249.1/2208.9 | 279953 | 120.4 | 80.4% | 12/12 | 0 | 22.84 |
| 16/16 | 24/24 | 18 | 7 | 2198.7 | 1619.8/2192.2 | 173065 | 78.7 | 56.6% | 16/16 | 0 | 22.84 |

任务成功是tau2 reward>=1；正常进程退出不等于业务成功。P95每组只有24样本，应查看逐任务和重复间变化。平均busy/deferred等为采样近似，backend_ms包括后端排队和执行，不能据此分解精确后端等待。

## 错误、资源与质量

- S8K8: 请求错误=0，输出length=2，step-limit=1；worker USS峰值=5.95 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 8, 'success': 3}, 'retail': {'submitted': 8, 'scored': 8, 'success': 3}, 'telecom': {'submitted': 8, 'scored': 8, 'success': 2}}。
- S8K12: 请求错误=0，输出length=0，step-limit=0；worker USS峰值=5.92 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 8, 'success': 2}, 'retail': {'submitted': 8, 'scored': 8, 'success': 4}, 'telecom': {'submitted': 8, 'scored': 8, 'success': 3}}。
- S8K16: 请求错误=0，输出length=1，step-limit=1；worker USS峰值=5.91 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 8, 'success': 3}, 'retail': {'submitted': 8, 'scored': 8, 'success': 4}, 'telecom': {'submitted': 8, 'scored': 8, 'success': 4}}。
- S16K8: 请求错误=0，输出length=1，step-limit=2；worker USS峰值=5.95 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 8, 'success': 4}, 'retail': {'submitted': 8, 'scored': 8, 'success': 4}, 'telecom': {'submitted': 8, 'scored': 8, 'success': 3}}。
- S16K12: 请求错误=0，输出length=1，step-limit=2；worker USS峰值=5.90 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 8, 'success': 3}, 'retail': {'submitted': 8, 'scored': 8, 'success': 4}, 'telecom': {'submitted': 8, 'scored': 8, 'success': 3}}。
- S16K16: 请求错误=112，输出length=0，step-limit=0；worker USS峰值=5.89 GiB；cgroup events增量={'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}；领域评分={'airline': {'submitted': 8, 'scored': 5, 'success': 1}, 'retail': {'submitted': 8, 'scored': 7, 'success': 5}, 'telecom': {'submitted': 8, 'scored': 6, 'success': 1}}。

## 图表

![六条件概览](overview.png)

![并发时间线](concurrency.png)

## 可追溯文件

- manifest.json / selection.json / protocol.json / environment.json / model.json：冻结输入及硬件/协议。
- preflight-S8、preflight-S16：容量预检及原始响应。预检输出cap只验证功能，不是完整Agent任务。
- A-S8、B-S16：逐组任务、请求、工具、LLM调用、runtime、memory、GPU/cgroup/slot/worker时间线、完整评分副本。
- *-resource-events.json：每组memory.events及CPU计数器增量；显存使用来自MIG NVML，设备利用率计数器未暴露，不能报告GPU utilization曲线。
- extended-summary.json/csv、per-task.csv：派生结果；build_report.py及source/、CMakeCache.txt：报告与执行源码。
- 原兼容性失败日志保留。六条件均已结束；completed.json仅表示执行矩阵结束，不表示144次任务全部成功或有效评分。

## 配对描述（单次观测）

- S8K8 → S8K12: 批次耗时变化 -30.7%，输出tokens变化 -24.0%；成功 8/24 → 9/24；busy峰值 8 → 8，deferred峰值 0.0 → 4.0。
- S8K8 → S8K16: 批次耗时变化 -20.7%，输出tokens变化 -19.7%；成功 8/24 → 11/24；busy峰值 8 → 8，deferred峰值 0.0 → 8.0。
- S8K8 → S16K8: 批次耗时变化 -17.3%，输出tokens变化 -0.1%；成功 8/24 → 11/24；busy峰值 8 → 8，deferred峰值 0.0 → 0.0。
- S16K8 → S16K12: 批次耗时变化 -9.5%，输出tokens变化 -12.1%；成功 11/24 → 10/24；busy峰值 8 → 12，deferred峰值 0.0 → 0.0。
- S16K8 → S16K16: 批次耗时变化 -14.4%，输出tokens变化 -45.7%；成功 11/24 → 7/24；busy峰值 8 → 16，deferred峰值 0.0 → 0.0。

这些差异不能消除生成路径和外部API波动的影响；增大K的结论需要结合成功goodput、工作量与实际busy/deferred，必要时重复。

实时执行状态见 [STATUS.md](STATUS.md) 与 status.json。

## 人工复核结论

本轮六条件均结束，共 **144 次任务执行、138 次有效评分、6 次基础设施失败**。完成矩阵不代表全部任务成功。所有条件来自同一 Blackwell MIG 1g.24gb，不与 A30 历史耗时合并。

### 1. 已找到可用于 Phase 2 的共享 KV 容量边界

S16/K16 的 400 次 HTTP 请求尝试中有 **112 次 HTTP 500（28%）**，涉及 17 个任务，最终 6 个任务未评分（提交任务的25%）。Agent 客户端日志只有6次最终异常；112包含SDK/上层重试，不能称为112个独立任务失败。

后端日志出现275条“KV cache找不到空位、缩小batch重试”警告，以及 **7次 n_batch=1、ret=1 的最终decode失败事件**。错误文本为 `Context size has been exceeded.`。固定版本源码 `tools/server/server-context.cpp:4703` 对应此路径；随后向所有正在执行的 slots 发错、释放并清空上下文。因此一个池容量事件会影响多个任务，重试可能再次形成并发压力。

第一次HTTP 500前约0.9秒：16个slots同时执行，slot逻辑token计数之和为 **131128**，接近配置总池131072；最大的单slot只有 **10869**，远低于32768上限。这支持**共享池耗尽**，而非某个请求单独达到32k。该逻辑计数可能包含待处理batch token或重复共享prefix，不能当成精确物理KV占用；根因以实际分配失败日志与源码为证。

![共享KV失败窗口](kv-failure-window.png)

六组显存峰值均约22.84 GiB，容器memory.events的max/oom/oom_kill增量均为0。显存预分配使物理峰值平坦，但不阻止池内token容量耗尽。不能将这次错误称为Linux物理OOM，也不能凭显存曲线平坦认为没有内存压力。GPU设备利用率计数器未暴露，busy slots也不等于GPU利用率百分比。

S16/K8、S16/K12分别有27、33条可恢复KV重试警告，无HTTP失败；S8三组没有此类警告。即使只执行8路，16个slots保留的闲置上下文也可能触发回收；固定版本运行时已经会尝试清理idle slots。仅再实现一个idle-cache清理策略，未必能形成有效创新。

### 2. 同K增加slots的证据，比直接增加K的耗时差更清楚

S8/K8 → S16/K8：

- 输出量318941 → 318630，差约-0.1%；批次耗时3107.4 → 2569.1秒，下降17.3%。
- cached prompt比例49.6% → 84.4%；请求级prefill报告秒之和948.6 → 476.2。该时间和存在并发重叠，不能直接当作GPU墙钟或精确归因。
- 最大实际执行并发均为8，平均busy约7.42 → 7.38，改善不能解释为多执行了八路。
- 请求数400 → 448，输入token总量也变化；成功8/24 → 11/24。相同输出总量不代表相同生成路径或任务质量。

这为“更多slots保留上下文、减少重算”提供较强的单次观测证据。但User Simulator累计时延和P95也变化，仍需重复，不宣称缓存解释了全部17.3%。

### 3. K>S主要增加了后端排队，尚未证明额外准入有稳定收益

| S=8时K | Gateway排队P95 | 请求总时延P95 | 平均busy slots | 平均backend deferred / 峰值 |
|---|---:|---:|---:|---:|
| 8 | 118.0秒 | 205.6秒 | 7.42 | 0 / 0 |
| 12 | 62.6秒 | 150.8秒 | 7.20 | 2.39 / 4 |
| 16 | 48.8秒 | 183.7秒 | 7.31 | 5.11 / 8 |

实际执行峰值仍为8，K增加后Gateway队列变短而backend deferred增加。backend_ms同时包含排队和执行，不能将其减去prefill/decode报告时间就声称得到精确后端等待。

K12/K16批次分别更快30.7%/20.7%，但输出量也少24.0%/19.7%，生成路径及User等待不同。尤其K16相比K12：Gateway排队继续减少，请求总时延P95却增加，批次更慢。不能用Gateway queue_ms单项调度优化指标，亦不能声称K>S没有任何可能收益。

### 4. S16/K12已增加实际并发，但相对K8收益有限

实际busy峰值8 → 12，平均busy7.38 → 9.48；批次耗时下降9.5%，输出量下降12.1%，归一化输出tokens/s反而124.0 → 120.4。成功goodput约0.2569 → 0.2580任务/min，几乎相同，成功数11 → 10。K12不能仅凭较短批次获选。

单次观察中S8/K16成功goodput最高（约0.2678任务/min），与S16/K8、S16/K12的差异很小，成功数仅相差一项；不得据此将任何一组命名为正式最优baseline。

### 5. 还存在独立的单请求thinking增长问题

五次 `finish_reason=length` 分布在S8/K8（2）、S8/K16（1）、S16/K8（1）、S16/K12（1）；每次prompt+completion都恰为32768，单次输出约24k–27k。这些是真实任务的单请求context耗尽，不是容量smoke的512-token人为上限，也不是S16/K16共享池错误。

少量长thinking和步骤触限会显著改变总输出、尾时延及批次drain。主结果必须保留这些任务，同时另报告context-bound、step-bound、模型评分失败和infra失败，不能删除后再选更快配置。32k/slot只是上限起点，并不保证所有真实轨迹自然完成。

### 6. 推荐的下一步

1. **正式主runtime候选以S16 unified、总池128k、单请求cap32k为主，K8/K12待开发集复核**；保留S8/K16作为调优简单对照、S16/K16作为压力失败组。S16是保留slots数，不能直接将执行并发固定为16。
2. 先重复上述关键条件，核对生成长度、成功goodput和长任务，必要时开发集补K10/14；随后在选定同一runtime上做持续到达率与工具延迟0/1/5秒，补齐Phase 1。当前只是单seed突发开发校准，不能替代正式评估。
3. **Phase 2聚焦请求级内存感知准入**：结合待入队prompt长度、正在执行的上下文及生成增长余量，动态控制实际准入；低压力增加并发，高压力提前将请求留在Gateway，避免池耗尽后成批失败。与相同S/总池下开发集选出的最佳fixed-K比较。
4. 显存RSS/峰值对预分配池不敏感，不能只用它触发限流。逻辑slot token也只是代理，需校准共享prefix、待prefill与idle回收。未知thinking增长下，估计加余量是风险控制，不能声称有硬保证；若要严格保证容量，需要最坏情况预留或运行时支持可靠抢占，当前都未验证。
5. 检查失败后的SDK重试放大，记录策略开销与长任务等待；所有对照保持同样重试配置。不得靠少生成、跳过失败任务、改变精度来取得收益。

CPU平均消耗约1.23–1.26核（限额8核），被throttle的period约0.4%–0.6%，本轮不支持运行器CPU是主要持续瓶颈的判断。外部User调用无最终错误，但部分组P95约63秒，属于重复实验需要控制/记录的干扰。

审计与复现：[audited-analysis.json](audited-analysis.json)、[audit_analysis.py](audit_analysis.py)、[逐任务表](per-task.csv)。没有为本次复核启动额外推理或API实验。

