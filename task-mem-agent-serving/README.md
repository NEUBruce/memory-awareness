# CSE291A — 内存感知的 Agent 边缘推理服务

本项目是课程项目 **Memory-Aware Agent Edge Serving** 的 Phase 1 实验框架。它使用真实 τ²-Bench-Verified 任务，通过 FIFO Gateway 控制本地模型请求的并发，记录任务质量、端到端延迟、请求排队、工具调用和内存数据。

核心研究问题：**在内存受限的环境中，如何通过准入与调度，提高成功完成的 Agent 工作量，同时控制内存使用？**

项目范围与阶段交付标准见 [原始项目要求（中文整理）](docs/project-requirements.zh-CN.md)。该文档区分课程要求、候选机制与本仓库的实现选择。

## 当前进度

目前已完成：

- FIFO 请求准入、真实 τ² 任务运行、工具延迟注入、监控和结果分析。
- 支持 CUDA 的 llama.cpp 构建，以及模型直连和 Gateway 两条路径的工具调用验证。
- Qwen3-8B Q4_K_M、thinking 模式的单任务 Pilot 和 K=1/2/4 小规模对比。
- 23 项离线测试通过，覆盖任务结果汇总、分位数边界、跨领域配置和画像采集。

**当前数据属于 baseline pilot，不是已经充分验证的正式性能基线。** 每组只有 4 个任务实例、3 个唯一任务 ID、1 次重复，成功率仅 25%。这些数据能验证实验链路和并发控制，但不足以确定最佳 K，也不足以选择 Phase 2 的内存感知机制。

[查看本轮实验报告、图表与原始数据](results/qwen3-baseline-32k-20261103T042745Z/REPORT.md)。

## 实验架构

```text
真实任务 ID + 固定到达时间 + 工具延迟配置
                    |
                    v
      Workload Driver / 独立 τ² 任务进程
          保存对话历史、执行真实领域工具
                    |
                    | Agent 的 OpenAI-compatible 请求
                    v
        FIFO Gateway :8001，活跃请求数 <= K
                    |
                    v
       llama-server :8080，模型与后端配置固定
                    |
                    v
        请求日志 / 内存采样 / runtime metrics

User Simulator --> 独立外部模型 API
任务成功与否   <-- τ² Evaluator 的实际评分
```

这是完整 Agent 任务执行的 macrobenchmark。后续模型请求由 Agent 根据前一步结果产生，保留步骤依赖；不是把预录请求当作独立请求进行压力重放。

### N、K、S 的区别

| 符号 | 含义 | 配置位置 |
|---|---|---|
| N | 正在运行的完整 Agent 任务数，其上限也受实际任务数量限制 | `workload.max_agent_tasks` |
| K | Gateway 同时放行的 LLM HTTP 请求数 | `AGENT_K` / `run_k.sh` 第一个参数 |
| S | llama.cpp 后端 slots 数 | `llama-server --parallel` |

扫描 K 时，必须固定 S、总 context、模型权重、量化、采样和缓存策略。增加 K 不代表增加完整任务数量，也不保证后端有足够的执行容量。

## 项目结构

```text
agentserve/
  admission.py     FIFO 调度、并发限制与取消处理
  gateway.py       OpenAI-compatible 请求转发和请求级日志
  driver.py        按到达时间启动 τ² 子进程，汇总任务评分
  tau2_entry.py    工具调用计时与可控延迟包装
  monitor.py       RSS/USS、宿主机可用内存和后端 metrics 采样
  arrival.py       生成确定性的任务到达序列
  analyze.py       汇总统计、CSV 和图表
configs/
  experiment.yaml  默认任务与模型 API 配置
  llama.local.env  本机 llama-server 路径
scripts/
  start_llama.sh   通用后端启动脚本
  run_k.sh         启动 Gateway/Monitor，运行指定 K，再清理辅助进程
tests/             离线测试
docs/              本机构建说明
results/           实验原始数据、冻结配置和报告
```

## 环境准备

需要 Python 3.10+。τ² 和 llama.cpp 分别安装，不包含在本框架的 Python 依赖中。

```bash
cd /你的路径/CSE291A-AgentServing-Phase1
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'

# 如果尚未安装 benchmark，先克隆，再安装到同一个虚拟环境。
git clone https://github.com/amazon-agi/tau2-bench-verified /你的路径/tau2-bench-verified
pip install -e /你的路径/tau2-bench-verified

# 在 benchmark 根目录检查数据。
cd /你的路径/tau2-bench-verified
tau2 check-data

# 回到本框架。
cd /你的路径/CSE291A-AgentServing-Phase1
python -m pytest -q
```

User Simulator 的外部 API 凭据通过环境变量提供。本机当前配置使用 `OPENAI_API_KEY`；不要将实际密钥填入 YAML 或提交到仓库。真实任务会消耗外部 API 配额或产生费用。

llama.cpp 的本机 CUDA 编译命令、版本和库路径见 [本机构建说明](docs/llama-local.md)。该文档的原始示例参数不等同于下文 Qwen3 Pilot 的冻结配置。

## 运行实验

### 1. 启动模型后端

本机已编译的可执行文件：

```text
/home/hal217/private/CSE291A/llama.cpp/build/bin/llama-server
```

已验证的 Qwen3 配置如下：

| 项目 | 本轮固定值 |
|---|---|
| 模型 | 官方 Qwen3-8B Q4_K_M GGUF |
| 推理模式 | thinking 开启 |
| GPU | NVIDIA A30，24 GB |
| 容器配额 | 8 核 CPU、16 GiB RAM |
| 后端 slots | 4 |
| 总 context / 每 slot context | 131072 / 32768 tokens |
| KV 类型 | f16 |
| GPU offload / FlashAttention | 全部层 / 开启 |
| RAM slot cache / context shift | 关闭 / 关闭 |
| Agent 采样 | temperature=0.6、top_p=0.95、top_k=20、min_p=0、seed=300 |

在项目根目录，可以直接使用本轮保存的启动脚本：

```bash
BASELINE=results/qwen3-baseline-32k-20261103T042745Z
bash "$BASELINE/start_backend.sh"
```

该脚本在前台运行。另开终端检查：

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/metrics
```

模型当前位于 `/tmp/agentserve-models/Qwen3-8B-Q4_K_M/`，原因是 home 个人磁盘配额不足。临时目录被清理后需要重新下载；仓库 revision 和 SHA256 已保存在本轮 `model.json` 中。

`start_llama.sh` 是较简化的通用脚本，不包含上述完整冻结参数。若要复现本轮实验，应使用保存的 `start_backend.sh` 或 `backend-command.json`，不要直接使用通用脚本默认值。

**Context 是容量约束。** 在本轮配置中，`--ctx-size` 是后端总分配量，并非每个 slot 都拥有全部 131072 tokens。需要同时容纳 prompt 和生成输出，包括 thinking。最初 8 slots × 16k 的探测曾耗尽单 slot context；这与 OOM 是不同故障，原始日志已单独保留。

### 2. 配置真实任务

`configs/experiment.yaml` 的主要字段：

| 字段 | 含义 |
|---|---|
| `tau2.root` | τ² 仓库绝对路径 |
| `tau2.domain` / `task_split` | 领域和任务划分 |
| `tau2.agent_model` | 经 Gateway 调用的本地模型；本机使用 `openai/edge-agent` |
| `tau2.agent_args` | 本地 Agent 的采样等请求参数 |
| `tau2.user_model` / `user_args` | 外部 User Simulator 模型、API base 与采样参数 |
| `gateway.base_url` | Gateway 地址，默认 `http://127.0.0.1:8001` |
| `workload.max_agent_tasks` | 完整任务并行上限 |
| `workload.timeout_s` | 每个任务子进程的执行超时，不含此前等待任务容量的时间 |
| `workload.tool_delay_s` | 每次 Agent 侧领域工具调用额外增加的等待时间 |
| `workload.tasks` | 任务实例 ID、真实 task ID 和计划到达时间 |

同一个 task ID 可以重复，但每个 `instance_id` 必须唯一。例如：

```yaml
workload:
  max_agent_tasks: 4
  timeout_s: 900
  tool_delay_s: 0.0
  tasks:
    - {instance_id: airline-1-a, task_id: '1', arrival_s: 0.0}
    - {instance_id: airline-2-a, task_id: '2', arrival_s: 2.0}
```

**默认配置与本轮冻结配置不同。** 默认 `configs/experiment.yaml` 保留了原 Agent temperature=0；Qwen3 thinking Pilot 实际使用结果目录中的 `workload.yaml`，其中 temperature=0.6、top_p=0.95、seed=300。复现时使用冻结文件。

可生成可重复的任务到达序列：

```bash
python -m agentserve.arrival --task-ids 1 2 3 --count 20 \
  --rate 0.15 --seed 300 --mode poisson \
  --out configs/generated_arrivals.json
```

将生成的 JSON 列表填入 `workload.tasks`，并在所有 K 条件下使用相同列表。该工具只生成任务到达安排，不生成 LLM prompt。

### 3. 执行单个 K 条件

先激活虚拟环境，并将 `LLAMA_PID` 设置为本轮后端的实际 PID：

```bash
source .venv/bin/activate
export LLAMA_PID=实际的后端PID

./scripts/run_k.sh 1 \
  results/qwen3-baseline-32k-20261103T042745Z/workload.yaml \
  results/K1-new-run
```

`run_k.sh` 会检查后端是否 ready，启动 Gateway 和 Monitor，执行 Driver，并在结束时清理两个辅助进程。**它不会启动或停止 llama-server。** 输出目录必须使用新目录，已有实验日志不会被覆盖。

运行下一个 K 前，重启后端并更新 `LLAMA_PID`，保持配置一致；然后使用新的结果目录运行 K=2、K=4。当前 N=4、S=4，没有运行 K=8。

Driver 会将 Agent 的 `api_base` 设置为：

```text
http://127.0.0.1:8001/task/<instance_id>/v1
```

Gateway 再将请求转发到后端 `/v1/chat/completions`，由此关联任务和多步 LLM 请求。User Simulator 使用独立 API。

### 4. 复现整轮 Pilot

本轮 `run_baseline.py` 包含 tools smoke test、单任务 Pilot、逐 K 后端重启和 GPU 采样。必须复制到新目录执行：

```bash
BASELINE=results/qwen3-baseline-32k-20261103T042745Z
NEW_RUN="results/qwen3-repeat-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$NEW_RUN"
cp "$BASELINE/workload.yaml" "$BASELINE/pilot.yaml" \
   "$BASELINE/run_baseline.py" "$NEW_RUN/"

# 先停止手动启动的后端/Gateway，确保 8080/8001 可用于本轮实验。
python "$NEW_RUN/run_baseline.py"
```

执行前确认模型路径存在、虚拟环境已激活、User Simulator 凭据有效。此脚本自行管理后端生命周期；它是本轮保存的执行产物，包含本机路径。跨机器使用时需要调整路径。

## 数据与分析

```bash
python -m agentserve.analyze --runs \
  results/K1-new-run results/K2-new-run results/K4-new-run \
  --out results/summary.csv --plot
```

| 文件 | 内容 |
|---|---|
| `metadata.json` | K、τ² commit、配置与主机信息 |
| `tasks.jsonl` | 到达、派发、结束、进程状态、实际评分和任务耗时 |
| `requests.jsonl` | 任务/步编号、排队与后端时间、tokens、缓存和 finish reason |
| `tools.jsonl` | 工具名、requestor、调用耗时和额外延迟 |
| `memory.jsonl` | 后端进程 RSS/USS、宿主机可用内存及选定 runtime metrics |
| `*.stdout.log` / `*.stderr.log` | 各 τ² 子进程原始日志 |

τ² 原始结果位置由安装版本和 `TAU2_DATA_DIR` 决定。本机实测为 τ² 仓库的 `data/simulations/`；`tasks.jsonl` 中的 `tau2_result_path` 记录实际路径。本轮扩展汇总脚本另存了 `tau2-results/` 副本。

本轮结果目录还包含：

- `model.json`、`protocol.json`、`backend-command.json`、`python-packages.json`：模型与运行条件。
- `summary.csv`、`extended-summary.csv`、`task-details.csv`：总体和逐任务统计。
- `K*-llama.log`、`K*-gpu.jsonl`：后端日志和额外的 nvidia-smi 采样。
- `source/`：本轮框架源码快照。

### 指标含义

- `scored=true`：取得有效 τ² 数值评分。当前 `success=true` 的判定为 reward ≥ 1；有效但未达标的评分记录为 `success=false`。
- `success=null`：超时、进程错误或没有有效评分，不能混成普通评分失败。
- `task_wall_s`：计划到达至终止，包含任务容量等待、子进程启动、本地推理、工具和外部 User Simulator 等待。
- `sim_duration_s`：τ² 内部模拟时长，不含本框架子进程启动时间。
- `queue_ms` / `backend_ms`：Gateway 排队与放行后的后端 HTTP 耗时。排队已包含在 Task E2E 中，不能再次相加。
- Successful goodput：成功任务数除以从最早计划到达到最后任务结束的时间，换算为 tasks/min。
- `prompt_length_p95_tokens` / `context_growth_median_tokens`：基于 API 报告的 prompt tokens；usage 缺失时不能按 0 解释上下文长度。
- `first_chunk_ms`：首个 HTTP chunk 的到达时间，不保证是首个生成 token。非流式调用无法从该字段得到 TTFT。

## 当前 Pilot 结果与边界

固定 Qwen3-8B Q4_K_M、thinking、S=4、每 slot 32k，使用相同到达安排：

| K | 有效评分 | 成功任务 | E2E 中位数 | Request Queue P95 |
|---|---|---|---|---|
| 1 | 4/4 | 1/4 | 258.3 秒 | 25513.62 毫秒 |
| 2 | 4/4 | 1/4 | 168.3 秒 | 10778.12 毫秒 |
| 4 | 4/4 | 1/4 | 148.7 秒 | 0.93 毫秒 |

三组均没有服务请求错误、任务基础设施错误或输出截断；实际峰值请求并发分别为 1、2、4。设备显存峰值约为 22.77 GiB。

**不能将上述耗时下降全部归因于调度。** 各组 LLM 请求数分别为 45、47、36，工具路径和实际输出工作量也不同。每组只有 4 个样本，Task P95 不具备稳定估计意义；成功率仅 25%，成功任务吞吐容易受单个任务结果影响。

内存数据也有边界：

- 后端可预分配 KV，固定配置下显存峰值相近，不代表每个时刻的活跃上下文需求相同。
- RSS/USS 不等于 GPU 显存或精确 KV 占用。
- `monitor.py` 的 `system_available_bytes` 来自宿主机，不能作为容器剩余内存。
- GPU 采样来自本轮执行脚本，尚未集成到通用 `monitor.py`；采样值是整张设备的使用量。
- 外部 User Simulator 延迟尚未独立采集；工具计时也不等于完整的 Agent 步骤间隔。

## 三领域低负载画像

已完成的主批次见 [三领域画像报告](results/domain-profile-20261103T050752Z/REPORT.md)：每领域 6 个 train 任务；触及 60 步上限的三个 Telecom 样本已以 120 步上限单独补跑，结果为 1 个成功、2 个自然终止但评分失败；原始结果与补跑分开保留。

使用固定 Qwen3 thinking 后端、K=N=1，逐个执行 airline、retail、telecom 的 train 任务。每个领域按预期动作数排名分成三档、各抽取 2 个任务，采样 seed 固定为 300；任务清单在运行前冻结，不依据模型成功率筛选。每个任务前重启后端，消除跨任务 prefix 缓存。

```bash
source .venv/bin/activate
python -m agentserve.profile --out "results/domain-profile-$(date -u +%Y%m%dT%H%M%SZ)"
```

执行前保持 8001/8080 空闲，确认模型路径和外部 API 凭据有效。默认运行 18 个真实任务，产生外部 User Simulator API 用量。

画像新增 `llm_calls.jsonl`，区分 Agent 与 User Simulator 的客户端调用耗时；工具日志记录开始/结束、错误标记和 requestor；`*-resources.jsonl` 记录设备显存、利用率、cgroup 内存和脱敏 slot 指标。工具汇总按 simulation 时间窗排除评测阶段重放，原始记录仍保留。当前包装还为状态重放标记 phase，避免非零延迟影响初始化/评测；旧日志无 phase 时应使用画像分析器重建实际工具统计。`workload.tasks` 中可指定逐任务 `domain`，未指定时沿用全局领域。

运行结束后，重建统计以应用当前分析代码：

```bash
python -m agentserve.profile --out results/你的画像目录 --summarize-only
```

输出包括 `manifest.json`、逐任务原始数据、`profiles.csv` 和 `domain-summary.csv`。动作数分档只是采样依据，不等同于实际上下文或输出长度；六个任务的单次观测不能代表整个领域分布。

## 4/8-slot 共享 KV 校准（已完成）

[实测报告与原始数据](results/slot-calibration-20261103T080145Z/REPORT.md)：相同模型、f16 KV、总池 131072、单请求 cap=32768，固定八个真实三领域任务与 N=8。S4/K4、S8/K4、S8/K8 批次耗时分别为 708、578、478 秒，成功均为 2/8，显存峰值均约 22.86 GiB。24 次执行全部有效评分，无 HTTP 错误、超时或输出截断。真实任务采样确认八路并发。

建议后续主候选采用 S8 unified，扫描 K=1/2/4/8。此次只有单次突发；K8 组输出量也下降，不能认定 K8 最优。历史章节中的 S4/独立 KV 设置仍描述各自原始实验。容量预检中的 512-token 限制仅用于 smoke，未用于真实任务。校准入口为 `python -m agentserve.slot_calibrate --out <已准备的新结果目录>`；冻结输入及准备条件见报告。

## 下一步实验与 Phase 2

**Phase 2 在线任务中文报告草稿**见 [按 token 预算准入的在线评估](docs/phase2-report.zh-CN.md)，汇总开发选参、15 组 held-out 结果和在线压力诊断。

**Phase 2 在线实验方案**见 [FIFO 与 token 预算准入](docs/phase2-plan.zh-CN.md)，包含策略实现、开发集 fixed-K 选择和 held-out 评估协议。

**Phase 1报告初稿与已完成补测：** [中文报告](docs/phase1-report.zh-CN.md) · [汇总指标与可导出图表](results/phase1-report-analysis/metrics.json)。补测168次全部评分；K12/seed302出现12次可恢复HTTP容量错误，固定并发参考建议优先S16/K8，详细限制见报告。

Phase 1定向补测已结束：[实时进度](results/phase1-supplement-20261104T050007Z/STATUS.md) · [补测报告](results/phase1-supplement-20261104T050007Z/REPORT.md)。计划168次执行，包含同分配K4/K8锚点、K8/K12的seed301/302重复，以及N=K=8的工具延迟0/1/5秒专项。

当前哪些数据可写入报告、Phase 1尚缺什么、是否需要另跑大矩阵，见 [Phase 1完成度与精简补实验建议](docs/phase1-readiness.zh-CN.md)。

K>8 的具体分组、N/S/K 控制、资源预检和判读规则见 [高并发实验设计](docs/phase1-high-concurrency-plan.zh-CN.md)；[首轮结果与人工复核](results/high-concurrency-20261103T232051Z/REPORT.md)记录六条件144次执行、138次评分及S16/K16的共享KV容量失败；本轮硬件为Blackwell MIG。

根据已采集数据建议的主配置、分阶段矩阵及采集前验收条件见 [Phase 1 baseline v1 方案](docs/phase1-baseline-plan.zh-CN.md)。该方案尚未执行，到达率需要先校准。

下一轮需要从“链路可运行”推进到“瓶颈可解释”：

1. 检查评分失败的任务，区分模型决策、领域工具和评测要求问题。
2. 扩充任务集合与重复次数，覆盖自然的短/长 prompt、短/长输出和多步任务。
3. 设置低负载、接近饱和和持续排队的到达率，使任务数大于并行上限。
4. 记录上下文增长、thinking 输出长度、活跃上下文、prefix reuse、工具和 User Simulator 等待。
5. 在固定后端条件下重复 K 扫描，随机化运行顺序，结合成功率、实际工作量和长任务表现分析。

Phase 2 应依据实测瓶颈选择机制，并与开发集上调优的最佳 fixed-K 比较。当前尚未实现动态内存感知策略，也没有证据说明必须采用 KV eviction。

主要比较中固定模型、量化、采样、后端 slots、总 context、缓存初始条件、任务列表、到达序列、工具延迟与超时；保留失败日志，不通过截断输出、跳过任务或降低质量换取性能。

## 常见排查

- **连接被拒绝**：先检查 `:8080/v1/models` 和实验运行期间的 `:8001/healthz`。Gateway 随 `run_k.sh` 退出而停止。
- **Gateway 返回 502**：检查 `gateway.log`、`requests.jsonl` 和 `AGENT_UPSTREAM` 指向的后端。
- **纯聊天成功但任务失败**：检查带 `tools` 的真实调用、模型模板、工具参数和 τ² 评分；HTTP 200 不等于任务成功。
- **`finish_reason=length`**：同时检查输出限制和 slot context，尤其是 thinking 输出；不要直接归类为 OOM。
- **缺少 RSS/USS**：确认 `LLAMA_PID` 是当前后端 PID，且没有在后端重启后继续使用旧 PID。
- **更换 τ² 版本后工具日志异常**：核对 `Environment.get_response` 与 ToolCall 的 `requestor` 字段。本框架的延迟包装仅作用于当前任务子进程。

## 上游项目

- [τ²-Bench-Verified](https://github.com/amazon-agi/tau2-bench-verified)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Qwen3-8B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)
