# Phase 1 定向补测

执行状态：completed；完整结束条件9/9。任务评分/质量与执行结束分开统计。

## 协议与环境

- Qwen3-8B Q4_K_M / thinking、f16 unified，总池131072、单请求cap32768；S16。模型SHA与服务器/CPU/CUDA库哈希均核对，与上一轮一致。
- GPU/CPU型号和MIG profile与上一轮相同，但GPU/MIG UUID变化，视为新的allocation block。新增K8/seed300锚点，与K4在当前分配上比较；因此144次计划扩为168次。
- 原24任务和N24用于K4/K8锚点及K8/K12的seed301/302配对。工具专项是预先冻结的8任务、N=K=8、seed300、delay0/5/1三组，不能用N24的delay0替代对照。
- 所有真实任务max_steps120、子进程保护超时3600秒、arrival_s=0；不缩短输出。超时不含等待N容量，保留所有提交任务分母。
- 真实工具只读验收证明1/5秒延迟、返回内容不变、state_replay不延迟；容量smoke输出cap不应用于真实任务。

## 新增条件结果

| job | K | seed | N | delay(s) | 任务/评分/成功 | 批次(min) | 输出tokens | 请求错误 | timeout | length |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| anchor-seed300 | 4 | 300 | 24 | 0.0 | 24/24/7 | 38.77 | 267555 | 0 | 0 | 1 |
| anchor-seed300 | 8 | 300 | 24 | 0.0 | 24/24/10 | 36.40 | 281223 | 0 | 0 | 0 |
| repeat-seed301 | 8 | 301 | 24 | 0.0 | 24/24/8 | 32.91 | 252216 | 0 | 0 | 1 |
| repeat-seed301 | 12 | 301 | 24 | 0.0 | 24/24/8 | 29.45 | 243949 | 0 | 0 | 0 |
| repeat-seed302 | 8 | 302 | 24 | 0.0 | 24/24/9 | 33.77 | 260962 | 0 | 0 | 1 |
| repeat-seed302 | 12 | 302 | 24 | 0.0 | 24/24/12 | 49.63 | 332921 | 12 | 0 | 1 |
| tools-delay0 | 8 | 300 | 8 | 0.0 | 8/8/5 | 8.66 | 66531 | 0 | 0 | 0 |
| tools-delay5 | 8 | 300 | 8 | 5.0 | 8/8/7 | 14.42 | 73160 | 0 | 0 | 0 |
| tools-delay1 | 8 | 300 | 8 | 1.0 | 8/8/5 | 8.33 | 56474 | 0 | 0 | 0 |

## K8/K12 配对重复

使用旧分配的seed300配对和新分配的seed301/302配对；当前额外K8/seed300仅作K4锚点，不重复计入主重复样本。每个seed内匹配，跨allocation的绝对耗时变化另作限制说明。

| seed | K8成功 | K12成功 | K8耗时(min) | K12耗时(min) | K12输出量相对K8 |
|---|---:|---:|---:|---:|---:|
| 300 | 11/24 | 10/24 | 42.82 | 38.76 | -12.1% |
| 301 | 8/24 | 8/24 | 32.91 | 29.45 | -3.3% |
| 302 | 9/24 | 12/24 | 33.77 | 49.63 | +27.6% |

不把同一任务的LLM步骤当独立任务样本；P95为每组描述值。选K需结合成功goodput、实际输出/步骤、失败、长任务和重复间波动，不仅看批次时长。

## 工具延迟验收及idle

| delay(s) | Agent工具数 | 注入秒数之和 | 配置/时长不匹配 | 被延迟的replay | backend空闲比例 |
|---|---:|---:|---:|---:|---:|
| 0.0 | 71 | 0.0 | 0 | 0 | 1.8% |
| 5.0 | 75 | 375.0 | 0 | 0 | 15.1% |
| 1.0 | 66 | 66.0 | 0 | 0 | 3.2% |

注入秒数为并发工具调用的时间和，不等于E2E额外墙钟。backend空闲比例以首个Agent请求到最后任务结束为窗、对无busy slot样本作时间加权；包含User/工具/评测等待，不等于设备利用率。零工具调用不构成延迟专项验收。

## 复现与数据

- protocol.json / manifest.json / tool-manifest.json：运行前冻结的条件与任务；environment.json / compatibility-build.json / model-verified.json：环境与哈希。
- 每job的workload.yaml、protocol.json、实际后端/launcher命令、请求/任务/工具/LLM/runtime/资源日志及tau2-results/评分副本。
- summary.json/csv：完整结束条件的派生结果；paired-repeat-rows.json明确哪些旧数据被复用。
- delay-acceptance/：真实tau2工具与状态重放的验收，不调用模型API。runner-warmup-*：当前分配的资源初始化预检。
- source/agentserve/：执行时源码快照。运行报告入口：python -m agentserve.supplement_report --out <目录>；加--watch可定期更新状态。
- 临时模型/兼容库不属于永久交付；其固定源、SHA与构建参数保留。

![补测概览](overview.png)
