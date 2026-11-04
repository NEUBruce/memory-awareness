"""Live status and reproducible post-run reports for the Phase 1 supplement."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil

from .common import read_jsonl


def load_rows(path):
    return read_jsonl(path) if path.exists() else []


def idle_fraction(samples, start, end):
    """Time-weighted backend-empty proxy, clipped to the declared observation window."""
    weighted = covered = 0.0
    for a,b in zip(samples,samples[1:]):
        dt=max(0,min(b['epoch'],end)-max(a['epoch'],start))
        covered+=dt
        if not any(s.get('is_processing') for s in a.get('slots',[])):
            weighted+=dt
    return weighted/covered if covered else None


def inspect(out):
    protocol=json.loads((out/'protocol.json').read_text())
    state=json.loads((out/'runner-state.json').read_text()) if (out/'runner-state.json').exists() else {'status':'not_started','completed_jobs':[]}
    identity=json.loads((out/'orchestrator.json').read_text())
    try:
        process=psutil.Process(identity['pid'])
        alive=process.status()!=psutil.STATUS_ZOMBIE and abs(process.create_time()-identity['create_time'])<.1
    except psutil.Error:alive=False
    rows=[];live=None
    for job in protocol['jobs']:
        folder=out/job['name']
        complete=load_rows(folder/'conditions.jsonl')
        complete_names={r['run'] for r in complete}
        for r in complete:
            d=folder/r['run'];requests=load_rows(d/'requests.jsonl');tasks=load_rows(d/'tasks.jsonl');tools=load_rows(d/'tools.jsonl')
            r=dict(r,job=job['name'],family='tools'if job['N']==8 else'anchor'if job['name'].startswith('anchor')else'repeat')
            execution=[t for t in tools if t.get('phase')=='execution' and t.get('requestor')in ['assistant','agent']]
            replay=[t for t in tools if t.get('phase')=='state_replay']
            r['agent_execution_tools']=len(execution)
            r['injected_tool_s_sum']=sum(t.get('controlled_delay_s')or 0 for t in execution)
            r['delay_mismatch_count']=sum(t.get('controlled_delay_s')!=job['delay_s'] or t.get('tool_wall_s',0)+.002<job['delay_s'] for t in execution)
            r['delayed_replay_count']=sum(bool(t.get('controlled_delay_s'))for t in replay)
            res=load_rows(folder/(r['run']+'-resources.jsonl'))
            start=min((a['received_epoch']for a in requests),default=None)
            end=max((t['finished_epoch']for t in tasks),default=None)
            r['backend_empty_fraction_agent_to_task_end']=idle_fraction(res,start,end) if start is not None and end is not None else None
            r['timed_out_tasks']=sum(t['status']=='timeout'for t in tasks)
            rows.append(r)
        if state.get('active_job')==job['name']:
            for d in sorted(folder.glob('S*K*')):
                if not d.is_dir()or d.name in complete_names:continue
                tasks=load_rows(d/'tasks.jsonl');requests=load_rows(d/'requests.jsonl');workers=load_rows(folder/(d.name+'-workers.jsonl'));res=load_rows(folder/(d.name+'-resources.jsonl'))
                last=workers[-1]if workers else{}
                live={'job':job['name'],'condition':d.name,'seed':job['seed'],'N':job['N'],'delay_s':job['delay_s'],'tasks_recorded':len(tasks),'requests_finished':len(requests),'request_errors':sum(r.get('status')!='ok'for r in requests),'gateway':last.get('gateway'),'workers':last.get('worker_count'),'busy':sum(bool(s.get('is_processing'))for s in res[-1].get('slots',[]))if res else None,'elapsed_sample_s':round(res[-1]['epoch']-res[0]['epoch'])if res else None,'worker_uss_gib':(last.get('worker_uss_sum_bytes')or 0)/2**30}
    status={'updated_utc':datetime.now(timezone.utc).isoformat(),'job_alive':alive,'runner':state,'planned_task_executions':protocol['planned_task_executions'],'completed_conditions':len(rows),'scored_tasks_completed_conditions':sum(r['scored_tasks']for r in rows),'task_executions_completed_conditions':sum(r['num_tasks']for r in rows),'live':live}
    return status,rows


def write_report(out,status,rows,plots=True):
    (out/'status.json').write_text(json.dumps(status,indent=2))
    (out/'summary.json').write_text(json.dumps(rows,indent=2))
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with(out/'summary.csv').open('w',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    live=status['live']
    lines=['# Phase 1 补测状态','',f"更新 UTC：{status['updated_utc']}",'',f"状态：{status['runner']['status']}；作业运行中：{status['job_alive']}。计划168次任务执行，9个条件。",'',f"完整结束条件：{len(rows)}/9；这些条件已记录任务{status['task_executions_completed_conditions']}次、有效评分{status['scored_tasks_completed_conditions']}次。"]
    if live:lines+=['',f"当前：{live['job']} / {live['condition']}，seed={live['seed']}，N={live['N']}，额外工具延迟={live['delay_s']}秒；任务已记录{live['tasks_recorded']}，请求已返回{live['requests_finished']}，请求错误{live['request_errors']}；Gateway={live['gateway']}，busy={live['busy']}，存活worker={live['workers']}。"]
    if not status['job_alive']and status['runner']['status']not in ['completed','not_started']:
        lines+=['','作业已停止，不能把缺失条件当作成功；查看console.log和runner-state.json。']
    lines+=['','[报告与派生数据](REPORT.md)；原始结果按job分目录保留。']
    (out/'STATUS.md').write_text('\n'.join(lines)+'\n')
    lines=['# Phase 1 定向补测','',f"执行状态：{status['runner']['status']}；完整结束条件{len(rows)}/9。任务评分/质量与执行结束分开统计。",'', '## 协议与环境','', '- Qwen3-8B Q4_K_M / thinking、f16 unified，总池131072、单请求cap32768；S16。模型SHA与服务器/CPU/CUDA库哈希均核对，与上一轮一致。','- GPU/CPU型号和MIG profile与上一轮相同，但GPU/MIG UUID变化，视为新的allocation block。新增K8/seed300锚点，与K4在当前分配上比较；因此144次计划扩为168次。','- 原24任务和N24用于K4/K8锚点及K8/K12的seed301/302配对。工具专项是预先冻结的8任务、N=K=8、seed300、delay0/5/1三组，不能用N24的delay0替代对照。','- 所有真实任务max_steps120、子进程保护超时3600秒、arrival_s=0；不缩短输出。超时不含等待N容量，保留所有提交任务分母。','- 真实工具只读验收证明1/5秒延迟、返回内容不变、state_replay不延迟；容量smoke输出cap不应用于真实任务。','', '## 新增条件结果','','| job | K | seed | N | delay(s) | 任务/评分/成功 | 批次(min) | 输出tokens | 请求错误 | timeout | length |','|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['job']} | {r['K']} | {r['seed']} | {r['N']} | {r['tool_delay_s']} | {r['num_tasks']}/{r['scored_tasks']}/{r['successful_tasks']} | {r['observed_span_s']/60:.2f} | {r['output_tokens_total']} | {r['request_errors']} | {r['timed_out_tasks']} | {r['truncated_requests']} |")
    ref=out.parent/'high-concurrency-20261103T232051Z'
    prior=[dict(r,source='prior-allocation-seed300')for r in json.loads((ref/'extended-summary.json').read_text())if r['run']in ['S16K8','S16K12']]
    repeated=prior+[r for r in rows if r['family']=='repeat']
    (out/'paired-repeat-rows.json').write_text(json.dumps(repeated,indent=2))
    lines+=['','## K8/K12 配对重复','', '使用旧分配的seed300配对和新分配的seed301/302配对；当前额外K8/seed300仅作K4锚点，不重复计入主重复样本。每个seed内匹配，跨allocation的绝对耗时变化另作限制说明。','', '| seed | K8成功 | K12成功 | K8耗时(min) | K12耗时(min) | K12输出量相对K8 |','|---|---:|---:|---:|---:|---:|']
    for seed in [300,301,302]:
        pair={r['K']:r for r in repeated if r['seed']==seed}
        if 8 in pair and 12 in pair:
            a,b=pair[8],pair[12]
            lines.append(f"| {seed} | {a['successful_tasks']}/24 | {b['successful_tasks']}/24 | {a['observed_span_s']/60:.2f} | {b['observed_span_s']/60:.2f} | {100*(b['output_tokens_total']/a['output_tokens_total']-1):+.1f}% |")
    lines+=['','不把同一任务的LLM步骤当独立任务样本；P95为每组描述值。选K需结合成功goodput、实际输出/步骤、失败、长任务和重复间波动，不仅看批次时长。','', '## 工具延迟验收及idle','', '| delay(s) | Agent工具数 | 注入秒数之和 | 配置/时长不匹配 | 被延迟的replay | backend空闲比例 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['family']!='tools':continue
        frac=r['backend_empty_fraction_agent_to_task_end']
        empty=f'{100*frac:.1f}%'if frac is not None else'NA'
        lines.append(f"| {r['tool_delay_s']} | {r['agent_execution_tools']} | {r['injected_tool_s_sum']:.1f} | {r['delay_mismatch_count']} | {r['delayed_replay_count']} | {empty} |")
    lines+=['','注入秒数为并发工具调用的时间和，不等于E2E额外墙钟。backend空闲比例以首个Agent请求到最后任务结束为窗、对无busy slot样本作时间加权；包含User/工具/评测等待，不等于设备利用率。零工具调用不构成延迟专项验收。','', '## 复现与数据','', '- protocol.json / manifest.json / tool-manifest.json：运行前冻结的条件与任务；environment.json / compatibility-build.json / model-verified.json：环境与哈希。','- 每job的workload.yaml、protocol.json、实际后端/launcher命令、请求/任务/工具/LLM/runtime/资源日志及tau2-results/评分副本。','- summary.json/csv：完整结束条件的派生结果；paired-repeat-rows.json明确哪些旧数据被复用。','- delay-acceptance/：真实tau2工具与状态重放的验收，不调用模型API。runner-warmup-*：当前分配的资源初始化预检。','- source/agentserve/：执行时源码快照。运行报告入口：python -m agentserve.supplement_report --out <目录>；加--watch可定期更新状态。','- 临时模型/兼容库不属于永久交付；其固定源、SHA与构建参数保留。']
    if rows:lines+=['','![补测概览](overview.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if plots and rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels=[f"{r['job']}\nK{r['K']}"for r in rows]
        fig,axes=plt.subplots(2,1,figsize=(13,8))
        axes[0].bar(labels,[r['observed_span_s']/60 for r in rows]);axes[0].set_ylabel('Batch wall time (min)')
        axes[1].bar(labels,[r['successful_goodput_per_min']for r in rows]);axes[1].set_ylabel('Successful tasks / min')
        for ax in axes:ax.tick_params(axis='x',rotation=25)
        fig.suptitle('Phase 1 supplement: compare only matched workload/N/seed blocks')
        fig.tight_layout();fig.savefig(out/'overview.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args();out=Path(args.out).resolve();previous=None
    while True:
        try:
            status,rows=inspect(out)
            signature=(len(rows),status['runner']['status'])
            write_report(out,status,rows,plots=signature!=previous)
            previous=signature
            if not args.watch or not status['job_alive'] or status['runner']['status']in ['completed','failed']:
                break
        except Exception as exc:
            with(out/'report-errors.log').open('a')as f:f.write(datetime.now(timezone.utc).isoformat()+' '+type(exc).__name__+': '+str(exc)+'\n')
            if not args.watch:raise
        time.sleep(15)


if __name__=='__main__':main()
