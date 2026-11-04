"""Report-only background supervision of the already authorized experiment."""
import json,subprocess,sys,time,psutil
from pathlib import Path
from datetime import datetime,timezone
root=Path.cwd();python=str(root/'.venv/bin/python');out=Path(Path('/tmp/agentserve-high-path').read_text());previous=None
while True:
 try:
  result=subprocess.run([python,'/tmp/agentserve_high_status.py'],capture_output=True,text=True,timeout=25)
  result.check_returncode();state=json.loads(result.stdout)
  state['updated_utc']=datetime.now(timezone.utc).isoformat()
  pid=int((out/'orchestrator-pid').read_text())
  try:alive=psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE
  except psutil.Error:alive=False
  state['job_alive']=alive
  (out/'status.json').write_text(json.dumps(state,indent=2))
  lines=['# 高并发实验执行状态','',f"更新 UTC：{state['updated_utc']}",'',f"全部完成：{state['completed']}；作业运行中：{alive}",'', '本轮为 Blackwell MIG 1g.24gb；不与 A30 的历史墙钟性能直接比较。','']
  completed=[]
  for stage in ['A-S8','B-S16']:
   if stage not in state:continue
   for row in state[stage]['completed']:
    completed.append(row['run']);lines.append(f"- 已完成 {row['run']}: {row['tasks']}次任务，{row['scored']}次有效评分，成功{row['success']}，批次{row['span_s']}秒，请求错误{row['errors']}。")
   if 'running'in state[stage]:
    r=state[stage]['running'];lines.append(f"- 运行中 {r['condition']}: 已记录任务{r['task_rows']}/24，请求{r['request_rows']}，请求错误{r['request_errors']}，Gateway={r['gateway']}，busy={r['busy']}，存活worker={r['workers']}。")
  lines+=['','[数据、图表与分析报告](REPORT.md)','', '全部日志与失败记录保留；原始条件输出不会被覆盖。']
  if not alive and not state['completed']:lines+=['','作业已停止且未完成全矩阵；请查看 console.log、各阶段 console.log 和容量预检。不能把缺失条件视为通过。']
  (out/'STATUS.md').write_text('\n'.join(lines)+'\n')
  key=(tuple(sorted(completed)),state['completed'],alive)
  if key!=previous:
   with (out/'report-build.log').open('a')as log:
    subprocess.run([python,str(out/'build_report.py'),str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
   previous=key
  if not alive or state['completed']:
   env=json.loads((out/'environment.json').read_text());env['memory_events_final']=Path('/sys/fs/cgroup/memory.events').read_text();env['finished_or_stopped_utc']=state['updated_utc'];(out/'environment.json').write_text(json.dumps(env,indent=2));break
 except Exception as e:
  with(out/'watch-errors.log').open('a')as log:log.write(datetime.now(timezone.utc).isoformat()+' '+type(e).__name__+': '+str(e)+'\n')
 time.sleep(15)
