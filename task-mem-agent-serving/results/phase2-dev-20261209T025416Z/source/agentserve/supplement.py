"""Execute a prepared Phase 1 supplement protocol without overwriting earlier results."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .capacity_probe import probe
from .common import read_jsonl


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out).resolve()
    protocol=json.loads((out/'protocol.json').read_text())
    if (out/'runner-state.json').exists():
        raise FileExistsError('Supplement already started; preserve evidence and use a new protocol directory')
    if not json.loads((out/'delay-acceptance/status.json').read_text())['passed']:
        raise RuntimeError('Real tool execution/replay acceptance required')
    if not json.loads((out/'runner-warmup-N24/status.json').read_text())['passed']:
        raise RuntimeError('N24 initialization resource check required')
    os.environ['LD_LIBRARY_PATH']='/tmp/agentserve-llama-compatible/bin'+os.pathsep+os.environ.get('LD_LIBRARY_PATH','')
    state={'status':'preflight','started_epoch':time.time(),'completed_jobs':[]}
    def save():
        temporary=out/'runner-state.tmp';temporary.write_text(json.dumps(state,indent=2));temporary.replace(out/'runner-state.json')
    save()
    try:
        pre=out/'capacity-S16'
        probe(pre,16,out/'backend-command.json')
        for job in protocol['jobs']:
            state.update(status='running',active_job=job['name']);save()
            folder=out/job['name'];folder.mkdir()
            manifest=out/job['manifest']
            shutil.copy2(manifest,folder/'manifest.json')
            shutil.copy2(out/job['selection'],folder/'selection.json')
            shutil.copy2(pre/'preflight-status.json',folder/'preflight-status.json')
            command=[sys.executable,'-u','-m','agentserve.slot_calibrate','--out',str(folder),
                     '--backend-command',str(out/'backend-command.json'),'--conditions',job['conditions'],
                     '--n',str(job['N']),'--seed',str(job['seed']),'--timeout','3600','--tool-delay',str(job['delay_s'])]
            (folder/'launcher-command.json').write_text(json.dumps(command,indent=2))
            print('Starting',job['name'],flush=True)
            with (folder/'console.log').open('w')as log:
                rc=subprocess.call(command,stdout=log,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError('Condition runner failed: '+job['name'])
            rows=read_jsonl(folder/'conditions.jsonl')
            if len(rows)!=len(job['conditions'].split(',')):
                raise RuntimeError('Missing condition summary: '+job['name'])
            expected=len(json.loads(manifest.read_text()))
            for r in rows:
                if r['num_tasks']!=expected or r['N']!=job['N']or r['seed']!=job['seed']or r['tool_delay_s']!=job['delay_s']:
                    raise RuntimeError('Condition metadata/count mismatch')
                delta=json.loads((folder/(r['run']+'-resource-events.json')).read_text())['delta']['memory.events']
                if delta['oom']or delta['oom_kill']:
                    raise RuntimeError('OOM observed; preserve condition and stop before further jobs')
            state['completed_jobs'].append(job['name']);save()
            print('Completed',job['name'],flush=True)
        state.update(status='completed',active_job=None,finished_epoch=time.time());save()
        (out/'completed.json').write_text(json.dumps({'epoch':time.time(),'task_executions_planned':protocol['planned_task_executions'],'note':'All scheduled conditions executed; scored/successful counts are separate.'},indent=2))
    except BaseException as exc:
        state.update(status='failed',error_type=type(exc).__name__,finished_epoch=time.time());save()
        raise


if __name__=='__main__':main()
