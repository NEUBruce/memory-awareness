"""Acceptance against a real tau2 Environment, without model/API calls."""
import json,time,hashlib,os
from pathlib import Path
from loguru import logger
logger.remove()
from tau2.domains.retail.environment import get_environment
from tau2.environment.environment import Environment
from tau2.data_model.message import ToolCall,AssistantMessage
from agentserve.common import read_jsonl
from agentserve.tau2_entry import apply_delay
out=Path(Path('/tmp/agentserve-supplement-path').read_text());folder=out/'delay-acceptance';folder.mkdir()
env=get_environment();call=ToolCall(id='acceptance-tool',name='get_user_details',arguments={'user_id':next(iter(env.tools.db.users))})
original_response=Environment.get_response;original_state=Environment.set_state
baseline=env.get_response(call)
assert not baseline.error
statuses=[]
for delay in [1,5]:
 Environment.get_response=original_response;Environment.set_state=original_state
 log=folder/f'delay{delay}.jsonl'
 os.environ.update(TAU2_TOOL_DELAY_S=str(delay),TAU2_TOOL_LOG=str(log),TAU2_TOOL_INSTANCE='local-tool-acceptance',TAU2_DOMAIN='retail')
 apply_delay();start=time.perf_counter();response=env.get_response(call);execution_s=time.perf_counter()-start
 assert response.content==baseline.content and response.error==baseline.error
 history=[AssistantMessage(role='assistant',tool_calls=[call]),response]
 start=time.perf_counter();env.set_state(None,None,history);replay_s=time.perf_counter()-start
 rows=read_jsonl(log);assert len(rows)==2
 assert rows[0]['phase']=='execution'and rows[0]['controlled_delay_s']==delay and rows[0]['tool_wall_s']>=delay
 assert rows[1]['phase']=='state_replay'and rows[1]['controlled_delay_s']==0
 assert execution_s>=delay and replay_s<delay
 statuses.append({'delay_s':delay,'execution_wall_s':execution_s,'replay_wall_s':replay_s,'response_unchanged':True,'no_tool_error':True,'response_content_sha256':hashlib.sha256(response.content.encode()).hexdigest(),'phase_records':len(rows)})
Environment.get_response=original_response;Environment.set_state=original_state
(folder/'status.json').write_text(json.dumps({'passed':True,'real_tau2_tool':'retail.get_user_details','model_api_calls':0,'checks':statuses},indent=2));print('Real tool delay/replay acceptance passed',json.dumps(statuses),flush=True)
