from types import SimpleNamespace
import pytest
from agentserve.common import read_jsonl
from agentserve.instrumentation import wrap_completion, wrap_tool_response


def test_completion_preserves_response_and_separates_caller(tmp_path):
    response = SimpleNamespace(usage={'prompt_tokens': 10, 'completion_tokens': 4}, choices=[{
        'finish_reason': 'stop', 'message': {'reasoning_content': 'private thoughts'}}])
    log = tmp_path/'llm.jsonl'
    call = wrap_completion(lambda **kw: response, log_path=log, instance_id='t1', domain='retail',
                           agent_model='local', user_model='external')
    assert call(model='external', api_key='secret', messages=[{'content':'private prompt'}]) is response
    row = read_jsonl(log)[0]
    assert row['caller']=='user' and row['prompt_tokens']==10 and row['reasoning_chars']==16
    assert row['wall_s']>=0 and row['finished_epoch']>=row['started_epoch']
    assert 'secret' not in log.read_text() and 'private' not in log.read_text()


def test_completion_failure_is_logged_and_raised(tmp_path):
    def fail(**kw):
        raise ConnectionError('sensitive detail')
    log=tmp_path/'llm.jsonl'
    call=wrap_completion(fail,log_path=log,instance_id='t',domain='airline',agent_model='a',user_model='u')
    with pytest.raises(ConnectionError):call(model='a')
    row=read_jsonl(log)[0]
    assert row['status']=='error' and row['error_type']=='ConnectionError'
    assert 'sensitive' not in log.read_text()


def test_tool_delay_only_affects_agent_and_preserves_tool_error(tmp_path,monkeypatch):
    sleeps=[]
    monkeypatch.setattr('agentserve.instrumentation.time.sleep',sleeps.append)
    response=SimpleNamespace(error=True)
    log=tmp_path/'tools.jsonl'
    call=wrap_tool_response(lambda self,msg:response,log_path=log,instance_id='t',domain='telecom',delay_s=2)
    for role in ['user','assistant']:
        assert call(None,SimpleNamespace(requestor=role,name='test',id='call')) is response
    assert sleeps==[2]
    rows=read_jsonl(log)
    assert [r['controlled_delay_s'] for r in rows]==[0,2]
    assert all(r['tool_error'] and r['status']=='ok' for r in rows)


def test_tool_exception_is_not_swallowed(tmp_path):
    def fail(self,msg):raise ValueError('bad tool')
    log=tmp_path/'tools.jsonl'
    call=wrap_tool_response(fail,log_path=log,instance_id='t',domain='telecom',delay_s=0)
    with pytest.raises(ValueError):call(None,SimpleNamespace(requestor='user',name='test'))
    assert read_jsonl(log)[0]['error_type']=='ValueError'


def test_replay_does_not_receive_controlled_tool_delay(tmp_path,monkeypatch):
    from agentserve.instrumentation import wrap_state_replay
    sleeps=[]
    monkeypatch.setattr('agentserve.instrumentation.time.sleep',sleeps.append)
    env=SimpleNamespace()
    log=tmp_path/'tools.jsonl'
    message=SimpleNamespace(requestor='assistant',name='test')
    call=wrap_tool_response(lambda self,msg:SimpleNamespace(error=False),log_path=log,
                           instance_id='t',domain='airline',delay_s=3)
    replay=wrap_state_replay(lambda self:call(self,message))
    replay(env)
    call(env,message)
    assert sleeps==[3]
    rows=read_jsonl(log)
    assert [r['phase'] for r in rows]==['state_replay','execution']
    assert [r['controlled_delay_s'] for r in rows]==[0,3]
    assert not hasattr(env,'_agentserve_replaying')


def test_replay_marker_restored_after_exception():
    from agentserve.instrumentation import wrap_state_replay
    env=SimpleNamespace(_agentserve_replaying=False)
    def fail(self):
        assert self._agentserve_replaying
        raise RuntimeError('replay failed')
    with pytest.raises(RuntimeError):wrap_state_replay(fail)(env)
    assert env._agentserve_replaying is False
