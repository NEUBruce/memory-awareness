import json
from pathlib import Path
from agentserve.profile import select_tasks, summarize_task
from agentserve.common import append_jsonl


def test_profile_selection_is_reproducible_and_uses_train(tmp_path):
    for domain in ['airline','retail','telecom']:
        folder=tmp_path/'tau2'/'domains'/domain
        folder.mkdir(parents=True)
        tasks=[{'id':str(i),'evaluation_criteria':{'actions':[{}]*i}} for i in range(12)]
        (folder/'tasks.json').write_text(json.dumps(tasks))
        (folder/'split_tasks.json').write_text(json.dumps({'train':[str(i) for i in range(9)]}))
    a=select_tasks(tmp_path,['airline','retail','telecom'],6,300)
    assert a==select_tasks(tmp_path,['airline','retail','telecom'],6,300)
    assert len(a)==18 and len({x['instance_id'] for x in a})==18
    for domain in ['airline','retail','telecom']:
        rows=[r for r in a if r['domain']==domain]
        assert all(int(r['task_id'])<9 for r in rows)
        assert len({r['task_id'] for r in rows})==6
        for stratum in ['lower_actions','middle_actions','upper_actions']:
            assert sum(r['selection_stratum']==stratum for r in rows)==2


def test_profile_summary_separates_user_tools_and_client_time(tmp_path):
    folder=tmp_path/'t';folder.mkdir()
    append_jsonl(folder/'tasks.jsonl',{'status':'exited','scored':True,'success':False,
                                      'sim_duration_s':10,'task_wall_s':12})
    append_jsonl(folder/'requests.jsonl',{'step_index':1,'status':'ok','prompt_tokens':100,
                                         'completion_tokens':20,'prompt_ms':500,'predicted_ms':1500,'backend_ms':2100})
    for role in ['assistant','user']:
        append_jsonl(folder/'tools.jsonl',{'requestor':role,'tool_wall_s':1,'tool_error':False,'status':'ok'})
    for role,wall in [('agent',3),('user',4)]:
        append_jsonl(folder/'llm_calls.jsonl',{'caller':role,'status':'ok','wall_s':wall})
    r=summarize_task(tmp_path,{'instance_id':'t','task_id':'1','domain':'telecom'})
    assert r['success'] is False and r['scored'] is True
    assert r['agent_tool_calls']==r['user_tool_calls']==1
    assert r['agent_client_s']==3 and r['user_client_s']==4
    assert r['simulation_unattributed_s']==1
    assert r['prefill_s_reported']==0.5 and r['decode_s_reported']==1.5
    assert r['max_logical_request_context_tokens']==120
    assert r['cached_tokens_total_reported'] is None


def test_profile_excludes_evaluator_tool_replay(tmp_path):
    from datetime import datetime
    folder=tmp_path/'t';folder.mkdir()
    result=tmp_path/'tau-result.json'
    result.write_text(json.dumps({'simulations':[{'task_id':'1','start_time':datetime.fromtimestamp(100).isoformat(),
        'end_time':datetime.fromtimestamp(110).isoformat(),'reward_info':{'reward':1}}]}))
    append_jsonl(folder/'tasks.jsonl',{'status':'exited','scored':True,'success':True,
        'sim_duration_s':10,'task_wall_s':12,'tau2_result_path':str(result)})
    for start in [101,111]:
        append_jsonl(folder/'tools.jsonl',{'requestor':'assistant','started_epoch':start,
            'tool_wall_s':1,'status':'ok','tool_error':False})
    r=summarize_task(tmp_path,{'instance_id':'t','task_id':'1','domain':'airline'})
    assert r['raw_tool_record_count']==2 and r['excluded_tool_records']==1
    assert r['agent_tool_calls']==1 and r['agent_tool_s']==1



def test_step_limit_is_not_a_naturally_completed_trace(tmp_path):
    folder=tmp_path/'t';folder.mkdir()
    append_jsonl(folder/'tasks.jsonl',{'status':'exited','scored':True,'success':False,
        'termination_reason':'max_steps','sim_duration_s':10,'task_wall_s':12})
    row=summarize_task(tmp_path,{'instance_id':'t','task_id':'1','domain':'telecom'})
    assert row['step_limit_reached']
    assert not row['complete_uncensored_trace']
    assert row['outcome_category']=='step_limit_scored_failure'
