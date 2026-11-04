import json
from agentserve.analyze import summarize, percentile


def test_summary_unobserved_memory_is_null(tmp_path):
    (tmp_path / "tasks.jsonl").write_text(json.dumps({
        "status": "exited", "scored": True, "success": True,
        "task_wall_s": 3, "sim_duration_s": 2, "arrival_epoch": 100,
        "finished_epoch": 103}) + "\n")
    (tmp_path / "memory.jsonl").write_text('{"epoch": 101, "system_available_bytes": 10000}\n')
    row = summarize(tmp_path)
    assert row["peak_process_rss_gib"] is None
    assert row["successful_goodput_per_min"] == 20.0
    assert row["success_rate_all_submitted"] == 1
    assert row["task_e2e_p50_s"] == 3
    assert row["successful_e2e_p95_s"] == 3


def test_percentile_empty_is_null():
    assert percentile([], 95) is None


def test_percentile_single_sample_and_endpoints():
    assert percentile([65.5], 50) == 65.5
    assert percentile([65.5], 95) == 65.5
    assert percentile([1, 3], 0) == 1
    assert percentile([1, 3], 100) == 3
    assert percentile([1, 3], 50) == 2


def test_summary_excludes_tagged_evaluator_replay(tmp_path):
    (tmp_path/'tools.jsonl').write_text('\n'.join(json.dumps(x) for x in [
        {'phase':'execution','tool_wall_s':1},
        {'phase':'state_replay','tool_wall_s':10}])+'\n')
    row=summarize(tmp_path)
    assert row['tool_call_count']==1
    assert row['tool_records_excluded_replay']==1
    assert row['tool_count_scope']=='phase_filtered'
    assert row['tool_wall_p95_s']==1
