import json
import hashlib
from pathlib import Path
import pytest
from agentserve.driver import parse_tau_result, build_tau_command, validate_config
from agentserve.arrival import generate


def test_tau_result_parser(tmp_path):
    p = tmp_path / "result.json"
    p.write_text(json.dumps({"simulations": [
        {"task_id": "5", "duration": 4.5, "reward_info": {"reward": 0},
         "termination_reason": "agent_stop", "messages": ["hello"]}]}))
    d = parse_tau_result(p, "5")
    assert d["scored"] and d["success"] is False and d["sim_duration_s"] == 4.5
    assert parse_tau_result(p, "missing")["success"] is None


def test_build_command_has_task_tag():
    cfg = {"tau2": {"domain": "airline"}, "gateway": {"base_url": "http://127.0.0.1:8001"}}
    cmd = build_tau_command(cfg, "1", "airline-1", "foo")
    assert "--task-ids" in cmd and "1" in cmd
    assert "http://127.0.0.1:8001/task/airline-1/v1" in " ".join(cmd)
    assert "--max-concurrency" in cmd


def test_arrival_is_repeatable():
    assert generate(["1", "2"], 8, rate=0.5, seed=300) == generate(["1", "2"], 8, rate=0.5, seed=300)


def test_result_folder_can_have_monitor_files(tmp_path):
    # The run_k.sh helper launches monitor and gateway before the driver.
    (tmp_path / "gateway.log").write_text("")
    (tmp_path / "memory.jsonl").write_text("{}\n")
    assert not (tmp_path / "metadata.json").exists()


@pytest.mark.asyncio
async def test_run_experiment_records_scored_task(tmp_path, monkeypatch):
    import sys
    import agentserve.driver as driver

    root = tmp_path / 'tau2'
    (root / 'src' / 'tau2').mkdir(parents=True)
    data = root / 'data'
    monkeypatch.setenv('TAU2_DATA_DIR', str(data))
    out = tmp_path / 'pilot'
    run_id = 'pilot-' + hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:12]
    result = data / 'tau2' / 'simulations' / f'cae291a_{run_id}_task-1.json'
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({'simulations': [
        {'task_id': '1', 'duration': 1.5, 'reward_info': {'reward': 1}}
    ]}))
    def command(task_cfg, *args):
        assert task_cfg['tau2']['domain'] == 'retail'
        return [sys.executable, '-c', 'import os; assert os.environ["TAU2_DOMAIN"] == "retail"']
    monkeypatch.setattr(driver, 'build_tau_command', command)
    cfg = {
        'tau2': {'root': str(root), 'domain': 'airline'},
        'gateway': {'base_url': 'http://127.0.0.1:8001'},
        'workload': {'tasks': [{'task_id': '1', 'instance_id': 'task-1', 'domain': 'retail', 'arrival_s': 0}]},
    }
    records = await driver.run_experiment(cfg, k=1, out_dir=out)
    assert records[0]['domain'] == 'retail'
    assert records[0]['status'] == 'exited'
    assert records[0]['scored'] is True
    assert records[0]['success'] is True
    assert json.loads((out / 'tasks.jsonl').read_text())['tau2_result_path'] == str(result)
