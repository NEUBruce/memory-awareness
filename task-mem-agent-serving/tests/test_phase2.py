import asyncio
import json

import httpx
import pytest

from agentserve.admission import BudgetUnavailable, TokenBudgetAdmission, TokenEstimate
from agentserve.common import read_jsonl
from agentserve.gateway import create_app
from agentserve.phase2 import DOMAINS, manifest, rank_policies, rejected_model_outputs, validate_smoke


async def weight(tokens):
    return TokenEstimate(tokens, 1, tokens, "test")


@pytest.mark.asyncio
async def test_token_budget_preserves_fifo_when_estimates_complete_out_of_order():
    gate = TokenBudgetAdmission(limit=3, budget=10)
    first = await gate.acquire(lambda: weight(7))
    ready = asyncio.Event()

    async def estimate_head():
        await ready.wait()
        return await weight(5)

    head = asyncio.create_task(gate.acquire(estimate_head))
    tail = asyncio.create_task(gate.acquire(lambda: weight(2)))
    await asyncio.sleep(0)
    assert gate.snapshot()["head_blocked_by"] == "estimate"
    ready.set()
    await asyncio.sleep(0)
    assert gate.snapshot()["head_blocked_by"] == "token_budget"
    assert not head.done() and not tail.done()

    gate.release(first)
    second, third = await asyncio.gather(head, tail)
    assert second.reserved_at_grant == 5
    assert third.reserved_at_grant == 7
    assert second.budget_wait_s > 0
    gate.release(second)
    gate.release(third)
    assert gate.snapshot()["reserved_tokens"] == 0


@pytest.mark.asyncio
async def test_budget_cancellation_exclusive_and_suspend():
    gate = TokenBudgetAdmission(limit=3, budget=10)
    first = await gate.acquire(lambda: weight(5))
    cancelled = asyncio.create_task(gate.acquire(lambda: weight(6)))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    oversized = asyncio.create_task(gate.acquire(lambda: weight(11)))
    tail = asyncio.create_task(gate.acquire(lambda: weight(1)))
    await asyncio.sleep(0)
    assert not oversized.done()
    gate.release(first)
    exclusive = await oversized
    assert exclusive.exclusive
    assert gate.snapshot()["active"] == 1
    assert not tail.done()
    gate.suspend()
    with pytest.raises(BudgetUnavailable):
        await tail
    assert gate.snapshot()["reserved_tokens"] == 11
    with pytest.raises(BudgetUnavailable):
        await gate.acquire(lambda: weight(1))


@pytest.mark.asyncio
async def test_gateway_counts_tokens_without_changing_forwarded_body(tmp_path):
    payload = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 7}
    calls = []

    def backend(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "rendered"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(200, json={"usage": {"prompt_tokens": 3, "completion_tokens": 7}})

    log = tmp_path / "requests.jsonl"
    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(upstream="http://backend", request_log=str(log), client=upstream,
                         limit=3, token_budget=10, generation_tokens=4)
        app.state.http = upstream
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            resp = await client.post("/task/example/v1/chat/completions", json=payload)
            assert resp.status_code == 200
        assert app.state.admission.snapshot()["reserved_tokens"] == 0
    assert calls == [
        ("/apply-template", payload),
        ("/tokenize", {"content": "rendered", "add_special": True, "parse_special": True}),
        ("/v1/chat/completions", payload),
    ]
    row, = read_jsonl(log)
    assert row["request_reserved_tokens"] == 7
    assert row["completion_tokens"] == 7


@pytest.mark.asyncio
async def test_gateway_retains_budget_on_ambiguous_read_timeout(tmp_path):
    def backend(request):
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "rendered"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        raise httpx.ReadTimeout("unknown state", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(upstream="http://backend", request_log=str(tmp_path / "requests.jsonl"),
                         client=upstream, token_budget=10, generation_tokens=4)
        app.state.http = upstream
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            assert (await client.post("/v1/chat/completions", json={})).status_code == 502
            state = (await client.get("/scheduler/status")).json()
            assert state["reserved_tokens"] == 7 and state["suspended"]
            assert (await client.post("/v1/chat/completions", json={})).status_code == 503


def test_experimental_manifests_pair_arrivals_and_workloads():
    pool = [{"domain": domain, "task_id": str(i), "expected_action_count": i}
            for domain in DOMAINS for i in range(8)]
    near, near_window, near_cutoff = manifest(pool, "near-mixed", 401, 0.25, 1.0, 900)
    short, _, _ = manifest(pool, "near-short", 401, 0.25, 1.0, 900)
    burst, burst_window, burst_cutoff = manifest(pool, "burst-mixed", 401, 0.25, 1.0, 900)
    assert [r["arrival_s"] for r in near] == [r["arrival_s"] for r in short]
    assert [r["instance_id"] for r in near] == [r["instance_id"] for r in burst]
    assert [r["arrival_s"] for r in near] != [r["arrival_s"] for r in burst]
    assert near_window == burst_window and near_cutoff == burst_cutoff
    assert sum(r["length_group"] == "short" for r in near) == 6
    assert sum(r["length_group"] == "short" for r in short) == 9


def test_capacity_failure_precedes_goodput_in_dev_selection():
    rows = [{"policy": {"name": f"fifo-k{k}", "k": k, "tokens": None}, "capacity_infra_tasks": 0,
             "capacity_events": events, "capacity_http_errors": 0, "request_count": 10,
             "observed_goodput": goodput, "planned": 4}
            for k, events, goodput in [(16, 1, 3), (8, 0, 2), (4, 0, 2)]]
    assert [p["k"] for p in rank_policies(rows, token_budget=False)] == [4, 8, 16]


@pytest.mark.parametrize("done", [True, False])
@pytest.mark.asyncio
async def test_stream_budget_requires_terminal_event(tmp_path, done):
    class BackendStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
            if done:
                yield b"data: [DO"
                yield b"NE]\n\n"

    def backend(request):
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "rendered"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(200, stream=BackendStream())

    log = tmp_path / "requests.jsonl"
    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(upstream="http://backend", request_log=str(log),
                         client=upstream, token_budget=10, generation_tokens=4)
        app.state.http = upstream
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post("/v1/chat/completions", json={"stream": True})
            assert (b"data: [DONE]" in response.content) == done
        state = app.state.admission.snapshot()
        assert state["reserved_tokens"] == (0 if done else 7)
        assert state["suspended"] is not done
    row, = read_jsonl(log)
    assert row["completion_tokens"] == 1


@pytest.mark.asyncio
async def test_observation_cutoff_keeps_running_and_queued_tasks(tmp_path, monkeypatch):
    import sys
    from agentserve import driver

    root = tmp_path / "tau2"
    (root / "src/tau2").mkdir(parents=True)
    monkeypatch.setattr(driver, "build_tau_command", lambda *_: [
        sys.executable, "-c", "import time; time.sleep(60)",
    ])
    out = tmp_path / "trial"
    config = {
        "tau2": {"root": str(root)}, "gateway": {},
        "workload": {"max_agent_tasks": 1, "observation_s": .25,
                     "tasks": [{"task_id": "1", "instance_id": "one", "arrival_s": 0},
                               {"task_id": "2", "instance_id": "two", "arrival_s": 0.05}]},
    }
    rows = await driver.run_experiment(config, k=1, out_dir=out)
    assert [row["status"] for row in rows] == ["cutoff_running", "cutoff_queued"]
    assert all(row["success"] is None for row in rows)
    assert len(read_jsonl(out / "tasks.jsonl")) == 2


def test_smoke_manifest_uses_driver_compatible_long_task_ids():
    pool = [{"domain": domain, "task_id": f"{i}-" + "long-id-" * 20, "expected_action_count": i}
            for domain in DOMAINS for i in range(8)]
    tasks, _, _ = manifest(pool, "smoke", 300, .25, 1.0, 900)
    assert all(len(task["instance_id"]) <= 100 for task in tasks)
    assert len({task["instance_id"] for task in tasks}) == 3


def test_smoke_counts_empty_answer_as_task_failure_but_rejects_transport_error(tmp_path):
    (tmp_path / "llm_calls.jsonl").write_text(json.dumps({
        "task_instance_id": "retail-41", "caller": "agent", "status": "ok", "finish_reason": "length",
    }) + "\n")
    (tmp_path / "retail-41.stderr.log").write_text(
        "ValueError: AssistantMessage must have either content or tool calls. Got AssistantMessage\n"
    )
    failures = rejected_model_outputs(tmp_path, [{"task_instance_id": "retail-41", "status": "infra_error"}])
    assert failures == ["retail-41"]
    row = {"scored_tasks": 2, "model_output_failures": failures, "planned": 3,
           "http_errors": 0, "capacity_events": 0}
    validate_smoke(row, token_budget=False)
    with pytest.raises(RuntimeError):
        validate_smoke(row | {"http_errors": 1}, token_budget=False)
    with pytest.raises(RuntimeError):
        validate_smoke(row | {"model_output_failures": []}, token_budget=False)
