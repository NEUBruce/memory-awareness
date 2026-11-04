import asyncio
import json
import pytest
import httpx
from fastapi import FastAPI
from agentserve.gateway import create_app
from agentserve.common import read_jsonl


@pytest.mark.asyncio
async def test_gateway_admission_and_tagging(tmp_path):
    backend = FastAPI()
    active = 0
    peak = 0

    @backend.post("/v1/chat/completions")
    async def chat():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return {"choices": [{"message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    backend_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
    async with backend_client:
        app = create_app(limit=1, upstream="http://backend", request_log=str(tmp_path / "requests.jsonl"),
                         client=backend_client)
        # httpx ASGITransport does not run ASGI lifespan; set the injected backend explicitly.
        app.state.http = backend_client
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            async def call(i):
                return await client.post(f"/task/task-{i}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            responses = await asyncio.gather(*(call(i) for i in range(4)))
        assert all(r.status_code == 200 for r in responses)
        assert peak == 1
        logs = read_jsonl(tmp_path / "requests.jsonl")
        assert len(logs) == 4
        assert sorted(r["task_instance_id"] for r in logs) == ["task-0", "task-1", "task-2", "task-3"]
        assert any(r["queue_ms"] > 10 for r in logs)
        assert all(r["prompt_tokens"] == 7 for r in logs)

@pytest.mark.asyncio
async def test_failed_stream_request_frees_slot(tmp_path):
    backend = FastAPI()
    @backend.post("/v1/chat/completions")
    async def reject():
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": "test failure"}, status_code=503)
    backend_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
    async with backend_client:
        app = create_app(limit=1, upstream="http://backend", request_log=str(tmp_path / "failed.jsonl"), client=backend_client)
        app.state.http = backend_client
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            for _ in range(2):
                r = await asyncio.wait_for(client.post("/v1/chat/completions", json={"messages": [], "stream": True}), timeout=1)
                assert r.status_code == 503
            assert app.state.admission.snapshot()["active"] == 0
