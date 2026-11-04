"""OpenAI chat-completions-compatible FIFO gateway for llama.cpp.

Runs with: AGENT_K=2 AGENT_UPSTREAM=http://127.0.0.1:8080
           AGENT_REQUEST_LOG=results/K2/requests.jsonl uvicorn agentserve.gateway:app --port 8001

Task isolation for traces: /task/<instance_id>/v1/chat/completions
Normal fallback: /v1/chat/completions (task_id=null).
"""
from __future__ import annotations
import asyncio
import json
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .admission import FIFOAdmission
from .common import append_jsonl, epoch, now_iso


def _extract_usage(body: dict):
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}
    details = usage.get("prompt_tokens_details") or {}
    choices = body.get("choices") or []
    first = choices[0] if choices else {}
    return {
        "finish_reason": first.get("finish_reason"),
        "tool_call_count": len((first.get("message") or {}).get("tool_calls") or []),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cache_n": timings.get("cache_n"),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_n": timings.get("predicted_n"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "cached_tokens_reported": details.get("cached_tokens"),
    }


def create_app(*, limit: int = 2, upstream: str = "http://127.0.0.1:8080",
               request_log: str = "results/requests.jsonl", client: httpx.AsyncClient | None = None):
    admission = FIFOAdmission(limit)
    steps = defaultdict(int)
    log_lock = asyncio.Lock()
    provided_client = client

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = provided_client or httpx.AsyncClient(
            timeout=httpx.Timeout(3600, connect=30), limits=httpx.Limits(max_connections=128)
        )
        yield
        if provided_client is None:
            await app.state.http.aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.admission = admission

    async def log_event(record):
        async with log_lock:
            append_jsonl(request_log, record)

    @app.get("/healthz")
    async def health():
        return {"ok": True, "admission": admission.snapshot(), "backend": upstream}

    @app.get("/scheduler/status")
    async def status():
        return admission.snapshot()

    async def handle(request: Request, instance_id: str | None):
        received_mono, received_epoch = time.perf_counter(), epoch()
        req_id = str(uuid4())
        task_id = instance_id or request.headers.get("x-agent-task-id")
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "Invalid request JSON"}, status_code=400)
        stream = bool(payload.get("stream", False))
        messages = payload.get("messages") or []
        if task_id:
            steps[task_id] += 1
            step = steps[task_id]
        else:
            step = None
        record = {
            "request_id": req_id, "task_instance_id": task_id, "step_index": step,
            "received_epoch": received_epoch, "received_iso": now_iso(),
            "stream": stream, "num_messages": len(messages), "status": "unknown",
        }
        admitted = False
        upstream_response = None
        status_code = 502
        try:
            await admission.acquire()
            admitted = True
            admitted_mono = time.perf_counter()
            record["admitted_epoch"] = epoch()
            record["queue_ms"] = round((admitted_mono - received_mono)*1000, 3)
            client_: httpx.AsyncClient = request.app.state.http
            headers = {"Content-Type": "application/json"}
            # API key is dummy for local llama-server; do not forward experiment tags.
            if request.headers.get("authorization"):
                headers["Authorization"] = request.headers["authorization"]
            outgoing = client_.build_request(
                "POST", upstream.rstrip("/") + "/v1/chat/completions", json=payload, headers=headers
            )
            upstream_response = await client_.send(outgoing, stream=stream)
            status_code = upstream_response.status_code
            if not stream or status_code >= 400:
                await upstream_response.aread()
                try:
                    response_json = upstream_response.json()
                    if isinstance(response_json, dict):
                        record.update(_extract_usage(response_json))
                except (ValueError, json.JSONDecodeError):
                    pass
                await upstream_response.aclose()
                record.update(status="ok" if status_code < 400 else "upstream_error", http_status=status_code)
                record["total_ms"] = round((time.perf_counter()-received_mono)*1000, 3)
                record["backend_ms"] = round((time.perf_counter()-admitted_mono)*1000, 3)
                record["finished_epoch"] = epoch()
                await log_event(record)
                return Response(content=upstream_response.content, status_code=status_code,
                                media_type=upstream_response.headers.get("content-type", "application/json"),
                                headers={"x-agent-request-id": req_id})

            async def chunks():
                nonlocal admitted
                try:
                    first = True
                    async for chunk in upstream_response.aiter_raw():
                        if first and chunk:
                            record["first_chunk_ms"] = round((time.perf_counter()-received_mono)*1000, 3)
                            first = False
                        yield chunk
                    record["status"] = "ok"
                    record["http_status"] = status_code
                except BaseException as exc:
                    record["status"] = "stream_interrupted"
                    record["error_type"] = type(exc).__name__
                    raise
                finally:
                    await upstream_response.aclose()
                    record["finished_epoch"] = epoch()
                    record["total_ms"] = round((time.perf_counter()-received_mono)*1000, 3)
                    record["backend_ms"] = round((time.perf_counter()-admitted_mono)*1000, 3)
                    await log_event(record)
                    if admitted:
                        await admission.release()
                        admitted = False

            # Admission is intentionally held until the stream is exhausted.
            return StreamingResponse(chunks(), status_code=status_code,
                                     media_type=upstream_response.headers.get("content-type", "text/event-stream"),
                                     headers={"x-agent-request-id": req_id})
        except httpx.RequestError as exc:
            record.update(status="backend_unreachable", error_type=type(exc).__name__, http_status=502)
            return JSONResponse({"error": "Inference backend unreachable"}, status_code=502)
        except asyncio.CancelledError:
            record.update(status="cancelled", error_type="CancelledError", http_status=499)
            raise
        except Exception as exc:
            record.update(status="gateway_error", error_type=type(exc).__name__, http_status=502)
            return JSONResponse({"error": "Gateway internal error"}, status_code=502)
        finally:
            # Only non-stream requests are released here; stream closes in chunks().
            if (not stream or status_code >= 400 or record.get("status") in ("backend_unreachable", "gateway_error", "cancelled")) and admitted:
                await admission.release()
            if record.get("status") in ("backend_unreachable", "gateway_error", "cancelled"):
                record["finished_epoch"] = epoch()
                record["total_ms"] = round((time.perf_counter()-received_mono)*1000, 3)
                await log_event(record)

    @app.post("/v1/chat/completions")
    async def normal(request: Request):
        return await handle(request, None)

    @app.post("/task/{instance_id}/v1/chat/completions")
    async def task_route(instance_id: str, request: Request):
        return await handle(request, instance_id)

    return app


app = create_app(
    limit=int(os.getenv("AGENT_K", "2")),
    upstream=os.getenv("AGENT_UPSTREAM", "http://127.0.0.1:8080"),
    request_log=os.getenv("AGENT_REQUEST_LOG", "results/requests.jsonl"),
)
