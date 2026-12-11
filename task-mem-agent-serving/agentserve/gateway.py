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
from uuid import uuid4

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .admission import BudgetUnavailable, FIFOAdmission, TokenBudgetAdmission, TokenEstimate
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


async def estimate_tokens(client, upstream, payload, generation_tokens, fallback_tokens):
    # Apply the same server-side chat template (tools and reasoning included)
    # and the same special-token flags used when llama.cpp dispatches a prompt.
    try:
        rendered = await client.post(f"{upstream}/apply-template", json=payload, timeout=5)
        prompt = rendered.raise_for_status().json()["prompt"]
        tokenized = await client.post(
            f"{upstream}/tokenize",
            json={"content": prompt, "add_special": True, "parse_special": True},
            timeout=5,
        )
        tokens = tokenized.raise_for_status().json()["tokens"]
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("Invalid token count")
        return TokenEstimate(len(tokens), generation_tokens, len(tokens) + generation_tokens, "llama.cpp")
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return TokenEstimate(None, generation_tokens, fallback_tokens, "context_cap_fallback")


def _record_result(record, response_json):
    if not isinstance(response_json, dict):
        return
    record.update(_extract_usage(response_json))
    error = response_json.get("error")
    message = error.get("message", "") if isinstance(error, dict) else str(error or "")
    if str(message).lower() == "context size has been exceeded." or "failed to find a memory slot" in str(message).lower():
        record["error_category"] = "kv_capacity"


def create_app(*, limit: int = 2, upstream: str = "http://127.0.0.1:8080",
               request_log: str = "results/requests.jsonl", client: httpx.AsyncClient | None = None,
               token_budget: int | None = None, generation_tokens: int = 1600,
               context_cap: int = 32768):
    upstream = upstream.rstrip("/")
    budget_admission = TokenBudgetAdmission(limit, token_budget) if token_budget is not None else None
    if generation_tokens < 1 or context_cap < 1:
        raise ValueError("Generation reserve and context cap must be positive")
    admission = budget_admission if budget_admission is not None else FIFOAdmission(limit)
    steps = defaultdict(int)
    log_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = client or httpx.AsyncClient(
            timeout=httpx.Timeout(3600, connect=30), limits=httpx.Limits(max_connections=128)
        )
        try:
            yield
        finally:
            if client is None:
                await app.state.http.aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.admission = admission

    @app.get("/healthz")
    async def health():
        snapshot = admission.snapshot()
        return {"ok": not snapshot.get("suspended", False), "admission": snapshot, "backend": upstream}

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
        if task_id:
            steps[task_id] += 1
        record = {
            "request_id": req_id, "task_instance_id": task_id,
            "step_index": steps[task_id] if task_id else None,
            "received_epoch": received_epoch, "received_iso": now_iso(),
            "stream": stream, "num_messages": len(payload.get("messages") or []),
            "policy": "token_budget" if budget_admission else "fifo",
            "status": "unknown",
        }
        admitted = False
        reservation = None
        dispatched = False
        finished = False
        handed_to_stream = False
        upstream_response = None
        admitted_mono = None
        client_ = request.app.state.http

        async def estimate():
            started = time.perf_counter()
            record["estimate_started_epoch"] = epoch()
            result = await estimate_tokens(client_, upstream, payload, generation_tokens, context_cap)
            record.update(estimated_prompt_tokens=result.prompt_tokens,
                          estimated_generation_tokens=result.generation_tokens,
                          request_reserved_tokens=result.weight, estimate_source=result.source,
                          estimate_finished_epoch=epoch(),
                          estimation_ms=round((time.perf_counter() - started) * 1000, 3))
            return result

        async def finalize():
            record["finished_epoch"] = epoch()
            now = time.perf_counter()
            record["total_ms"] = round((now - received_mono) * 1000, 3)
            if admitted_mono is not None:
                record["backend_ms"] = round((now - admitted_mono) * 1000, 3)
            try:
                if upstream_response is not None:
                    await upstream_response.aclose()
            finally:
                if admitted:
                    if budget_admission is None:
                        await admission.release()
                    elif dispatched and not finished:
                        # A transport error does not prove the KV slot was freed.
                        budget_admission.suspend()
                        record["reservation_retained"] = True
                    else:
                        budget_admission.release(reservation)
                async with log_lock:
                    append_jsonl(request_log, record)

        try:
            record["enqueued_epoch"] = epoch()
            if budget_admission is None:
                await admission.acquire()
            else:
                reservation = await budget_admission.acquire(estimate)
                record.update(reserved_tokens_at_admit=reservation.reserved_at_grant,
                              budget_wait_ms=round(reservation.budget_wait_s * 1000, 3),
                              exclusive_admission=reservation.exclusive)
            admitted = True
            admitted_mono = time.perf_counter()
            record["admitted_epoch"] = epoch()
            record["queue_ms"] = round((admitted_mono - received_mono) * 1000, 3)
            headers = {"Content-Type": "application/json"}
            if request.headers.get("authorization"):
                headers["Authorization"] = request.headers["authorization"]
            outgoing = client_.build_request(
                "POST", f"{upstream}/v1/chat/completions", json=payload, headers=headers
            )
            dispatched = True
            upstream_response = await client_.send(outgoing, stream=True)
            status_code = upstream_response.status_code
            record["http_status"] = status_code
            if not stream or status_code >= 400:
                await upstream_response.aread()
                finished = True
                try:
                    _record_result(record, upstream_response.json())
                except ValueError:
                    pass
                record["status"] = "ok" if status_code < 400 else "upstream_error"
                return Response(content=upstream_response.content, status_code=status_code,
                                media_type=upstream_response.headers.get("content-type", "application/json"),
                                headers={"x-agent-request-id": req_id})

            async def chunks():
                nonlocal finished
                try:
                    first = True
                    pending = b""
                    saw_done = False
                    async for chunk in upstream_response.aiter_bytes():
                        if first and chunk:
                            record["first_chunk_ms"] = round((time.perf_counter() - received_mono) * 1000, 3)
                            first = False
                        if budget_admission:
                            *lines, pending = (pending + chunk).split(b"\n")
                            for line in lines:
                                if not line.startswith(b"data:"):
                                    continue
                                data = line[5:].strip()
                                if data == b"[DONE]":
                                    saw_done = True
                                    finished = True
                                elif data:
                                    try:
                                        event = json.loads(data)
                                    except ValueError:
                                        continue
                                    if isinstance(event, dict) and (event.get("usage") or event.get("error")):
                                        _record_result(record, event)
                        yield chunk
                    finished = saw_done or budget_admission is None
                    record["status"] = "ok" if finished else "stream_incomplete"
                except BaseException as exc:
                    record.update(status="stream_interrupted", error_type=type(exc).__name__)
                    raise
                finally:
                    # Starlette may cancel this iterator with an anyio cancel scope
                    # when the downstream disconnects. Complete reservation cleanup.
                    with anyio.CancelScope(shield=True):
                        await finalize()

            handed_to_stream = True
            return StreamingResponse(chunks(), status_code=status_code,
                                     media_type=upstream_response.headers.get("content-type", "text/event-stream"),
                                     headers={"x-agent-request-id": req_id})
        except BudgetUnavailable:
            record.update(status="budget_unavailable", http_status=503)
            return JSONResponse({"error": "Scheduler awaiting backend restart"}, status_code=503)
        except httpx.RequestError as exc:
            if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
                dispatched = False
            record.update(status="backend_unreachable", error_type=type(exc).__name__, http_status=502)
            return JSONResponse({"error": "Inference backend unreachable"}, status_code=502)
        except asyncio.CancelledError:
            record.update(status="cancelled", error_type="CancelledError", http_status=499)
            raise
        except Exception as exc:
            record.update(status="gateway_error", error_type=type(exc).__name__, http_status=502)
            return JSONResponse({"error": "Gateway internal error"}, status_code=502)
        finally:
            if not handed_to_stream:
                with anyio.CancelScope(shield=True):
                    await finalize()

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
    token_budget=int(os.environ["AGENT_TOKEN_BUDGET"]) if os.getenv("AGENT_TOKEN_BUDGET") else None,
    generation_tokens=int(os.getenv("AGENT_GENERATION_RESERVE", "1600")),
    context_cap=int(os.getenv("AGENT_CONTEXT_CAP", "32768")),
)
