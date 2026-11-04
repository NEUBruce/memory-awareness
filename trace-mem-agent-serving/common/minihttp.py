"""Tiny dependency-free HTTP/1.1 helpers on top of asyncio streams.

Used by the proxy, the mock server and the replay client so that the whole
pipeline runs with the Python standard library only (no aiohttp/httpx needed).

Every server response is sent with ``Connection: close``; every client request
opens a fresh connection. That costs a TCP handshake per request on localhost,
which is negligible next to LLM inference time.
"""

import asyncio
import json
from dataclasses import dataclass, field

REASONS = {
    200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
    500: "Internal Server Error", 502: "Bad Gateway", 503: "Service Unavailable",
    504: "Gateway Timeout",
}

MAX_HEADER_BYTES = 64 * 1024


@dataclass
class Request:
    method: str
    path: str
    headers: dict = field(default_factory=dict)
    body: bytes = b""

    def json(self):
        return json.loads(self.body.decode("utf-8")) if self.body else None


async def _read_headers(reader):
    raw = await reader.readuntil(b"\r\n\r\n")
    if len(raw) > MAX_HEADER_BYTES:
        raise ValueError("header block too large")
    lines = raw.decode("latin-1").split("\r\n")
    start = lines[0]
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return start, headers


async def _read_chunked(reader):
    parts = []
    while True:
        size_line = await reader.readuntil(b"\r\n")
        size = int(size_line.split(b";")[0].strip() or b"0", 16)
        if size == 0:
            # trailers end with an empty line
            while (await reader.readuntil(b"\r\n")) != b"\r\n":
                pass
            break
        parts.append(await reader.readexactly(size))
        await reader.readexactly(2)
    return b"".join(parts)


async def _read_body(reader, headers, until_eof=False):
    if "content-length" in headers:
        n = int(headers["content-length"])
        return await reader.readexactly(n) if n else b""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        return await _read_chunked(reader)
    if until_eof:
        return await reader.read()
    return b""


async def read_request(reader):
    """Read one request from a client connection. Returns None on EOF."""
    try:
        start, headers = await _read_headers(reader)
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError):
        return None
    parts = start.split(" ")
    if len(parts) < 2:
        return None
    body = await _read_body(reader, headers)
    return Request(method=parts[0].upper(), path=parts[1], headers=headers, body=body)


def build_response(status, body=b"", content_type="application/json", extra_headers=None):
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode("utf-8")
    elif isinstance(body, str):
        body = body.encode("utf-8")
    head = [
        f"HTTP/1.1 {status} {REASONS.get(status, 'Unknown')}",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    for k, v in (extra_headers or {}).items():
        head.append(f"{k}: {v}")
    return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body


async def send_response(writer, status, body=b"", content_type="application/json", extra_headers=None):
    writer.write(build_response(status, body, content_type, extra_headers))
    try:
        await writer.drain()
    except ConnectionError:
        pass


async def close_writer(writer):
    try:
        writer.close()
        await writer.wait_closed()
    except Exception:
        pass


def split_url(url):
    """'http://127.0.0.1:8080' -> ('127.0.0.1', 8080)."""
    u = url.split("://", 1)[-1].rstrip("/")
    host, _, port = u.partition(":")
    return host, int(port.split("/")[0]) if port else 80


async def request(host, port, method, path, body=b"", headers=None, timeout=None):
    """One HTTP request on a fresh connection. Returns (status, headers, body_bytes)."""

    async def _do():
        reader, writer = await asyncio.open_connection(host, port, limit=2**24)
        try:
            payload = body
            if isinstance(payload, (dict, list)):
                payload = json.dumps(payload).encode("utf-8")
            hdrs = {
                "Host": f"{host}:{port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
                "Connection": "close",
            }
            for k, v in (headers or {}).items():
                hdrs[k] = v
            head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
            writer.write(head.encode("latin-1") + payload)
            await writer.drain()
            start, rh = await _read_headers(reader)
            status = int(start.split(" ")[1])
            rb = await _read_body(reader, rh, until_eof=True)
            return status, rh, rb
        finally:
            await close_writer(writer)

    if timeout:
        return await asyncio.wait_for(_do(), timeout)
    return await _do()


async def open_stream(host, port, method, path, body=b"", headers=None):
    """Start a request and return (status, headers, reader, writer) without reading the body.

    The caller relays the body (used for SSE streaming passthrough).
    """
    reader, writer = await asyncio.open_connection(host, port, limit=2**24)
    payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    hdrs = {
        "Host": f"{host}:{port}",
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Connection": "close",
    }
    for k, v in (headers or {}).items():
        hdrs[k] = v
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    writer.write(head.encode("latin-1") + payload)
    await writer.drain()
    start, rh = await _read_headers(reader)
    status = int(start.split(" ")[1])
    return status, rh, reader, writer


async def iter_body_chunks(reader, headers):
    """Yield raw body pieces of a response as they arrive (chunked, sized or until EOF)."""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            size_line = await reader.readuntil(b"\r\n")
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                return
            data = await reader.readexactly(size)
            await reader.readexactly(2)
            yield data
    elif "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining > 0:
            data = await reader.read(min(65536, remaining))
            if not data:
                return
            remaining -= len(data)
            yield data
    else:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            yield data
