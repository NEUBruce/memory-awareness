"""Strict FIFO admission limiting ACTIVE backend requests (not agent tasks).

An admitted streaming request retains its slot until all chunks are consumed.
Waiting tasks can be cancelled without leaking slots.
"""
from __future__ import annotations
import asyncio
from collections import deque
from dataclasses import dataclass


@dataclass
class _Waiter:
    future: asyncio.Future


class FIFOAdmission:
    def __init__(self, limit: int):
        if limit < 1:
            raise ValueError("K must be >= 1")
        self.limit = limit
        self.active = 0
        self.waiters = deque()
        self._lock = asyncio.Lock()

    def _grant_locked(self):
        while self.active < self.limit and self.waiters:
            item = self.waiters.popleft()
            if not item.future.done():
                self.active += 1
                item.future.set_result(None)

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        async with self._lock:
            self.waiters.append(_Waiter(future))
            self._grant_locked()
        try:
            await future
        except asyncio.CancelledError:
            async with self._lock:
                # Cancellation can happen just after a grant; give the slot back.
                if future.done() and not future.cancelled():
                    self.active -= 1
                else:
                    future.cancel()
                self._grant_locked()
            raise

    async def release(self):
        async with self._lock:
            if self.active <= 0:
                raise RuntimeError("FIFO admission slot accounting underflow")
            self.active -= 1
            self._grant_locked()

    def snapshot(self):
        return {
            "limit": self.limit,
            "active": self.active,
            "waiting": sum(1 for w in self.waiters if not w.future.done()),
        }
