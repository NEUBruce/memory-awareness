"""Strict FIFO admission limiting ACTIVE backend requests (not agent tasks).

An admitted streaming request retains its slot until all chunks are consumed.
Waiting tasks can be cancelled without leaking slots.
"""
from __future__ import annotations
import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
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


@dataclass(frozen=True)
class TokenEstimate:
    prompt_tokens: int | None
    generation_tokens: int
    weight: int
    source: str


@dataclass(eq=False)
class TokenReservation:
    future: asyncio.Future
    estimate: TokenEstimate | None = None
    reserved_at_grant: int = 0
    budget_wait_started: float | None = None
    budget_wait_s: float = 0.0
    exclusive: bool = False


class BudgetUnavailable(RuntimeError):
    """The backend may still be executing an interrupted request."""


class TokenBudgetAdmission:
    """Reserve tokens in arrival order, even when estimates finish out of order.

    Changes to the queue and reservation set are synchronous on the gateway's
    event loop. An interrupted upstream request retains its reservation and
    requires a backend restart before this scheduler can be used again.
    """

    def __init__(self, limit: int, budget: int):
        if limit < 1 or budget < 1:
            raise ValueError("K and token budget must be positive")
        self.limit = limit
        self.budget = budget
        self.waiters: deque[TokenReservation] = deque()
        self.active: set[TokenReservation] = set()
        self.reserved = 0
        self.suspended = False

    def _block_reason(self, item: TokenReservation) -> str | None:
        if item.estimate is None:
            return "estimate"
        if len(self.active) >= self.limit:
            return "concurrency"
        weight = item.estimate.weight
        if weight > self.budget and not self.active:
            return None
        if self.reserved + weight > self.budget:
            return "token_budget"
        return None

    def _grant(self):
        if self.suspended:
            return
        loop = asyncio.get_running_loop()
        while self.waiters:
            item = self.waiters[0]
            if item.future.cancelled():
                self.waiters.popleft()
                continue
            reason = self._block_reason(item)
            if reason == "token_budget" and item.budget_wait_started is None:
                item.budget_wait_started = loop.time()
            if reason:
                break
            self.waiters.popleft()
            if item.budget_wait_started is not None:
                item.budget_wait_s = loop.time() - item.budget_wait_started
            assert item.estimate is not None
            item.exclusive = item.estimate.weight > self.budget
            self.reserved += item.estimate.weight
            item.reserved_at_grant = self.reserved
            self.active.add(item)
            item.future.set_result(True)

    async def acquire(self, estimate: Callable[[], Awaitable[TokenEstimate]]) -> TokenReservation:
        if self.suspended:
            raise BudgetUnavailable
        item = TokenReservation(asyncio.get_running_loop().create_future())
        self.waiters.append(item)
        try:
            item.estimate = await estimate()
            self._grant()
            if not await item.future:
                raise BudgetUnavailable
            return item
        except BaseException:
            if item in self.active:
                self.release(item)
            elif item in self.waiters:
                self.waiters.remove(item)
                self._grant()
            raise

    def release(self, item: TokenReservation):
        self.active.remove(item)
        assert item.estimate is not None
        self.reserved -= item.estimate.weight
        self._grant()

    def suspend(self):
        self.suspended = True
        while self.waiters:
            item = self.waiters.popleft()
            if not item.future.done():
                item.future.set_result(False)

    def snapshot(self):
        return {
            "limit": self.limit,
            "active": len(self.active),
            "waiting": sum(not item.future.done() for item in self.waiters),
            "policy": "token_budget",
            "budget_tokens": self.budget,
            "reserved_tokens": self.reserved,
            "suspended": self.suspended,
            "head_blocked_by": (
                self._block_reason(self.waiters[0]) if self.waiters else None
            ),
        }
