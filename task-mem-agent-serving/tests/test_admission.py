import asyncio
import pytest
from agentserve.admission import FIFOAdmission


@pytest.mark.asyncio
async def test_fifo_and_limit():
    q = FIFOAdmission(1)
    events = []
    async def worker(name, delay=0):
        await asyncio.sleep(delay)
        await q.acquire()
        events.append(name)
        assert q.active == 1
        await asyncio.sleep(0.01)
        await q.release()
    await asyncio.gather(worker("a"), worker("b", .001), worker("c", .002))
    assert events == ["a", "b", "c"]
    assert q.active == 0


@pytest.mark.asyncio
async def test_cancellation_cannot_leak():
    q = FIFOAdmission(1)
    await q.acquire()
    waiting = asyncio.create_task(q.acquire())
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    await q.release()
    await q.acquire()
    assert q.active == 1
    await q.release()
