"""infrastructure.budget：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from contextlib import contextmanager
import signal
from typing import Any, Iterator


@contextmanager
def planning_timeout(seconds: float) -> Iterator[None]:
    """主线程墙钟保护；原算法每轮/端点对预算保持不变。"""
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum: int, frame: Any) -> None:
        raise TimeoutError(f"该位置完整场景规划超过外层{seconds:g}s墙钟预算")

    signal.signal(signal.SIGALRM, expired)
    old = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *old)
        signal.signal(signal.SIGALRM, previous)
