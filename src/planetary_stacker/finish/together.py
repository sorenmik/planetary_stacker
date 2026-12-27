"""Several pieces of work side by side: transforms and filters leave Python's lock free, so threads help."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

THREADS = 6
_pool: list[ThreadPoolExecutor] = []


def together(jobs: list) -> list:
    """The results of calls without arguments, in their order. Work started from inside such a call is done in place."""
    import threading
    if len(jobs) < 2 or threading.current_thread().name.startswith("finish-side"):
        return [j() for j in jobs]
    if not _pool:
        _pool.append(ThreadPoolExecutor(THREADS, thread_name_prefix="finish-side"))
    return [f.result() for f in [_pool[0].submit(j) for j in jobs]]
