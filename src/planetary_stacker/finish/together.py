"""Several pieces of work side by side: transforms and filters leave Python's lock free, so threads help."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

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


def rfft2(a: np.ndarray) -> np.ndarray:
    """np.fft.rfft2, its lines side by side: the same numbers, sooner for a large picture."""
    if len(a) < 512:
        return np.fft.rfft2(a)
    f = by_rows(lambda v: np.fft.rfft(v, axis=1), a, rows=128)
    _columns(np.fft.fft, f)
    return f


def irfft2(f: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """np.fft.irfft2 the same way. f is not kept: it is worked on in its place."""
    if len(f) < 512:
        return np.fft.irfft2(f, s=shape)
    _columns(np.fft.ifft, f)
    return by_rows(lambda v: np.fft.irfft(v, shape[1], axis=1), f, rows=128)


def _columns(transform, f: np.ndarray, wide: int = 64) -> None:
    def some(x: int) -> None:
        f[:, x:x + wide] = transform(f[:, x:x + wide], axis=0)

    together([lambda x=x: some(x) for x in range(0, f.shape[1], wide)])


def by_rows(work, *pictures: np.ndarray, rows: int = 256) -> np.ndarray:
    """work(*pictures), some rows at a time and side by side: the same numbers, sooner. For what is worked out px by px."""
    return np.concatenate(together([lambda y=y: work(*(p[y:y + rows] for p in pictures))
                                    for y in range(0, len(pictures[0]), rows)]))
