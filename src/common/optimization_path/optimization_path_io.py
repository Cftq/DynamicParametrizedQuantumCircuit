"""Atomic replacement with bounded retries for transient sync-file locks."""
from __future__ import annotations

import math
import operator
import os
import time


def replace_with_retry(
    source, destination, *, max_attempts: int = 15,
    initial_delay: float = 0.1, max_delay: float = 2.0,
) -> None:
    """Atomically replace ``destination``, retrying only ``PermissionError``.

    OneDrive and antivirus readers can temporarily deny the final rename of
    an otherwise complete checkpoint.  The default exponential backoff waits
    at most 21.1 seconds across 15 attempts.  The source and old destination
    are never removed or rewritten here: until ``os.replace`` succeeds, the
    previous destination remains intact.  A persistent permission error is
    re-raised unchanged; other errors propagate immediately.
    """
    if isinstance(max_attempts, bool):
        raise ValueError("max_attempts must be a positive integer")
    try:
        attempts = operator.index(max_attempts)
    except TypeError as exc:
        raise ValueError("max_attempts must be a positive integer") from exc
    if attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    initial_delay, max_delay = float(initial_delay), float(max_delay)
    if (not math.isfinite(initial_delay) or not math.isfinite(max_delay)
            or initial_delay <= 0 or max_delay <= 0):
        raise ValueError("Retry delays must be finite and positive")

    delay = min(initial_delay, max_delay)
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
