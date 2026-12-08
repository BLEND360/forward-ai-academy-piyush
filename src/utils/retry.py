"""Async retry with exponential backoff."""

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional, Tuple, Type

logger = logging.getLogger(__name__)


async def retry_async(
    func: Callable[..., Awaitable[Any]],
    *args: Any,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    retry_on: Tuple[Type[BaseException], ...] = (Exception,),
    description: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """
    Await ``func(*args, **kwargs)``, retrying on failure.

    The delay doubles after every failed attempt (base_delay, 2x, 4x, ...)
    and is capped at ``max_delay``. The last exception is re-raised once
    all attempts are used.

    Args:
        func: Coroutine function to call.
        attempts: Total number of attempts (>= 1).
        base_delay: Delay in seconds before the first retry.
        max_delay: Upper bound for any single delay.
        retry_on: Exception types that trigger a retry; others propagate at once.
        description: Label used in log messages.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    label = description or getattr(func, "__name__", "operation")

    for attempt in range(1, attempts + 1):
        try:
            return await func(*args, **kwargs)
        except retry_on as exc:
            if attempt == attempts:
                logger.error("%s failed after %d attempt(s): %s", label, attempts, exc)
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            logger.warning(
                "%s failed (attempt %d/%d): %s; retrying in %.2fs",
                label,
                attempt,
                attempts,
                exc,
                delay,
            )
            await asyncio.sleep(delay)

    raise RuntimeError("unreachable")  # pragma: no cover
