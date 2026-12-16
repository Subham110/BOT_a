import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when an agent exceeds its step, loop, or time budget."""


class AgentHarness:
    """Safety wrapper enforcing step budgets, loop guards, timeouts, retries, and tracing."""

    def __init__(
        self,
        *,
        event_queue: asyncio.Queue[dict[str, Any] | None] | None = None,
        cancel_event: asyncio.Event | None = None,
        max_steps: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self.event_queue = event_queue
        self.cancel_event = cancel_event
        self.max_steps = max_steps or settings.max_agent_steps
        self.timeout_seconds = timeout_seconds or float(settings.agent_timeout_seconds)
        self.started_at = time.monotonic()
        self.step_count = 0
        self._call_history: dict[str, int] = {}

    def check_cancelled(self) -> None:
        if self.cancel_event and self.cancel_event.is_set():
            raise asyncio.CancelledError("Run cancelled by user")

    def check_budget(self, step_name: str, payload: Any = None) -> None:
        self.check_cancelled()
        elapsed = time.monotonic() - self.started_at
        if elapsed > self.timeout_seconds:
            raise BudgetExceededError(f"Agent execution timed out after {self.timeout_seconds:.0f}s")

        self.step_count += 1
        if self.step_count > self.max_steps:
            raise BudgetExceededError(f"Agent exceeded step budget ({self.max_steps} steps)")

        sig_raw = f"{step_name}:{json.dumps(payload, sort_keys=True, default=str)}"
        sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
        self._call_history[sig] = self._call_history.get(sig, 0) + 1
        if self._call_history[sig] >= 3:
            raise BudgetExceededError(f"Loop guard triggered on repeated call '{step_name}'")

    async def emit_activity(self, step: str, message: str) -> None:
        self.check_cancelled()
        logger.info(
            message,
            extra={"extra_data": {"event": "agent_step", "step": step, "step_num": self.step_count}},
        )
        if self.event_queue is not None:
            await self.event_queue.put({"event": "agent_event", "data": {"step": step, "message": message}})

    async def run_with_retry(
        self,
        step_name: str,
        fn: Callable[[], Awaitable[Any]],
        *,
        retries: int = 2,
        timeout: float = 35.0,
        payload_for_guard: Any = None,
    ) -> Any:
        self.check_budget(step_name, payload_for_guard)
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            self.check_cancelled()
            try:
                return await asyncio.wait_for(fn(), timeout=timeout)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    backoff = 0.6 * (2**attempt)
                    logger.warning("Retrying step '%s' after error (%s) in %.1fs", step_name, exc, backoff)
                    await asyncio.sleep(backoff)
        assert last_exc is not None
        raise last_exc
