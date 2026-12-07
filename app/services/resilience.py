import time
from typing import Callable, Iterator, TypeVar

from app.providers.base import EmbeddingProvider, LLMProvider, Message

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when the circuit is open and the call is short-circuited."""


def retry(fn: Callable[[], T], *, attempts: int, backoff: float) -> T:
    """Call `fn`, retrying on any exception with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:
            last_error = error
            if attempt < attempts - 1:
                time.sleep(backoff * (2**attempt))
    assert last_error is not None
    raise last_error


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures and short-circuits
    calls for `reset_seconds`, then allows a half-open trial. A success closes
    it; a failure re-opens it."""

    def __init__(
        self,
        failure_threshold: int,
        reset_seconds: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._reset_seconds = reset_seconds
        self._time = time_fn
        self._failures = 0
        self._opened_at: float | None = None

    def call(self, fn: Callable[[], T]) -> T:
        if self._is_open():
            raise CircuitOpenError("circuit is open")
        try:
            result = fn()
        except Exception:
            self._record_failure()
            raise
        self._record_success()
        return result

    def _is_open(self) -> bool:
        if self._opened_at is None:
            return False
        # Cooldown elapsed -> allow a half-open trial.
        return (self._time() - self._opened_at) < self._reset_seconds

    def _record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._failure_threshold:
            self._opened_at = self._time()


class ResilientEmbeddingProvider:
    def __init__(
        self,
        inner: EmbeddingProvider,
        breaker: CircuitBreaker,
        attempts: int,
        backoff: float,
    ) -> None:
        self._inner = inner
        self._breaker = breaker
        self._attempts = attempts
        self._backoff = backoff

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._breaker.call(
            lambda: retry(
                lambda: self._inner.embed(texts),
                attempts=self._attempts,
                backoff=self._backoff,
            )
        )


class ResilientLLMProvider:
    def __init__(
        self,
        inner: LLMProvider,
        breaker: CircuitBreaker,
        attempts: int,
        backoff: float,
    ) -> None:
        self._inner = inner
        self._breaker = breaker
        self._attempts = attempts
        self._backoff = backoff

    def generate(self, messages: list[Message]) -> str:
        return self._breaker.call(
            lambda: retry(
                lambda: self._inner.generate(messages),
                attempts=self._attempts,
                backoff=self._backoff,
            )
        )

    def generate_stream(self, messages: list[Message]) -> Iterator[str]:
        # Streaming delegates straight through: mid-stream retry would require
        # replaying partial output, which is out of scope. The non-streaming
        # path remains fully protected by retry + circuit breaker.
        return self._inner.generate_stream(messages)
