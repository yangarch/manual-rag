import pytest

from app.services.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    ResilientLLMProvider,
    retry,
)


class Flaky:
    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("boom")
        return "ok"


def test_retry_succeeds_after_transient_failures():
    flaky = Flaky(fail_times=2)
    assert retry(flaky, attempts=3, backoff=0) == "ok"
    assert flaky.calls == 3


def test_retry_raises_after_exhausting_attempts():
    flaky = Flaky(fail_times=5)
    with pytest.raises(RuntimeError):
        retry(flaky, attempts=3, backoff=0)
    assert flaky.calls == 3


def test_circuit_opens_after_threshold_and_short_circuits():
    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=30)

    def fail():
        raise RuntimeError("down")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(fail)

    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "should not run")


def test_circuit_half_opens_after_reset():
    clock = {"t": 0.0}
    breaker = CircuitBreaker(
        failure_threshold=2, reset_seconds=10, time_fn=lambda: clock["t"]
    )

    def fail():
        raise RuntimeError("down")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(fail)
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: 1)

    clock["t"] = 11  # cooldown elapsed -> half-open trial allowed
    assert breaker.call(lambda: 42) == 42  # success closes the circuit
    assert breaker.call(lambda: 7) == 7  # stays closed


def test_resilient_provider_retries_then_succeeds():
    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        def generate(self, messages):
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("timeout")
            return "answer"

    breaker = CircuitBreaker(failure_threshold=5, reset_seconds=30)
    provider = ResilientLLMProvider(FlakyLLM(), breaker, attempts=3, backoff=0)
    assert provider.generate([]) == "answer"


def test_resilient_provider_trips_circuit():
    class DeadLLM:
        def generate(self, messages):
            raise RuntimeError("down")

    breaker = CircuitBreaker(failure_threshold=2, reset_seconds=30)
    provider = ResilientLLMProvider(DeadLLM(), breaker, attempts=1, backoff=0)

    for _ in range(2):
        with pytest.raises(RuntimeError):
            provider.generate([])
    with pytest.raises(CircuitOpenError):
        provider.generate([])
