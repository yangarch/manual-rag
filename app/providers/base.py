from typing import Iterator, Protocol

# Chat message in OpenAI-compatible shape: {"role": "system"|"user"|"assistant", "content": ...}
Message = dict[str, str]


class EmbeddingProvider(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LLMProvider(Protocol):
    def generate(self, messages: list[Message]) -> str: ...

    def generate_stream(self, messages: list[Message]) -> Iterator[str]: ...
