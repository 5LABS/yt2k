"""The Anthropic API boundary.

One `Protocol`, three implementations: the real client, a counting fake, and a
retry wrapper that composes over either. `describe.py` and `notes.py` talk to
the Protocol and never touch the SDK, which is what lets every test above M5 run
without a key and without a bill.

Two calls are all the pipeline makes:

* `structured()` -- image + text in, schema-validated JSON out. Frame
  description (PROMPTS.md prompt 1).
* `text()` -- text in, markdown out. Chapter synthesis and TL;DR (prompts 2
  and 3).

**First-token signalling.** Both calls take an `on_first_token` callback,
invoked the moment the response begins streaming. That exists for one reason:
SPEC's cache warm-up rule says the frame fan-out may only start once the first
call's response *has begun streaming*, because a cache entry is not readable
until then. A stagger that releases on request dispatch instead looks identical
in every other respect and shows up only on the bill, so the signal has to come
from the client rather than be inferred by the caller. It fires on the first
content delta of any kind, thinking deltas included -- which is correct and
slightly early: what the fan-out waits for is the response having started, and
that is when the cache entry becomes readable.

**No sampling, effort or thinking knobs, deliberately.** Anything that changes
what the model produces has to be in provenance (SPEC, "Configuration"), and
those are not `Config` fields. Adding one here would create a semantic knob with
no provenance counterpart. If a stage needs `effort`, that is a `Config` change
to raise, not a parameter to slip in at this layer.

Both models here run adaptive thinking by default, so `max_tokens` is bounding
thinking *plus* the answer. The defaults below are sized for that; a tight
budget shows up as `LLMTruncatedError` on a call that would otherwise have
worked.
"""

from __future__ import annotations

import base64
import json
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import jsonschema

__all__ = [
    "DEFAULT_EFFORT",
    "DEFAULT_STRUCTURED_MAX_TOKENS",
    "DEFAULT_TEXT_MAX_TOKENS",
    "EFFORT_LEVELS",
    "AnthropicClient",
    "FakeClient",
    "Image",
    "LLMClient",
    "LLMError",
    "LLMRefusalError",
    "LLMSchemaError",
    "LLMTransportError",
    "LLMTruncatedError",
    "RaisingClient",
    "RecordedCall",
    "RetryingClient",
    "StructuredRequest",
    "StructuredResponse",
    "TextRequest",
    "TextResponse",
    "Usage",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class LLMError(Exception):
    """Base for everything this module raises.

    `retryable` is the single predicate a caller needs in order to implement
    D19's per-call retry with backoff. Get it from the exception rather than
    from a list of exception types maintained separately in two stages.
    """

    retryable: bool = False


class LLMTransportError(LLMError):
    """The request did not produce a usable response.

    `retryable` is True for rate limits, 5xx and connection failures, False for
    the 4xx that will fail identically however many times it is repeated.
    """

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class LLMSchemaError(LLMError):
    """The response was not JSON matching the requested schema.

    Retryable: structured outputs make this rare, and when it happens another
    sample usually succeeds. M6 asserts on exactly this path.
    """

    retryable = True


class LLMTruncatedError(LLMError):
    """The response hit `max_tokens` before it finished.

    Not retryable -- the same request will truncate at the same place. Raise it
    loudly rather than handing back half a JSON object, because a truncated
    structured response is indistinguishable from a schema violation at the
    parse site and the fix is a different one.
    """

    retryable = False


class LLMRefusalError(LLMError):
    """The model declined the request (`stop_reason: "refusal"`)."""

    def __init__(self, message: str, *, category: str | None = None):
        super().__init__(message)
        self.category = category


# --------------------------------------------------------------------------- #
# Request / response shapes
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Image:
    """One image, already in memory. `media_type` is the wire media type."""

    data: bytes
    media_type: str = "image/jpeg"

    @classmethod
    def from_path(cls, path: Path) -> Image:
        suffix = path.suffix.lower()
        media_type = _MEDIA_TYPES.get(suffix)
        if media_type is None:
            raise ValueError(f"unsupported image type {suffix!r} for {path}")
        return cls(data=path.read_bytes(), media_type=media_type)

    def __repr__(self) -> str:  # keep test failure output readable
        return f"Image({len(self.data)} bytes, {self.media_type})"


_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


@dataclass(frozen=True)
class Usage:
    """Token accounting for one call.

    `cache_read_input_tokens` is the field M6's "prompt caching is verified, not
    assumed" test reads. Zero on the second call means the system prompt is
    under the model's minimum cacheable prefix and the breakpoint is doing
    nothing.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


#: `max_tokens` caps thinking *and* response text together, and adaptive
#: thinking is on by default on both models this project uses. A budget sized
#: around the visible answer alone truncates mid-JSON, which surfaces as
#: `LLMTruncatedError` on a call that would otherwise have succeeded. These are
#: sized with that headroom; they are ceilings, not targets, and cost nothing
#: when unused.
#: The API default for `output_config.effort` on both models. Named here so
#: that the value a bundle was built with is a recorded constant rather than
#: whatever the API happens to default to on the day: if that default ever
#: moves, every existing bundle silently stops being reproducible and nothing
#: reports it, which is precisely what provenance exists to prevent (D21).
DEFAULT_EFFORT = "high"

#: Accepted `effort` levels, low to high.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

DEFAULT_STRUCTURED_MAX_TOKENS = 8192
DEFAULT_TEXT_MAX_TOKENS = 16000


@dataclass(frozen=True)
class StructuredRequest:
    """An image-plus-text call whose response is constrained to `schema`."""

    model: str
    system: str
    prompt: str
    schema: dict[str, Any]
    image: Image | None = None
    max_tokens: int = DEFAULT_STRUCTURED_MAX_TOKENS
    effort: str = DEFAULT_EFFORT


@dataclass(frozen=True)
class TextRequest:
    """A text-in, text-out call. No schema; the output is markdown."""

    model: str
    system: str
    prompt: str
    max_tokens: int = DEFAULT_TEXT_MAX_TOKENS
    effort: str = DEFAULT_EFFORT


@dataclass(frozen=True)
class StructuredResponse:
    data: dict[str, Any]
    usage: Usage
    model: str


@dataclass(frozen=True)
class TextResponse:
    text: str
    usage: Usage
    model: str


OnFirstToken = Callable[[], None]


@runtime_checkable
class LLMClient(Protocol):
    """What `describe.py` and `notes.py` may assume about a client."""

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        """Run `request` and return its validated JSON body.

        Raises `LLMSchemaError` if the response is not valid against
        `request.schema`, `LLMTruncatedError` if it hit `max_tokens`, and
        `LLMTransportError` for anything the transport rejected.

        `on_first_token` is called once, from the calling thread, as soon as the
        response begins streaming and before this method returns.
        """
        ...

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        """Run `request` and return its text body. Same error contract."""
        ...


def _validate(data: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise LLMSchemaError(f"expected a JSON object, got {type(data).__name__}")
    try:
        jsonschema.validate(instance=data, schema=dict(schema))
    except jsonschema.ValidationError as exc:
        raise LLMSchemaError(f"response does not match schema: {exc.message}") from exc
    return data


# --------------------------------------------------------------------------- #
# The real client
# --------------------------------------------------------------------------- #


class AnthropicClient:
    """The real thing. Streams every call and caches every system prompt.

    Streaming is not optional here: it is how `on_first_token` gets a truthful
    signal, and it keeps long notes calls off the SDK's non-streaming timeout.

    The system prompt carries a `cache_control` breakpoint on every call.
    PROMPTS.md's warning applies -- a breakpoint on a prefix shorter than the
    model's minimum (512 tokens on Opus 5, 1024 on Sonnet 5) silently does
    nothing. Check `usage.cache_read_input_tokens` on the second call rather
    than assuming.
    """

    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        """The underlying SDK client, constructed on first use.

        Lazily, so that constructing an `AnthropicClient` does not require
        credentials -- `--dry-run` builds one and never calls it.
        """
        if self._client is None:
            import anthropic

            # `max_retries=0` is deliberate. The SDK retries 408/409/429/5xx
            # and connection errors twice by default, *inside* the
            # `messages.stream()` call that `RetryingClient` then retries
            # again -- three outer attempts over three inner ones is nine
            # HTTP requests, not three, with the outer backoff measured
            # against attempts that already contain the SDK's own waits.
            # D19 and D20 both reason about the cost of retrying into a rate
            # limit, so the real number has to be the one they describe: one
            # retry layer, the one this module implements and tests.
            self._client = anthropic.Anthropic(max_retries=0)
        return self._client

    # -- public API -------------------------------------------------------- #

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        content: list[dict[str, Any]] = []
        if request.image is not None:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": request.image.media_type,
                        "data": base64.standard_b64encode(request.image.data).decode(),
                    },
                }
            )
        content.append({"type": "text", "text": request.prompt})

        message = self._run(
            model=request.model,
            system=request.system,
            content=content,
            max_tokens=request.max_tokens,
            on_first_token=on_first_token,
            output_config={
                "format": {"type": "json_schema", "schema": dict(request.schema)},
                "effort": request.effort,
            },
        )
        text = self._text_of(message)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMSchemaError(f"response was not valid JSON: {exc}") from exc
        return StructuredResponse(
            data=_validate(parsed, request.schema),
            usage=self._usage_of(message),
            model=getattr(message, "model", request.model),
        )

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        message = self._run(
            model=request.model,
            system=request.system,
            content=[{"type": "text", "text": request.prompt}],
            max_tokens=request.max_tokens,
            on_first_token=on_first_token,
            output_config={"effort": request.effort},
        )
        return TextResponse(
            text=self._text_of(message),
            usage=self._usage_of(message),
            model=getattr(message, "model", request.model),
        )

    # -- internals --------------------------------------------------------- #

    def _run(
        self,
        *,
        model: str,
        system: str,
        content: list[dict[str, Any]],
        max_tokens: int,
        on_first_token: OnFirstToken | None,
        output_config: dict[str, Any] | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": content}],
        }
        if output_config is not None:
            kwargs["output_config"] = output_config

        fired = False
        try:
            with self.client.messages.stream(**kwargs) as stream:
                for event in stream:
                    if not fired and event.type == "content_block_delta":
                        fired = True
                        if on_first_token is not None:
                            on_first_token()
                message = stream.get_final_message()
        except LLMError:
            raise
        except Exception as exc:  # SDK exception surface -> our two classes
            raise self._wrap(exc) from exc

        if not fired and on_first_token is not None:
            # An empty response still has to release a waiting fan-out.
            on_first_token()

        stop_reason = getattr(message, "stop_reason", None)
        if stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise LLMRefusalError(
                "model declined the request",
                category=getattr(details, "category", None),
            )
        if stop_reason == "max_tokens":
            raise LLMTruncatedError(
                f"response hit max_tokens ({max_tokens}) before finishing"
            )
        return message

    @staticmethod
    def _wrap(exc: Exception) -> LLMError:
        status = getattr(exc, "status_code", None)
        if status is None:
            # Connection reset, DNS failure, read timeout: all worth another go.
            return LLMTransportError(str(exc) or type(exc).__name__, retryable=True)
        retryable = status == 429 or status >= 500 or status == 408
        return LLMTransportError(
            f"{status}: {exc}", retryable=retryable, status_code=status
        )

    @staticmethod
    def _text_of(message: Any) -> str:
        parts = [
            block.text
            for block in getattr(message, "content", [])
            if getattr(block, "type", None) == "text"
        ]
        return "".join(parts)

    @staticmethod
    def _usage_of(message: Any) -> Usage:
        usage = getattr(message, "usage", None)

        def get(name: str) -> int:
            return int(getattr(usage, name, 0) or 0)

        return Usage(
            input_tokens=get("input_tokens"),
            output_tokens=get("output_tokens"),
            cache_creation_input_tokens=get("cache_creation_input_tokens"),
            cache_read_input_tokens=get("cache_read_input_tokens"),
        )


# --------------------------------------------------------------------------- #
# The fake
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RecordedCall:
    """Everything one call did, as seen from outside.

    The three timestamps are `time.monotonic()` readings. `first_token_at` is
    what M6's warm-up assertion compares against: no later call may have
    *started* before the first call's first token arrived.
    """

    sequence: int  # 1-based, in start order, across both call kinds
    kind: str  # "structured" | "text"
    request: StructuredRequest | TextRequest
    started_at: float
    first_token_at: float | None
    finished_at: float | None
    concurrency_at_start: int
    error: BaseException | None = None

    @property
    def model(self) -> str:
        return self.request.model

    @property
    def system(self) -> str:
        return self.request.system


class FakeClient:
    """A counting, recording, deterministic stand-in for `AnthropicClient`.

    It exists so that every assertion IMPLEMENTATION.md asks for above M5 can be
    made without a key:

    * *how many* calls -- `call_count`, `structured_calls`, `text_calls`
    * *with what* -- `calls[i].request`, the exact frozen request object
    * *how parallel* -- `max_observed_concurrency`
    * *in what order* -- `calls` is in start order, with monotonic timestamps
    * *what if it fails* -- `raise_on`, `fail_every_call`
    * *did caching happen* -- `usage.cache_read_input_tokens`, modelled below

    Thread-safe: `describe_all` calls it from a thread pool, and a fake that
    miscounts under concurrency would fail exactly the test it exists for.

    Canned responses cycle. One entry in `structured_responses` answers a
    hundred frames; the list form is for tests that need call *n* to differ.
    """

    def __init__(
        self,
        *,
        structured_responses: Sequence[Mapping[str, Any]] | None = None,
        text_responses: Sequence[str] | None = None,
        structured_response_for: Callable[[StructuredRequest], Mapping[str, Any]]
        | None = None,
        text_response_for: Callable[[TextRequest], str] | None = None,
        raise_on: Mapping[int, BaseException] | None = None,
        fail_every_call: BaseException | None = None,
        latency: float = 0.0,
        first_token_latency: float = 0.0,
        validate_responses: bool = True,
        cached_input_tokens: int = 1200,
    ) -> None:
        self.structured_responses: list[dict[str, Any]] = [
            dict(r) for r in (structured_responses or [_DEFAULT_FRAME_RESPONSE])
        ]
        self.text_responses: list[str] = list(text_responses or [_DEFAULT_TEXT_RESPONSE])
        self.structured_response_for = structured_response_for
        self.text_response_for = text_response_for
        #: 1-based call number -> exception to raise instead of answering.
        self.raise_on: dict[int, BaseException] = dict(raise_on or {})
        self.fail_every_call = fail_every_call
        self.latency = latency
        self.first_token_latency = first_token_latency
        self.validate_responses = validate_responses
        self.cached_input_tokens = cached_input_tokens

        self.calls: list[RecordedCall] = []
        self.max_observed_concurrency = 0

        self._lock = threading.Lock()
        self._in_flight = 0
        self._next_sequence = 0
        self._structured_taken = 0
        self._text_taken = 0
        self._systems_seen: set[str] = set()

    # -- configuration helpers --------------------------------------------- #

    def raise_on_call(self, n: int, exc: BaseException) -> None:
        """Fail the `n`-th call (1-based, across both kinds) with `exc`."""
        self.raise_on[n] = exc

    # -- observations ------------------------------------------------------ #

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def structured_calls(self) -> list[RecordedCall]:
        return [c for c in self.calls if c.kind == "structured"]

    @property
    def text_calls(self) -> list[RecordedCall]:
        return [c for c in self.calls if c.kind == "text"]

    @property
    def requests(self) -> list[StructuredRequest | TextRequest]:
        return [c.request for c in self.calls]

    @property
    def warm_up_respected(self) -> bool:
        """True if no call started before the first call's first token.

        This is SPEC's cache warm-up rule as one boolean. Vacuously true for
        fewer than two calls. Note it compares against `first_token_at`, not
        `finished_at`: a stagger that waits for the whole first response is
        *also* correct but slower, and this does not distinguish them -- what it
        catches is a fan-out released on dispatch, which is the actual bug.
        """
        if len(self.calls) < 2:
            return True
        first = self.calls[0]
        if first.first_token_at is None:
            return False
        return all(c.started_at >= first.first_token_at for c in self.calls[1:])

    def reset(self) -> None:
        """Forget every recorded call. Configuration is left alone."""
        with self._lock:
            self.calls = []
            self.max_observed_concurrency = 0
            self._in_flight = 0
            self._next_sequence = 0
            self._structured_taken = 0
            self._text_taken = 0
            self._systems_seen = set()

    # -- LLMClient --------------------------------------------------------- #

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        index = self._enter("structured", request)
        try:
            self._maybe_raise(index)
            body = (
                dict(self.structured_response_for(request))
                if self.structured_response_for is not None
                else self._take(self.structured_responses, "_structured_taken")
            )
            self._first_token(index, on_first_token)
            if self.validate_responses:
                _validate(body, request.schema)
            usage = self._usage(request.system)
            self._sleep(self.latency)
            return StructuredResponse(data=body, usage=usage, model=request.model)
        except BaseException as exc:
            self._record_error(index, exc)
            raise
        finally:
            self._exit(index)

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        index = self._enter("text", request)
        try:
            self._maybe_raise(index)
            body = (
                self.text_response_for(request)
                if self.text_response_for is not None
                else self._take(self.text_responses, "_text_taken")
            )
            self._first_token(index, on_first_token)
            usage = self._usage(request.system)
            self._sleep(self.latency)
            return TextResponse(text=body, usage=usage, model=request.model)
        except BaseException as exc:
            self._record_error(index, exc)
            raise
        finally:
            self._exit(index)

    # -- internals --------------------------------------------------------- #

    def _enter(self, kind: str, request: StructuredRequest | TextRequest) -> int:
        with self._lock:
            self._next_sequence += 1
            self._in_flight += 1
            self.max_observed_concurrency = max(
                self.max_observed_concurrency, self._in_flight
            )
            call = RecordedCall(
                sequence=self._next_sequence,
                kind=kind,
                request=request,
                started_at=time.monotonic(),
                first_token_at=None,
                finished_at=None,
                concurrency_at_start=self._in_flight,
            )
            self.calls.append(call)
            return len(self.calls) - 1

    def _exit(self, index: int) -> None:
        with self._lock:
            self._in_flight -= 1
            self.calls[index] = replace(self.calls[index], finished_at=time.monotonic())

    def _record_error(self, index: int, exc: BaseException) -> None:
        with self._lock:
            self.calls[index] = replace(self.calls[index], error=exc)

    def _maybe_raise(self, index: int) -> None:
        if self.fail_every_call is not None:
            raise self.fail_every_call
        exc = self.raise_on.get(self.calls[index].sequence)
        if exc is not None:
            raise exc

    def _first_token(self, index: int, on_first_token: OnFirstToken | None) -> None:
        self._sleep(self.first_token_latency)
        with self._lock:
            self.calls[index] = replace(
                self.calls[index], first_token_at=time.monotonic()
            )
        if on_first_token is not None:
            on_first_token()

    def _take(self, pool: list[Any], counter: str) -> Any:
        with self._lock:
            taken = getattr(self, counter)
            setattr(self, counter, taken + 1)
        value = pool[taken % len(pool)]
        return dict(value) if isinstance(value, dict) else value

    def _usage(self, system: str) -> Usage:
        """Model prompt caching: first call with a system prompt writes the
        entry, later calls read it. Lets M6's cache assertion be exercised
        against the fake as well as against the real API."""
        with self._lock:
            first_time = system not in self._systems_seen
            self._systems_seen.add(system)
        if first_time:
            return Usage(
                input_tokens=64,
                output_tokens=128,
                cache_creation_input_tokens=self.cached_input_tokens,
                cache_read_input_tokens=0,
            )
        return Usage(
            input_tokens=64,
            output_tokens=128,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=self.cached_input_tokens,
        )

    @staticmethod
    def _sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


_DEFAULT_FRAME_RESPONSE: dict[str, Any] = {
    "description": "An architecture diagram of the retry path being discussed.",
    "on_screen_text": "retry -> backoff -> give up",
    "frame_type": "diagram",
}

_DEFAULT_TEXT_RESPONSE = "## [00:00:00] Section\n\nA synthesized section.\n"


class RaisingClient:
    """A client that fails if it is called at all.

    Three "done when" criteria are of the form *no paid call is made here* --
    M6's frame-budget abort, M7's notes-from-disk resume, M9's
    `refresh-stale --dry-run`. Passing this makes the assertion the client's job
    rather than a count checked after the fact, so a call that happens inside a
    swallowed `except` still fails the test.
    """

    def __init__(self, message: str = "the LLM client must not be called here") -> None:
        self.message = message

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        raise AssertionError(f"{self.message} (structured, model={request.model})")

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        raise AssertionError(f"{self.message} (text, model={request.model})")


# --------------------------------------------------------------------------- #
# Retry
# --------------------------------------------------------------------------- #


def _default_jitter() -> float:
    """Multiplicative jitter in [0.5, 1.5). See `RetryingClient._delay`."""
    return random.uniform(0.5, 1.5)


@dataclass
class RetryingClient:
    """D19's per-call retry with backoff, as a wrapper around any `LLMClient`.

    Retries only what `LLMError.retryable` says is worth retrying. Everything
    else propagates on the first attempt -- retrying a 400 four times just makes
    the failure slower.

    `sleep` is injectable so tests assert on the retry *behaviour* rather than
    waiting out the backoff.

    `on_first_token` fires at most once across all attempts: a caller waiting on
    it to release a fan-out must not be released twice, and an attempt that
    streamed a token and then failed has still proved the cache entry is being
    written.
    """

    inner: LLMClient
    attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    #: Multiplicative jitter, sampled per wait. Injectable so tests can pin
    #: it to 1.0 and keep asserting exact delays.
    jitter: Callable[[], float] = _default_jitter

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        return self._with_retry(
            lambda cb: self.inner.structured(request, on_first_token=cb), on_first_token
        )

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        return self._with_retry(
            lambda cb: self.inner.text(request, on_first_token=cb), on_first_token
        )

    def _with_retry(
        self,
        call: Callable[[OnFirstToken | None], Any],
        on_first_token: OnFirstToken | None,
    ) -> Any:
        fired = False

        def once() -> None:
            nonlocal fired
            if not fired:
                fired = True
                if on_first_token is not None:
                    on_first_token()

        last: LLMError | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                return call(once)
            except LLMError as exc:
                if not exc.retryable or attempt == self.attempts:
                    raise
                last = exc
                self.sleep(self._delay(attempt))
        raise last  # pragma: no cover -- the loop either returns or raises

    def _delay(self, attempt: int) -> float:
        """Exponential backoff with jitter, capped at `max_delay`.

        The jitter is not decoration. Under D20 several frame calls run
        concurrently, so a shared rate limit trips them at the same instant;
        without it they sleep for identical intervals, retry in lockstep,
        and fail together having produced one burst per attempt instead of a
        spread. That is the shape most likely to keep the limit tripped.
        """
        backoff = min(self.base_delay * 2 ** (attempt - 1), self.max_delay)
        return min(backoff * self.jitter(), self.max_delay)
