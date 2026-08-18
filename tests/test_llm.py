"""Tests for the API boundary.

Two halves. The first checks the fake is good enough to be trusted -- W2, W3 and
W4 all assert against it, so a fake that miscounts under concurrency or records
the wrong timestamps would quietly invalidate their tests rather than fail them.
The second checks the real client builds the request SPEC and PROMPTS.md
describe, against a stub standing in for the SDK. No test here touches the
network; `conftest.py` removes the credentials to make sure of it.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from yt2k.llm import (
    DEFAULT_EFFORT,
    AnthropicClient,
    FakeClient,
    Image,
    LLMClient,
    LLMRefusalError,
    LLMSchemaError,
    LLMTransportError,
    LLMTruncatedError,
    RaisingClient,
    RetryingClient,
    StructuredRequest,
    TextRequest,
)

# PROMPTS.md's frame schema, verbatim. Kept here rather than imported because
# `describe.py` does not exist yet and this file must not wait for it.
FRAME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "on_screen_text": {"type": "string"},
        "frame_type": {
            "type": "string",
            "enum": ["slide", "code", "diagram", "ui", "talking_head", "other"],
        },
    },
    "required": ["description", "on_screen_text", "frame_type"],
    "additionalProperties": False,
}

VALID_FRAME = {
    "description": "A flowchart of the retry path.",
    "on_screen_text": "retry -> backoff -> give up",
    "frame_type": "diagram",
}


def frame_request(**overrides: Any) -> StructuredRequest:
    kwargs: dict[str, Any] = {
        "model": "claude-sonnet-5",
        "system": "You describe single frames extracted from a video.",
        "prompt": "Video: T\nChannel: C\nFrame timestamp: 00:04:12",
        "schema": FRAME_SCHEMA,
        "image": Image(b"\xff\xd8\xff-not-really-a-jpeg", "image/jpeg"),
    }
    kwargs.update(overrides)
    return StructuredRequest(**kwargs)


def chapter_request(**overrides: Any) -> TextRequest:
    kwargs: dict[str, Any] = {
        "model": "claude-opus-5",
        "system": "You synthesize one chapter of notes.",
        "prompt": "Chapter: Architecture",
    }
    kwargs.update(overrides)
    return TextRequest(**kwargs)


# --------------------------------------------------------------------------- #
# The Protocol
# --------------------------------------------------------------------------- #


def test_every_implementation_satisfies_the_protocol():
    assert isinstance(FakeClient(), LLMClient)
    assert isinstance(RaisingClient(), LLMClient)
    assert isinstance(AnthropicClient(client=object()), LLMClient)
    assert isinstance(RetryingClient(FakeClient()), LLMClient)


def test_constructing_the_real_client_needs_no_credentials():
    # `--dry-run` builds a client it never calls. Constructing one must not be
    # the thing that requires an API key.
    AnthropicClient()


# --------------------------------------------------------------------------- #
# FakeClient: counting and recording
# --------------------------------------------------------------------------- #


def test_the_fake_records_the_exact_request_it_was_given(fake_client: FakeClient):
    request = frame_request()
    fake_client.structured(request)
    assert fake_client.call_count == 1
    assert fake_client.calls[0].request is request
    assert fake_client.calls[0].kind == "structured"


def test_the_fake_separates_the_two_call_kinds(fake_client: FakeClient):
    fake_client.structured(frame_request())
    fake_client.text(chapter_request())
    fake_client.text(chapter_request())
    assert len(fake_client.structured_calls) == 1
    assert len(fake_client.text_calls) == 2
    assert fake_client.call_count == 3
    assert [c.sequence for c in fake_client.calls] == [1, 2, 3]


def test_canned_structured_responses_cycle():
    other = {**VALID_FRAME, "frame_type": "code"}
    client = FakeClient(structured_responses=[VALID_FRAME, other])
    kinds = [client.structured(frame_request()).data["frame_type"] for _ in range(5)]
    assert kinds == ["diagram", "code", "diagram", "code", "diagram"]


def test_a_response_callback_sees_the_request():
    client = FakeClient(
        structured_response_for=lambda req: {**VALID_FRAME, "description": req.prompt}
    )
    assert client.structured(frame_request()).data["description"].startswith("Video: T")


def test_the_fake_returns_the_model_it_was_asked_for(fake_client: FakeClient):
    assert fake_client.structured(frame_request()).model == "claude-sonnet-5"
    assert fake_client.text(chapter_request()).model == "claude-opus-5"


def test_reset_clears_observations_but_not_configuration():
    client = FakeClient(structured_responses=[VALID_FRAME])
    client.structured(frame_request())
    client.reset()
    assert client.call_count == 0
    assert client.max_observed_concurrency == 0
    client.structured(frame_request())  # still configured
    assert client.call_count == 1


# --------------------------------------------------------------------------- #
# FakeClient: failure injection
# --------------------------------------------------------------------------- #


def test_the_fake_raises_on_the_nth_call():
    client = FakeClient()
    client.raise_on_call(3, LLMTransportError("429", retryable=True))
    client.structured(frame_request())
    client.structured(frame_request())
    with pytest.raises(LLMTransportError):
        client.structured(frame_request())
    client.structured(frame_request())  # the fourth is fine again
    assert client.call_count == 4


def test_the_nth_call_counts_across_both_kinds():
    client = FakeClient()
    client.raise_on_call(2, LLMTransportError("boom", retryable=False))
    client.structured(frame_request())
    with pytest.raises(LLMTransportError):
        client.text(chapter_request())


def test_a_failed_call_is_still_recorded_with_its_error():
    client = FakeClient()
    client.raise_on_call(1, LLMTransportError("boom", retryable=False))
    with pytest.raises(LLMTransportError):
        client.structured(frame_request())
    assert client.call_count == 1
    assert isinstance(client.calls[0].error, LLMTransportError)
    assert client.calls[0].finished_at is not None


def test_fail_every_call_fails_every_call():
    client = FakeClient(fail_every_call=LLMTransportError("down", retryable=True))
    for _ in range(3):
        with pytest.raises(LLMTransportError):
            client.text(chapter_request())
    assert client.call_count == 3


def test_the_fake_validates_its_canned_response_against_the_schema():
    # This is how M6 forces a schema violation without a live model: hand the
    # fake a response that does not match, and the client layer raises exactly
    # what the real one would.
    client = FakeClient(structured_responses=[{"description": "no other fields"}])
    with pytest.raises(LLMSchemaError):
        client.structured(frame_request())


def test_an_out_of_enum_frame_type_is_a_schema_violation():
    client = FakeClient(structured_responses=[{**VALID_FRAME, "frame_type": "chart"}])
    with pytest.raises(LLMSchemaError, match="schema"):
        client.structured(frame_request())


def test_validation_can_be_switched_off():
    client = FakeClient(structured_responses=[{"anything": 1}], validate_responses=False)
    assert client.structured(frame_request()).data == {"anything": 1}


def test_the_raising_client_fails_if_touched(raising_client: RaisingClient):
    with pytest.raises(AssertionError, match="must not be called"):
        raising_client.structured(frame_request())
    with pytest.raises(AssertionError, match="must not be called"):
        raising_client.text(chapter_request())


# --------------------------------------------------------------------------- #
# FakeClient: usage and caching
# --------------------------------------------------------------------------- #


def test_the_fake_models_a_cache_write_then_a_cache_read(fake_client: FakeClient):
    # M6 asserts on `usage.cache_read_input_tokens` being non-zero on the second
    # call. The fake has to be able to fail that assertion as well as pass it,
    # or the test proves nothing about the code that reads it.
    first = fake_client.structured(frame_request())
    second = fake_client.structured(frame_request())
    assert first.usage.cache_read_input_tokens == 0
    assert first.usage.cache_creation_input_tokens > 0
    assert second.usage.cache_read_input_tokens > 0
    assert second.usage.cache_creation_input_tokens == 0


def test_a_different_system_prompt_is_a_different_cache_entry(fake_client: FakeClient):
    fake_client.structured(frame_request())
    other = fake_client.structured(frame_request(system="A different system prompt."))
    assert other.usage.cache_read_input_tokens == 0


# --------------------------------------------------------------------------- #
# FakeClient: concurrency and the cache warm-up
# --------------------------------------------------------------------------- #


def _run_unstaggered(client: FakeClient, count: int, workers: int) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [
            pool.submit(client.structured, frame_request()) for _ in range(count)
        ]:
            future.result()


def _run_staggered(client: FakeClient, count: int, workers: int) -> None:
    """SPEC's warm-up ordering: fire one call, wait for its *first token*, then
    fan out. This is the shape `describe_all` has to implement."""
    opened = threading.Event()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        first = pool.submit(client.structured, frame_request(), on_first_token=opened.set)
        assert opened.wait(10), "the first call never signalled its first token"
        rest = [pool.submit(client.structured, frame_request()) for _ in range(count - 1)]
        first.result()
        for future in rest:
            future.result()


def test_concurrency_is_observable():
    client = FakeClient(latency=0.05)
    _run_unstaggered(client, count=8, workers=3)
    assert client.call_count == 8
    assert client.max_observed_concurrency == 3


def test_a_serial_caller_is_seen_as_serial(fake_client: FakeClient):
    for _ in range(4):
        fake_client.structured(frame_request())
    assert fake_client.max_observed_concurrency == 1


def test_the_warm_up_check_passes_for_a_staggered_fan_out():
    client = FakeClient(first_token_latency=0.05, latency=0.05)
    _run_staggered(client, count=5, workers=5)
    assert client.warm_up_respected
    assert client.call_count == 5


def test_the_warm_up_check_fails_for_an_unstaggered_fan_out():
    # The bug this exists to catch: five calls fired at once all miss the cache
    # and all pay to write it. Everything else about that code looks right.
    client = FakeClient(first_token_latency=0.05, latency=0.05)
    _run_unstaggered(client, count=5, workers=5)
    assert not client.warm_up_respected


def test_the_warm_up_check_is_vacuous_below_two_calls(fake_client: FakeClient):
    assert fake_client.warm_up_respected
    fake_client.structured(frame_request())
    assert fake_client.warm_up_respected


def test_calls_are_recorded_in_start_order_with_timestamps():
    client = FakeClient(first_token_latency=0.01, latency=0.01)
    _run_unstaggered(client, count=4, workers=2)
    for call in client.calls:
        assert call.started_at <= call.first_token_at <= call.finished_at
    starts = [c.started_at for c in client.calls]
    assert starts == sorted(starts)


def test_on_first_token_fires_before_the_call_returns(fake_client: FakeClient):
    fired: list[str] = []
    fake_client.structured(frame_request(), on_first_token=lambda: fired.append("x"))
    assert fired == ["x"]
    fake_client.text(chapter_request(), on_first_token=lambda: fired.append("y"))
    assert fired == ["x", "y"]


# --------------------------------------------------------------------------- #
# RetryingClient (D19)
# --------------------------------------------------------------------------- #


def test_a_retryable_failure_is_retried(sleep_recorder):
    inner = FakeClient(structured_responses=[VALID_FRAME])
    inner.raise_on_call(1, LLMTransportError("429", retryable=True))
    client = RetryingClient(inner, attempts=3, sleep=sleep_recorder, jitter=lambda: 1.0)
    assert client.structured(frame_request()).data == VALID_FRAME
    assert inner.call_count == 2
    assert sleep_recorder.delays == [1.0]


def test_a_schema_violation_is_retried_rather_than_crashing(sleep_recorder):
    # M6's "a forced schema violation is retried rather than crashing", made
    # available to both LLM stages instead of implemented twice.
    inner = FakeClient(structured_responses=[{"bad": True}, VALID_FRAME])
    client = RetryingClient(inner, attempts=3, sleep=sleep_recorder, jitter=lambda: 1.0)
    assert client.structured(frame_request()).data == VALID_FRAME
    assert inner.call_count == 2


def test_a_non_retryable_failure_is_not_retried(sleep_recorder):
    inner = FakeClient(
        fail_every_call=LLMTransportError("400", retryable=False, status_code=400)
    )
    client = RetryingClient(inner, attempts=4, sleep=sleep_recorder, jitter=lambda: 1.0)
    with pytest.raises(LLMTransportError):
        client.text(chapter_request())
    assert inner.call_count == 1
    assert sleep_recorder.delays == []


def test_retries_are_bounded_and_back_off(sleep_recorder):
    inner = FakeClient(fail_every_call=LLMTransportError("429", retryable=True))
    client = RetryingClient(
        inner, attempts=4, base_delay=1.0, sleep=sleep_recorder, jitter=lambda: 1.0
    )
    with pytest.raises(LLMTransportError):
        client.structured(frame_request())
    assert inner.call_count == 4
    assert sleep_recorder.delays == [1.0, 2.0, 4.0]


def test_backoff_is_capped(sleep_recorder):
    inner = FakeClient(fail_every_call=LLMTransportError("429", retryable=True))
    client = RetryingClient(
        inner,
        attempts=6,
        base_delay=10.0,
        max_delay=20.0,
        sleep=sleep_recorder,
        jitter=lambda: 1.0,
    )
    with pytest.raises(LLMTransportError):
        client.text(chapter_request())
    assert sleep_recorder.delays == [10.0, 20.0, 20.0, 20.0, 20.0]


def test_on_first_token_fires_at_most_once_across_retries(sleep_recorder):
    # A caller waiting on this to release a fan-out must not be released twice,
    # and an attempt that streamed a token before failing has still proved the
    # cache entry is being written.
    inner = FakeClient()
    inner.raise_on_call(1, LLMSchemaError("bad"))
    client = RetryingClient(inner, attempts=3, sleep=sleep_recorder, jitter=lambda: 1.0)
    fired: list[int] = []
    client.structured(frame_request(), on_first_token=lambda: fired.append(1))
    assert inner.call_count == 2
    assert fired == [1]


def test_retrying_wraps_the_raising_client_without_softening_it(sleep_recorder):
    client = RetryingClient(RaisingClient(), attempts=3, sleep=sleep_recorder, jitter=lambda: 1.0)
    with pytest.raises(AssertionError):
        client.structured(frame_request())
    assert sleep_recorder.delays == []


# --------------------------------------------------------------------------- #
# AnthropicClient, against a stub SDK
# --------------------------------------------------------------------------- #


class _StubStream:
    def __init__(self, events: list[Any], message: Any) -> None:
        self._events = events
        self._message = message

    def __enter__(self) -> _StubStream:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def __iter__(self):
        return iter(self._events)

    def get_final_message(self) -> Any:
        return self._message


class _StubMessages:
    def __init__(self, message: Any, *, events: list[Any] | None = None, error=None):
        self.message = message
        self.events = events
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def stream(self, **kwargs: Any) -> _StubStream:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        events = self.events
        if events is None:
            events = [
                SimpleNamespace(type="message_start"),
                SimpleNamespace(type="content_block_delta"),
                SimpleNamespace(type="content_block_delta"),
                SimpleNamespace(type="message_stop"),
            ]
        return _StubStream(events, self.message)


class _StubSDK:
    def __init__(self, message: Any, **kwargs: Any) -> None:
        self.messages = _StubMessages(message, **kwargs)


def _message(
    text: str, *, stop_reason: str = "end_turn", cache_read: int = 0
) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=cache_read,
        ),
        stop_reason=stop_reason,
        stop_details=None,
        model="claude-sonnet-5",
    )


def test_the_system_prompt_carries_a_cache_breakpoint():
    import json

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME)))
    AnthropicClient(client=sdk).structured(frame_request())
    system = sdk.messages.calls[0]["system"]
    assert system == [
        {
            "type": "text",
            "text": "You describe single frames extracted from a video.",
            "cache_control": {"type": "ephemeral"},
        }
    ]


def test_a_structured_call_asks_for_the_schema_and_sends_the_image():
    import base64
    import json

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME)))
    request = frame_request()
    AnthropicClient(client=sdk).structured(request)
    kwargs = sdk.messages.calls[0]

    assert kwargs["output_config"] == {
        "format": {"type": "json_schema", "schema": FRAME_SCHEMA},
        "effort": DEFAULT_EFFORT,
    }
    content = kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/jpeg"
    assert base64.standard_b64decode(content[0]["source"]["data"]) == request.image.data
    # The image goes first: PROMPTS.md's user message is an image block followed
    # by the text.
    assert content[1] == {"type": "text", "text": request.prompt}


def test_a_text_call_sends_no_image_and_no_schema():
    sdk = _StubSDK(_message("## [00:03:04] Architecture\n"))
    response = AnthropicClient(client=sdk).text(chapter_request())
    kwargs = sdk.messages.calls[0]
    # A text call carries `effort` and nothing else: no schema, no image.
    assert kwargs["output_config"] == {"effort": DEFAULT_EFFORT}
    assert "format" not in kwargs["output_config"]
    assert kwargs["messages"][0]["content"] == [
        {"type": "text", "text": "Chapter: Architecture"}
    ]
    assert response.text == "## [00:03:04] Architecture\n"


def test_no_sampling_or_thinking_knob_is_sent_and_effort_is_explicit():
    # Anything that changes what the model produces has to be in provenance.
    # `effort` used to be absent for that reason; it is now a Config field
    # (description_effort / notes_effort) recorded as semantic, so it is sent
    # explicitly rather than inherited from whatever the API defaults to --
    # an implicit default is a semantic knob nothing records. The rest still
    # have no Config counterpart and must stay absent.
    import json

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME)))
    AnthropicClient(client=sdk).structured(frame_request())
    kwargs = sdk.messages.calls[0]
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "speed"):
        assert forbidden not in kwargs
    assert kwargs["output_config"]["effort"] == DEFAULT_EFFORT


def test_usage_is_carried_through():
    import json

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME), cache_read=1024))
    usage = AnthropicClient(client=sdk).structured(frame_request()).usage
    assert usage.cache_read_input_tokens == 1024
    assert usage.input_tokens == 100
    assert usage.output_tokens == 50


def test_on_first_token_fires_on_the_first_content_delta():
    import json

    order: list[str] = []
    events = [
        SimpleNamespace(type="message_start"),
        SimpleNamespace(type="content_block_start"),
        SimpleNamespace(type="content_block_delta"),
        SimpleNamespace(type="content_block_delta"),
        SimpleNamespace(type="message_stop"),
    ]

    class _Recording(_StubStream):
        def __iter__(self):
            for event in self._events:
                order.append(event.type)
                yield event

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME)), events=events)
    sdk.messages.stream = lambda **kw: _Recording(events, sdk.messages.message)

    AnthropicClient(client=sdk).structured(
        frame_request(), on_first_token=lambda: order.append("FIRST_TOKEN")
    )
    # Fired on the first delta, not at the end of the stream.
    assert order.index("FIRST_TOKEN") == order.index("content_block_delta") + 1
    assert order[-1] == "message_stop"


def test_a_response_that_is_not_json_is_a_schema_error():
    sdk = _StubSDK(_message("I'm afraid I can't do that."))
    with pytest.raises(LLMSchemaError, match="not valid JSON"):
        AnthropicClient(client=sdk).structured(frame_request())


def test_a_response_that_misses_the_schema_is_a_schema_error():
    import json

    sdk = _StubSDK(_message(json.dumps({"description": "only one field"})))
    with pytest.raises(LLMSchemaError, match="schema"):
        AnthropicClient(client=sdk).structured(frame_request())


def test_hitting_max_tokens_is_loud_and_not_retryable():
    import json

    sdk = _StubSDK(_message(json.dumps(VALID_FRAME), stop_reason="max_tokens"))
    with pytest.raises(LLMTruncatedError) as caught:
        AnthropicClient(client=sdk).structured(frame_request())
    assert caught.value.retryable is False


def test_a_refusal_is_its_own_error():
    message = _message("")
    message.stop_reason = "refusal"
    message.stop_details = SimpleNamespace(category="cyber")
    sdk = _StubSDK(message)
    with pytest.raises(LLMRefusalError) as caught:
        AnthropicClient(client=sdk).text(chapter_request())
    assert caught.value.category == "cyber"


class _SDKError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "status,retryable",
    [(429, True), (500, True), (503, True), (408, True), (400, False), (401, False)],
)
def test_sdk_errors_become_transport_errors_with_the_right_retryability(
    status: int, retryable: bool
):
    sdk = _StubSDK(_message("{}"), error=_SDKError("nope", status))
    with pytest.raises(LLMTransportError) as caught:
        AnthropicClient(client=sdk).text(chapter_request())
    assert caught.value.retryable is retryable
    assert caught.value.status_code == status


def test_a_connection_failure_with_no_status_is_retryable():
    sdk = _StubSDK(_message("{}"), error=_SDKError("connection reset"))
    with pytest.raises(LLMTransportError) as caught:
        AnthropicClient(client=sdk).text(chapter_request())
    assert caught.value.retryable is True


def test_an_empty_response_still_releases_a_waiting_fan_out():
    # If the warm-up call somehow streams no delta, a fan-out blocked on
    # `on_first_token` would deadlock for the rest of the video.
    sdk = _StubSDK(_message("some text"), events=[SimpleNamespace(type="message_stop")])
    fired: list[int] = []
    AnthropicClient(client=sdk).text(
        chapter_request(), on_first_token=lambda: fired.append(1)
    )
    assert fired == [1]


# --------------------------------------------------------------------------- #
# Image
# --------------------------------------------------------------------------- #


def test_image_from_path_infers_the_media_type(slide_image):
    image = Image.from_path(slide_image)
    assert image.media_type == "image/jpeg"
    assert image.data[:2] == b"\xff\xd8"  # a real JPEG


def test_image_from_path_rejects_an_unknown_extension(tmp_path):
    path = tmp_path / "frame.tiff"
    path.write_bytes(b"nope")
    with pytest.raises(ValueError, match="unsupported image type"):
        Image.from_path(path)


def test_image_repr_does_not_dump_the_bytes():
    assert repr(Image(b"x" * 100_000)) == "Image(100000 bytes, image/jpeg)"


def test_the_sdk_does_not_retry_underneath_us(monkeypatch):
    """Finding 5: one retry layer, the one this module implements.

    The SDK retries 408/409/429/5xx and connection errors twice by default,
    inside the `messages.stream()` call `RetryingClient` also retries. Left
    alone that is nine HTTP requests per rate-limited frame call, not three,
    and the outer backoff is measured against attempts that already contain the
    SDK's own waits. Every retry test in this file runs against `FakeClient`,
    which has no nested layer -- so this is the only place the real number is
    checked.
    """
    import anthropic

    recorded: dict[str, object] = {}

    class _Recorder:
        def __init__(self, **kwargs: object) -> None:
            recorded.update(kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", _Recorder)
    AnthropicClient().client  # noqa: B018 -- constructing it is the assertion
    assert recorded["max_retries"] == 0


def test_backoff_is_jittered_so_concurrent_calls_do_not_retry_in_lockstep(sleep_recorder):
    """Finding 11: identical sleeps are the shape that keeps a rate limit tripped.

    Under D20 several frame calls run concurrently, so a shared rate limit trips
    them at the same instant. Without jitter they sleep for identical intervals,
    retry together, and fail together -- one burst per attempt rather than a
    spread. The default jitter is multiplicative and sampled per wait.
    """
    inner = FakeClient(fail_every_call=LLMTransportError("429", retryable=True))
    client = RetryingClient(inner, attempts=4, base_delay=1.0, sleep=sleep_recorder)
    with pytest.raises(LLMTransportError):
        client.text(chapter_request())

    delays = sleep_recorder.delays
    assert len(delays) == 3
    # Still exponential in shape, but never the bare powers of two.
    assert delays != [1.0, 2.0, 4.0]
    for attempt, delay in enumerate(delays, start=1):
        base = 1.0 * 2 ** (attempt - 1)
        assert 0.5 * base <= delay < 1.5 * base


def test_jitter_never_exceeds_the_cap(sleep_recorder):
    """`max_delay` is a ceiling on the delay actually slept, jitter included."""
    inner = FakeClient(fail_every_call=LLMTransportError("429", retryable=True))
    client = RetryingClient(
        inner,
        attempts=6,
        base_delay=10.0,
        max_delay=20.0,
        sleep=sleep_recorder,
        jitter=lambda: 1.49,
    )
    with pytest.raises(LLMTransportError):
        client.text(chapter_request())
    assert all(delay <= 20.0 for delay in sleep_recorder.delays)
