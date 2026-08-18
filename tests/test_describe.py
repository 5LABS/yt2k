"""M6 -- frame description, the first billable stage.

Most of this file exists because the bugs it catches are silent. In rough order
of how expensive they would be to discover in production:

* `test_the_fan_out_waits_for_the_first_calls_first_token` -- a stagger released
  on dispatch instead of on the first token is correct in every observable
  respect except the bill.
* `test_concurrency_is_bounded_and_actually_reached` -- asserted with a counting
  fake and a barrier, not by watching it run.
* `test_a_first_call_that_fails_outright_buys_nothing_else` -- the rest of the
  frames would fail identically; dispatching them is money for nothing.
* `test_descriptions_json_holds_every_kept_frame_including_the_talking_head` --
  applying the notes stage's filter at write time leaves a file that still looks
  well-formed.
* `test_the_prompt_text_and_its_version_move_together` -- editing prompt 1
  without bumping `frame/1` makes every bundle unreproducible from its own
  provenance.
* `test_no_vision_call_happens_when_the_frame_budget_was_exceeded` -- the cap
  only saves money if it lands before the calls do.

Nothing here calls the API. The one test that does is marked `api` and is
deselected by default; it is the only way to answer IMPLEMENTATION.md's "prompt
caching is verified, not assumed", because whether a `cache_control` breakpoint
engages is a fact about the model, not about this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from pathlib import Path

import pytest
from fixtures import media

from yt2k import describe as describe_module
from yt2k.bundle import FRAMES_DIRNAME
from yt2k.config import DEFAULT_PROMPT_VERSIONS
from yt2k.describe import (
    DESCRIPTIONS_NAME,
    FRAME_SCHEMA,
    NO_SPEECH_MARKER,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    _retrying,
    describe_all,
    describe_frame,
    describe_stage,
    descriptions_path,
    format_hhmmss,
    parse_hhmmss,
    read_descriptions,
    transcript_window,
    user_message,
    write_descriptions,
)
from yt2k.frames import FrameBudgetExceeded, enforce_budget, frame_filename
from yt2k.llm import (
    AnthropicClient,
    FakeClient,
    LLMSchemaError,
    LLMTransportError,
    LLMTruncatedError,
    RetryingClient,
    StructuredRequest,
)
from yt2k.types import Frame, FrameDescription, FrameType, Segment, Transcript

PROMPTS_MD = Path(__file__).resolve().parents[1] / "PROMPTS.md"

MODEL = "claude-sonnet-5"  # config.DEFAULTS["description_model"], spelled out here
WINDOW = 30  # config.DEFAULTS["transcript_window_seconds"]


def _response(
    frame_type: str = "diagram",
    description: str = "A flowchart of the retry path.",
    on_screen_text: str = "retry -> backoff -> give up",
) -> dict[str, str]:
    return {
        "description": description,
        "on_screen_text": on_screen_text,
        "frame_type": frame_type,
    }


def _real_frames(frames_dir: Path, count: int) -> list[Frame]:
    """`count` frames that exist on disk, named `t<HHMMSS>.jpg`.

    Real files because `describe_frame` reads the image; identical content
    because nothing in M6 hashes them.
    """
    return media.as_frames(media.identical_frames(frames_dir, count))


def _prompts_md_blocks() -> list[tuple[str, str]]:
    """The fenced blocks of PROMPTS.md's "1. Frame description" section."""
    text = PROMPTS_MD.read_text(encoding="utf-8")
    section = text.split("## 1. Frame description")[1].split("\n## 2.")[0]
    return re.findall(r"```(\w+)\n(.*?)```", section, re.S)


# --------------------------------------------------------------------------- #
# The prompt is PROMPTS.md's, verbatim
# --------------------------------------------------------------------------- #


def test_the_system_prompt_is_prompts_md_prompt_1_verbatim():
    # PROMPTS.md is where prompt text is reviewed. A copy in describe.py that
    # has quietly drifted from it means the reviewed text is not the sent text.
    language, block = _prompts_md_blocks()[0]
    assert language == "text"
    assert block == SYSTEM_PROMPT


def test_the_user_message_template_is_prompts_md_prompt_1_verbatim():
    _, block = _prompts_md_blocks()[1]
    assert block == USER_TEMPLATE


def test_the_output_schema_is_prompts_md_prompt_1_verbatim():
    language, block = _prompts_md_blocks()[2]
    assert language == "json"
    assert json.loads(block) == FRAME_SCHEMA


def test_the_schema_enum_and_frame_type_cannot_drift():
    # The schema derives its enum from `FrameType`, so a member added to the
    # type is requestable immediately -- and the test above pins both against
    # PROMPTS.md, so adding one without updating the documented list fails here.
    assert FRAME_SCHEMA["properties"]["frame_type"]["enum"] == [t.value for t in FrameType]


@pytest.mark.parametrize("frame_type", sorted(t.value for t in FrameType))
def test_the_system_prompt_documents_every_frame_type(frame_type: str):
    # A type the model is allowed to return but never told about is a type it
    # will not use, and the notes stage keys its rendering off these.
    assert frame_type in SYSTEM_PROMPT


def test_the_prompt_version_is_the_one_config_records():
    assert DEFAULT_PROMPT_VERSIONS["frame"] == PROMPT_VERSION


def test_the_prompt_text_and_its_version_move_together():
    """The tripwire for an edit that would make bundles unreproducible.

    `prompt_versions` is a *semantic* provenance field (D21): two bundles
    recording `frame/1` must have been built with the same prompt. Editing the
    text without bumping the version breaks that silently, because nothing in a
    bundle records the text itself.

    If you changed prompt 1 deliberately: bump `frame/1` in
    `config.DEFAULT_PROMPT_VERSIONS` and in `describe.PROMPT_VERSION`, then
    update the digest below.
    """
    blob = SYSTEM_PROMPT + USER_TEMPLATE + json.dumps(FRAME_SCHEMA, sort_keys=True)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    assert (PROMPT_VERSION, digest) == (
        "frame/1",
        "673e45203cc419cb610aca451c3dd2968ea25308b8da9550fbb4806e415993cd",
    )


def test_no_retry_logic_lives_in_this_module():
    # D19 is `llm.RetryingClient`'s job. The structural half of the assertion:
    # nothing here sleeps, counts attempts, or branches on `retryable`.
    source = Path(describe_module.__file__).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("#")
    )
    body = code.split('"""', 2)[2]  # drop the module docstring
    reason = "D19 belongs to llm.RetryingClient; this module wraps it and nothing more"
    assert "time.sleep" not in body, reason
    assert "except LLMError" not in body, reason
    assert "retryable" not in body, reason


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "00:00:00"),
        (2.0, "00:00:02"),
        (62.0, "00:01:02"),
        (252.0, "00:04:12"),
        (3661.0, "01:01:01"),
        (2.4, "00:00:02"),  # rounded, exactly as the filename is
    ],
)
def test_timestamps_are_zero_padded_hhmmss(seconds: float, expected: str):
    assert format_hhmmss(seconds) == expected


def test_the_timestamp_and_the_frame_filename_agree():
    # `## [00:04:12]` in the notes has to point at `t000412.jpg` in `frames/`.
    for seconds in (0.0, 2.0, 252.0, 3661.0, 2.4):
        assert frame_filename(seconds) == f"t{format_hhmmss(seconds).replace(':', '')}.jpg"


def test_timestamps_round_trip():
    for seconds in (0.0, 62.0, 252.0, 3661.0):
        assert parse_hhmmss(format_hhmmss(seconds)) == seconds


@pytest.mark.parametrize("text", ["04:12", "1:02:03", "00:60:00", "", "twelve"])
def test_a_timestamp_that_is_not_hhmmss_is_rejected(text: str):
    with pytest.raises(ValueError, match="HH:MM:SS"):
        parse_hhmmss(text)


def test_a_negative_timestamp_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        format_hhmmss(-1.0)


# --------------------------------------------------------------------------- #
# The transcript window (D17)
# --------------------------------------------------------------------------- #


def test_the_window_carries_the_speech_around_the_frame(transcript: Transcript):
    window = transcript_window(transcript, 252.0, WINDOW)
    assert "The backoff doubles each attempt." in window
    # 184s is 68s away -- outside +/-30 and therefore not this frame's context.
    assert "Here is the architecture." not in window


def test_the_window_includes_a_segment_that_only_overlaps_it():
    # A sentence straddling the boundary arrives whole. Cutting it would hand
    # the model half a clause and call it context.
    transcript = Transcript(
        language="en",
        segments=[Segment(start=100.0, end=131.0, text="A sentence across the edge.")],
    )
    assert "across the edge" in transcript_window(transcript, 160.0, WINDOW)


def test_the_window_is_verbatim_and_in_the_source_language():
    # PROMPTS.md: `on_screen_text` is verbatim and the window is the source
    # language. Translating either destroys what the split was for.
    transcript = Transcript(
        language="de",
        segments=[Segment(start=250.0, end=256.0, text="Wir schauen uns die Architektur an.")],
    )
    assert "Wir schauen uns die Architektur an." in transcript_window(transcript, 252.0, WINDOW)


def test_a_frame_during_silence_gets_a_marker_not_an_empty_section(transcript: Transcript):
    assert transcript_window(transcript, 1000.0, WINDOW) == NO_SPEECH_MARKER


def test_the_window_size_is_honoured(transcript: Transcript):
    # A window wide enough to reach 184s picks it up; the default does not.
    wide = transcript_window(transcript, 252.0, 90)
    assert "Here is the architecture." in wide


def test_a_window_below_one_second_is_a_configuration_error(transcript: Transcript):
    with pytest.raises(ValueError, match=">= 1"):
        transcript_window(transcript, 252.0, 0)


def test_the_user_message_is_the_template_filled_in(video_meta, transcript: Transcript):
    frame = Frame(timestamp=252.0, path=Path("frames/t000412.jpg"))
    window = transcript_window(transcript, frame.timestamp, WINDOW)
    message = user_message(frame, window, video_meta)
    assert message == USER_TEMPLATE.format(
        title=video_meta.ref.title,
        channel=video_meta.ref.channel,
        frame_hhmmss="00:04:12",
        transcript_window=window,
    )
    assert "Frame timestamp: 00:04:12" in message


# --------------------------------------------------------------------------- #
# One frame
# --------------------------------------------------------------------------- #


def test_one_frame_returns_a_frame_description(video_meta, slide_image: Path):
    frame = Frame(timestamp=252.0, path=slide_image)
    client = FakeClient(structured_responses=[_response()])

    result = describe_frame(
        frame, "the speaker is on the retry path", video_meta, client=client, model=MODEL
    )

    assert result == FrameDescription(
        frame=frame,
        description="A flowchart of the retry path.",
        on_screen_text="retry -> backoff -> give up",
        frame_type=FrameType.DIAGRAM,
    )
    assert isinstance(result.frame_type, FrameType)


def test_the_call_carries_the_image_and_the_window(video_meta, slide_image: Path):
    frame = Frame(timestamp=252.0, path=slide_image)
    client = FakeClient()

    describe_frame(frame, "window text here", video_meta, client=client, model=MODEL)

    request = client.structured_calls[0].request
    assert isinstance(request, StructuredRequest)
    assert request.model == MODEL
    assert request.system == SYSTEM_PROMPT
    assert request.schema == FRAME_SCHEMA
    assert request.image is not None
    assert request.image.data == slide_image.read_bytes()  # D17: the frame itself
    assert request.image.media_type == "image/jpeg"
    assert "window text here" in request.prompt
    assert video_meta.ref.title in request.prompt


def test_a_schema_violation_is_retried_rather_than_crashing(
    video_meta, slide_image: Path, sleep_recorder
):
    # `LLMSchemaError.retryable` is True and another sample usually succeeds.
    # The branch is `llm`'s; this asserts the stage lets it happen.
    inner = FakeClient(raise_on={1: LLMSchemaError("frame_type was not in the enum")})
    client = RetryingClient(inner=inner, sleep=sleep_recorder, jitter=lambda: 1.0)

    result = describe_frame(
        Frame(timestamp=0.0, path=slide_image), "w", video_meta, client=client, model=MODEL
    )

    assert result.frame_type is FrameType.DIAGRAM
    assert inner.call_count == 2
    assert sleep_recorder.delays == [1.0]


def test_a_truncated_response_is_not_retried(video_meta, slide_image: Path, sleep_recorder):
    # Not retryable: the same request truncates at the same place, and the fix
    # is a different one. Branching on `retryable`, never on the type, is what
    # makes this fall out for free.
    inner = FakeClient(fail_every_call=LLMTruncatedError("hit max_tokens"))
    client = RetryingClient(inner=inner, sleep=sleep_recorder, jitter=lambda: 1.0)

    with pytest.raises(LLMTruncatedError):
        describe_frame(
            Frame(timestamp=0.0, path=slide_image), "w", video_meta, client=client, model=MODEL
        )

    assert inner.call_count == 1
    assert sleep_recorder.delays == []


def test_a_bare_client_is_wrapped_in_retry_exactly_once(fake_client):
    # A caller that passes an unwrapped client still gets D19 ...
    wrapped = _retrying(fake_client)
    assert isinstance(wrapped, RetryingClient)
    assert wrapped.inner is fake_client
    # ... and a caller that already wrapped one does not get nine attempts.
    already = RetryingClient(inner=fake_client)
    assert _retrying(already) is already


# --------------------------------------------------------------------------- #
# The fan-out
# --------------------------------------------------------------------------- #


def test_every_frame_is_described_once_in_input_order(
    video_meta, transcript: Transcript, frames_dir: Path
):
    frames = _real_frames(frames_dir, 7)
    client = FakeClient()

    results = describe_all(
        frames,
        transcript,
        video_meta,
        concurrency=4,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    assert [d.frame for d in results] == frames  # order is the caller's, not the pool's
    assert client.call_count == len(frames)


def test_each_call_gets_the_window_covering_its_own_frame(video_meta, frames_dir: Path):
    # The whole of D17: frame 0 is described against what is said at 0s, frame
    # at 252s against what is said there. A single shared window would be
    # invisible in the output and wrong in every description.
    transcript = Transcript(
        language="en",
        segments=[
            Segment(start=0.0, end=5.0, text="ALPHA opening line."),
            Segment(start=250.0, end=256.0, text="OMEGA closing line."),
        ],
    )
    frames = [
        Frame(timestamp=0.0, path=media.identical_frames(frames_dir, 1)[0]),
        Frame(timestamp=252.0, path=media.slide_frame(frames_dir, name="t000412.jpg")),
    ]
    client = FakeClient()

    describe_all(
        frames,
        transcript,
        video_meta,
        concurrency=2,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    prompts = {
        call.request.prompt.split("Frame timestamp: ")[1].split("\n")[0]: call.request.prompt
        for call in client.structured_calls
    }
    assert "ALPHA opening line." in prompts["00:00:00"]
    assert "OMEGA" not in prompts["00:00:00"]
    assert "OMEGA closing line." in prompts["00:04:12"]
    assert "ALPHA" not in prompts["00:04:12"]


def test_every_call_carries_the_identical_system_prompt(
    video_meta, transcript: Transcript, frames_dir: Path
):
    # The precondition for the `cache_control` breakpoint: one byte of variation
    # and every call is a cache miss. Whether the cache then engages is the
    # `api` test below.
    client = FakeClient()

    describe_all(
        _real_frames(frames_dir, 5),
        transcript,
        video_meta,
        concurrency=3,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    assert {call.request.system for call in client.calls} == {SYSTEM_PROMPT}


def test_the_fan_out_waits_for_the_first_calls_first_token(
    video_meta, transcript: Transcript, frames_dir: Path
):
    """SPEC's cache warm-up rule, and the bug it exists for.

    `warm_up_respected` compares every later call's start against the first
    call's *first token* -- not its dispatch, and not its completion. A fan-out
    released on dispatch passes every other test in this file and shows up only
    on the bill.
    """
    client = FakeClient(latency=0.01, first_token_latency=0.02)

    describe_all(
        _real_frames(frames_dir, 6),
        transcript,
        video_meta,
        concurrency=5,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    assert client.warm_up_respected
    # The warm-up call really was alone: nothing else was in flight when it
    # started, which is the other half of "fired one call, then fanned out".
    assert client.calls[0].concurrency_at_start == 1
    assert client.call_count == 6


def test_concurrency_is_bounded_and_actually_reached(
    video_meta, transcript: Transcript, frames_dir: Path
):
    """Bounded at `concurrency`, and genuinely parallel up to it.

    Two halves, and both are needed. The barrier makes "genuinely parallel"
    deterministic rather than a race the test usually wins: the fan-out cannot
    make progress unless `concurrency` calls are in flight at once, so a pool
    that is too *small* deadlocks and fails. The latency holds each call open
    after the barrier releases it, so a pool that is too *large* overlaps the
    next call with the previous group and is caught by
    `max_observed_concurrency` -- without it, an oversized pool passes about as
    often as not. The warm-up call is excused from the barrier: it runs alone by
    design.
    """
    concurrency = 4
    barrier = threading.Barrier(concurrency)
    seen = 0
    lock = threading.Lock()

    def respond(_request: StructuredRequest) -> dict[str, str]:
        nonlocal seen
        with lock:
            seen += 1
            index = seen
        if index > 1:  # not the warm-up call
            barrier.wait(timeout=10)
        return _response()

    client = FakeClient(structured_response_for=respond, latency=0.05)
    frames = _real_frames(frames_dir, 1 + concurrency * 2)

    describe_all(
        frames,
        transcript,
        video_meta,
        concurrency=concurrency,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    assert client.max_observed_concurrency == concurrency
    assert client.call_count == len(frames)


def test_a_serial_stage_is_still_correct(video_meta, transcript: Transcript, frames_dir: Path):
    client = FakeClient()
    results = describe_all(
        _real_frames(frames_dir, 3),
        transcript,
        video_meta,
        concurrency=1,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )
    assert len(results) == 3
    assert client.max_observed_concurrency == 1


def test_a_concurrency_below_one_is_a_configuration_error(
    video_meta, transcript: Transcript, raising_client
):
    with pytest.raises(ValueError, match=">= 1"):
        describe_all(
            [Frame(timestamp=0.0, path=Path("frames/t000000.jpg"))],
            transcript,
            video_meta,
            concurrency=0,
            client=raising_client,
            model=MODEL,
            window_seconds=WINDOW,
        )


def test_no_frames_means_no_calls(video_meta, transcript: Transcript, raising_client):
    # A video whose dedup kept nothing is legal and must not cost anything.
    assert (
        describe_all(
            [],
            transcript,
            video_meta,
            concurrency=5,
            client=raising_client,
            model=MODEL,
            window_seconds=WINDOW,
        )
        == []
    )


def test_a_first_call_that_fails_outright_buys_nothing_else(
    video_meta, transcript: Transcript, frames_dir: Path
):
    # A non-retryable failure on the warm-up call means the other forty-nine
    # would fail identically. Fanning out anyway is money for nothing -- and the
    # gate has to open on the failure too, or the stage hangs waiting for a
    # token that is never coming.
    client = FakeClient(raise_on={1: LLMTransportError("400: bad request", retryable=False)})

    with pytest.raises(LLMTransportError):
        describe_all(
            _real_frames(frames_dir, 20),
            transcript,
            video_meta,
            concurrency=5,
            client=client,
            model=MODEL,
            window_seconds=WINDOW,
        )

    assert client.call_count == 1


def test_a_first_call_that_exhausts_its_retries_buys_nothing_else(
    video_meta, transcript: Transcript, frames_dir: Path, sleep_recorder
):
    inner = FakeClient(fail_every_call=LLMSchemaError("never valid"))

    with pytest.raises(LLMSchemaError):
        describe_all(
            _real_frames(frames_dir, 20),
            transcript,
            video_meta,
            concurrency=5,
            client=RetryingClient(inner=inner, sleep=sleep_recorder, jitter=lambda: 1.0),
            model=MODEL,
            window_seconds=WINDOW,
        )

    assert inner.call_count == 3  # RetryingClient.attempts, and no fan-out
    assert sleep_recorder.delays == [1.0, 2.0]


def test_a_failure_mid_fan_out_raises_rather_than_returning_a_short_list(
    video_meta, transcript: Transcript, frames_dir: Path
):
    # A description list shorter than the frame list, written as if complete, is
    # exactly the bundle-that-looks-finished failure this project is about.
    client = FakeClient(raise_on={3: LLMTruncatedError("hit max_tokens")}, latency=0.01)

    with pytest.raises(LLMTruncatedError):
        describe_all(
            _real_frames(frames_dir, 12),
            transcript,
            video_meta,
            concurrency=3,
            client=client,
            model=MODEL,
            window_seconds=WINDOW,
        )


def test_no_vision_call_happens_when_the_frame_budget_was_exceeded(
    video_meta, transcript: Transcript, raising_client
):
    """D25 from the spending side: the cap has to land before the calls do.

    `raising_client` fails if it is called at all, so this asserts the ordering
    rather than counting calls afterwards. `enforce_budget` is `frames.py`'s and
    is not re-implemented here -- but it must not be swallowed here either.
    """
    kept = [
        Frame(timestamp=i * 2.0, path=Path(FRAMES_DIRNAME) / frame_filename(i * 2.0))
        for i in range(301)
    ]

    def stage() -> None:
        describe_all(
            enforce_budget(kept, 300, threshold=8),
            transcript,
            video_meta,
            concurrency=5,
            client=raising_client,
            model=MODEL,
            window_seconds=WINDOW,
        )

    with pytest.raises(FrameBudgetExceeded, match="max_kept_frames=300"):
        stage()


# --------------------------------------------------------------------------- #
# `frames/descriptions.json`
# --------------------------------------------------------------------------- #


def test_the_artifact_lands_where_spec_says(tmp_path: Path):
    assert descriptions_path(tmp_path) == tmp_path / FRAMES_DIRNAME / DESCRIPTIONS_NAME
    assert DESCRIPTIONS_NAME == "descriptions.json"


def test_descriptions_json_holds_every_kept_frame_including_the_talking_head(
    tmp_path: Path, frame_descriptions: list[FrameDescription]
):
    """D22: the complete record, not the notes stage's selection.

    The bug this catches is `notes.frames_for`'s `talking_head` filter being
    applied at write time instead of at render time. The file still looks
    well-formed afterwards, which is why the count and the talking head are
    asserted rather than the shape alone.
    """
    write_descriptions(tmp_path, frame_descriptions)

    payload = json.loads(descriptions_path(tmp_path).read_text(encoding="utf-8"))
    assert len(payload["frames"]) == len(frame_descriptions)
    types = [entry["frame_type"] for entry in payload["frames"]]
    assert "talking_head" in types
    assert types == [d.frame_type.value for d in frame_descriptions]


def test_the_artifact_has_specs_shape(tmp_path: Path, frame_descriptions):
    write_descriptions(tmp_path, frame_descriptions)
    payload = json.loads(descriptions_path(tmp_path).read_text(encoding="utf-8"))

    assert list(payload) == ["frames"]
    entry = payload["frames"][2]
    assert list(entry) == [
        "timestamp",
        "filename",
        "frame_type",
        "description",
        "on_screen_text",
    ]
    assert entry["timestamp"] == "00:04:12"
    assert entry["filename"] == "t000412.jpg"  # a name, not a path
    assert entry["frame_type"] == "diagram"
    assert entry["on_screen_text"] == "retry -> backoff -> give up"


def test_a_description_list_written_and_read_back_compares_equal(
    tmp_path: Path, frame_descriptions
):
    write_descriptions(tmp_path, frame_descriptions)
    assert read_descriptions(tmp_path) == frame_descriptions


def test_frame_paths_are_stored_relative_so_a_moved_library_still_resolves(
    tmp_path: Path, frame_descriptions
):
    original = tmp_path / "before"
    write_descriptions(original, frame_descriptions)
    raw = descriptions_path(original).read_text(encoding="utf-8")
    assert str(tmp_path) not in raw  # nothing machine-specific in the record

    moved = tmp_path / "elsewhere" / "after"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))

    read_back = read_descriptions(moved)
    assert read_back == frame_descriptions
    assert read_back is not None
    assert read_back[0].frame.path == Path(FRAMES_DIRNAME) / "t000012.jpg"
    assert (moved / read_back[0].frame.path).parent == moved / FRAMES_DIRNAME


def test_verbatim_ocr_survives_unescaped(tmp_path: Path):
    # `ensure_ascii=True` would round-trip fine and turn every non-Latin slide
    # into `\uXXXX` on disk -- which defeats the exact-match search that
    # separating `on_screen_text` from `description` was for.
    descriptions = [
        FrameDescription(
            frame=Frame(timestamp=12.0, path=Path("frames/t000012.jpg")),
            description="A slide in German.",
            on_screen_text="Systemübersicht — Fehlerbehandlung\n再試行",
            frame_type=FrameType.SLIDE,
        )
    ]
    write_descriptions(tmp_path, descriptions)

    raw = descriptions_path(tmp_path).read_text(encoding="utf-8")
    assert "Systemübersicht — Fehlerbehandlung" in raw
    assert "再試行" in raw
    assert "\\u" not in raw
    assert read_descriptions(tmp_path) == descriptions


def test_an_empty_stage_still_writes_a_readable_record(tmp_path: Path):
    write_descriptions(tmp_path, [])
    assert read_descriptions(tmp_path) == []  # not None: the stage did complete


def test_reading_an_absent_record_is_none_not_an_error(tmp_path: Path):
    assert read_descriptions(tmp_path) is None
    assert read_descriptions(tmp_path / "no-such-bundle") is None


def test_rewriting_replaces_the_previous_record(tmp_path: Path, frame_descriptions):
    write_descriptions(tmp_path, frame_descriptions)
    write_descriptions(tmp_path, frame_descriptions[:1])
    assert read_descriptions(tmp_path) == frame_descriptions[:1]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("not json", "{"),
        ("not an object", "[]"),
        ("no frames key", '{"images": []}'),
        ("frames is not a list", '{"frames": {}}'),
        ("entry is not an object", '{"frames": ["t000412.jpg"]}'),
        (
            "missing a key",
            '{"frames": [{"timestamp": "00:04:12", "filename": "t000412.jpg", '
            '"frame_type": "diagram", "description": "d"}]}',
        ),
        (
            "unknown frame_type",
            '{"frames": [{"timestamp": "00:04:12", "filename": "t000412.jpg", '
            '"frame_type": "montage", "description": "d", "on_screen_text": ""}]}',
        ),
        (
            "timestamp is not HH:MM:SS",
            '{"frames": [{"timestamp": "4:12", "filename": "t000412.jpg", '
            '"frame_type": "diagram", "description": "d", "on_screen_text": ""}]}',
        ),
        (
            "a field is not a string",
            '{"frames": [{"timestamp": "00:04:12", "filename": "t000412.jpg", '
            '"frame_type": "diagram", "description": 7, "on_screen_text": ""}]}',
        ),
        (
            "on_screen_text is null",
            '{"frames": [{"timestamp": "00:04:12", "filename": "t000412.jpg", '
            '"frame_type": "diagram", "description": "d", "on_screen_text": null}]}',
        ),
        (
            "filename is a path",
            '{"frames": [{"timestamp": "00:04:12", "filename": "../../etc/passwd", '
            '"frame_type": "diagram", "description": "d", "on_screen_text": ""}]}',
        ),
    ],
)
def test_an_unusable_record_reads_as_absent_and_never_raises(
    tmp_path: Path, name: str, text: str
):
    # `bundle.py`'s rule, applied to the fourth artifact: fail toward redoing
    # work. Re-running the describe stage costs money; trusting a record that
    # cannot be parsed costs correctness.
    path = descriptions_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    assert read_descriptions(tmp_path) is None, name


def test_one_bad_entry_invalidates_the_whole_record(tmp_path: Path, frame_descriptions):
    # Not a shorter list: a record whose job is to be complete must not come
    # back quietly missing a frame.
    write_descriptions(tmp_path, frame_descriptions)
    payload = json.loads(descriptions_path(tmp_path).read_text(encoding="utf-8"))
    payload["frames"][1]["frame_type"] = "montage"
    descriptions_path(tmp_path).write_text(json.dumps(payload), encoding="utf-8")

    assert read_descriptions(tmp_path) is None


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #


def test_the_stage_describes_and_then_writes(
    tmp_path: Path, video_meta, transcript: Transcript, frames_dir: Path
):
    """One entry per kept frame, `talking_head` included, end to end.

    IMPLEMENTATION.md asks for this on a fixture containing a talking head, so
    the fake types the second frame that way: the filter belongs to the notes
    stage's render step, and nothing between the vision call and the file may
    apply it.
    """
    frames = _real_frames(frames_dir, 5)
    talking_head_at = format_hhmmss(frames[1].timestamp)

    def respond(request: StructuredRequest) -> dict[str, str]:
        at = request.prompt.split("Frame timestamp: ")[1].split("\n")[0]
        if at == talking_head_at:
            return _response(frame_type="talking_head", on_screen_text="")
        return _response()

    client = FakeClient(structured_response_for=respond)

    returned = describe_stage(
        tmp_path,
        frames,
        transcript,
        video_meta,
        concurrency=3,
        client=client,
        model=MODEL,
        window_seconds=WINDOW,
    )

    on_disk = read_descriptions(tmp_path)
    assert on_disk is not None
    assert len(on_disk) == len(frames) == len(returned)
    assert [d.frame_type for d in on_disk][1] is FrameType.TALKING_HEAD
    assert [format_hhmmss(d.frame.timestamp) for d in on_disk] == [
        format_hhmmss(f.timestamp) for f in frames
    ]
    # The stage's own return value keeps the paths it was given; the file keeps
    # them relative to the bundle.
    assert returned[0].frame.path == frames[0].path
    assert on_disk[0].frame.path == Path(FRAMES_DIRNAME) / frames[0].path.name


def test_a_failed_stage_writes_no_record(
    tmp_path: Path, video_meta, transcript: Transcript, frames_dir: Path
):
    # D22: the artifact is written once, when the stage *completes*. A record
    # left behind by a stage that died is a resume point for work that was never
    # done.
    client = FakeClient(raise_on={2: LLMTruncatedError("hit max_tokens")})

    with pytest.raises(LLMTruncatedError):
        describe_stage(
            tmp_path,
            _real_frames(frames_dir, 4),
            transcript,
            video_meta,
            concurrency=2,
            client=client,
            model=MODEL,
            window_seconds=WINDOW,
        )

    assert read_descriptions(tmp_path) is None


# --------------------------------------------------------------------------- #
# The one test that spends money
# --------------------------------------------------------------------------- #


@pytest.mark.api
def test_prompt_caching_and_a_real_frame(video_meta, slide_image: Path):
    """IMPLEMENTATION.md's "verified, not assumed". Run with `-m api`.

    Two real calls with the same system prompt. The first writes the cache
    entry, the second should read it. A zero `cache_read_input_tokens` means the
    breakpoint is doing nothing because `SYSTEM_PROMPT` is under Sonnet 5's
    1024-token minimum cacheable prefix -- which is the expected outcome at
    ~700 tokens, and is a finding, not a bug to paper over. PROMPTS.md forbids
    padding the prompt to reach the threshold.

    Also the "one real frame returns a valid FrameDescription" criterion: the
    slide fixture has legible text, so `on_screen_text` should come back with it
    verbatim.
    """
    client = AnthropicClient()
    frame = Frame(timestamp=252.0, path=slide_image)
    window = "[00:04:12] The retry policy doubles the backoff on each attempt."

    first = describe_frame(frame, window, video_meta, client=client, model=MODEL)
    assert first.description
    assert isinstance(first.frame_type, FrameType)
    assert "backoff = 2 ** attempt" in first.on_screen_text

    request = StructuredRequest(
        model=MODEL,
        system=SYSTEM_PROMPT,
        prompt=user_message(frame, window, video_meta),
        schema=FRAME_SCHEMA,
        image=None,
    )
    second = client.structured(request)
    assert second.usage.cache_read_input_tokens > 0, (
        "the system prompt is under Sonnet 5's 1024-token minimum cacheable "
        "prefix, so the cache_control breakpoint is doing nothing. Do not pad "
        "prompt 1 to fix this (PROMPTS.md); record it and decide."
    )
