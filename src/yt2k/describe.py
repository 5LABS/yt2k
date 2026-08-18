"""Frame description -- the first billable stage (M6, SPEC stage 8).

One `claude-sonnet-5` call per kept frame, each carrying the frame image *and*
the transcript window covering its timestamp (D17), then one artifact:
`frames/descriptions.json`.

    kept   = frames.enforce_budget(frames.dedup(...), cfg.max_kept_frames)
    descs  = describe_all(kept, transcript, meta,
                          concurrency=cfg.frame_concurrency,
                          client=RetryingClient(inner=AnthropicClient()),
                          model=cfg.description_model,
                          window_seconds=cfg.transcript_window_seconds)
    write_descriptions(bundle, descs)

`describe_stage` does those last two as one call, because the stage is not
complete until the file is on disk and a stage output that a caller can forget
to write is not an output.

## The artifact is the point, not a side effect

`frames/descriptions.json` holds **every** kept frame -- including
`talking_head` frames and every frame the notes stage will decide not to embed
(D22). It is the exact-OCR search surface, it is what makes M7 resumable
without re-paying for vision, and it is what makes iterating on the chapter
prompt cost Opus calls only.

It is a **stage output, written once when the stage completes** -- not the
per-call result cache D19 rejected. The distinction is *when*: once, at the end
of a completed stage, versus incrementally per successful call. D19's cost is
still paid in full; a stage that dies partway re-runs every call.

The notes stage filters `talking_head` at render time, never at write time.
Applying that filter here is how the complete record quietly stops being
complete, so nothing in this module knows what the notes stage embeds.

## Three things that are silent when they are wrong

**No retry logic lives here.** `llm.RetryingClient` implements D19; this module
wraps whatever client it is given in one (`_retrying`, which does not
double-wrap) and never branches on an exception type. `LLMError.retryable` is
the only predicate, and it is the client's to read.

**The fan-out is released on the first call's first token, not on its
dispatch.** A cache entry is unreadable until the response that writes it has
begun streaming, so an unstaggered first batch of five all miss and all pay to
write it. The gate here opens on `on_first_token` -- or on the first call
finishing, so a first call that fails before streaming anything cannot hang the
stage. A stagger released on dispatch looks identical in every other respect
and shows up only on the bill; `FakeClient.warm_up_respected` is the assertion
that tells them apart.

**`max_kept_frames` is enforced before this module runs, and nothing here
re-implements or swallows it.** `frames.enforce_budget` raises; the orchestrator
turns that into `partial` at `Stage.FRAMES`. The cap only saves money if it
lands before the calls do.

## Prompt caching, measured rather than assumed

Every call carries the byte-identical `SYSTEM_PROMPT`, which is the precondition
for the `cache_control` breakpoint `llm.AnthropicClient` puts on it. Whether the
cache actually engages is an API fact, not a property of this module:
`SYSTEM_PROMPT` is ~2.8 kB, on the order of 700 tokens, and Sonnet 5's minimum
cacheable prefix is 1024 tokens. A breakpoint under that minimum silently does
nothing -- no error, just zeroes in `usage`. PROMPTS.md flags this and forbids
padding the prompt to reach the threshold, so the honest position is: expect the
cache to be doing nothing here until `tests/test_describe.py`'s `api`-marked
check says otherwise. The warm-up stagger costs one round trip per video either
way and is what makes the cache work the moment the prompt does cross the line.

## Prompt text

`SYSTEM_PROMPT`, `USER_TEMPLATE` and `FRAME_SCHEMA` are PROMPTS.md prompt 1
verbatim; `tests/test_describe.py` parses PROMPTS.md and compares, so the two
cannot drift. `PROMPT_VERSION` (`frame/1`) goes into provenance as a semantic
field, so editing the text without bumping the version makes bundles
unreproducible -- there is a digest test guarding exactly that.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from yt2k import ocr
from yt2k.bundle import DESCRIPTIONS_NAME, FRAMES_DIRNAME, atomic_write_text
from yt2k.llm import (
    DEFAULT_EFFORT,
    Image,
    LLMClient,
    OnFirstToken,
    RetryingClient,
    StructuredRequest,
)
from yt2k.types import Frame, FrameDescription, FrameType, Transcript, VideoMeta

__all__ = [
    "DESCRIPTIONS_NAME",
    "FRAME_SCHEMA",
    "NO_SPEECH_MARKER",
    "PROMPT_VERSION",
    "SYSTEM_PROMPT",
    "USER_TEMPLATE",
    "describe_all",
    "OcrUnavailable",
    "describe_frame",
    "ocr_only",
    "describe_stage",
    "descriptions_path",
    "format_hhmmss",
    "parse_hhmmss",
    "read_descriptions",
    "transcript_window",
    "user_message",
    "write_descriptions",
]

#: The name in provenance (`prompt_versions["frame"]`), and a semantic field
#: (D21): a prompt rewrite marks every existing bundle stale exactly as a model
#: change does. Bump this *and* `config.DEFAULT_PROMPT_VERSIONS` together with
#: any edit to the text below, or bundles stop being reproducible from their own
#: provenance.
PROMPT_VERSION = "frame/1"

#: PROMPTS.md prompt 1, system prompt, verbatim. Do not reword in place -- see
#: `PROMPT_VERSION`.
SYSTEM_PROMPT = """You describe single frames extracted from a video, for a knowledge base that
will be searched later by people who have not watched the video.

Your description is what makes this frame findable. Nobody searching the
knowledge base sees the image — they see your words. Write so that someone
reading only your description knows what the frame contained and why it was
worth keeping.

You will receive one frame and the transcript of what is being said at that
moment in the video. Use the transcript to explain the frame's ROLE, not to
describe things the frame does not show. If the speaker is discussing retry
logic and the frame shows a flowchart, the useful description says which part
of the retry path the flowchart depicts — not "a flowchart with three boxes".
Never state something as visible in the frame because the transcript mentions
it; if it is not on screen, it does not belong in the description.

Return three fields.

description
  Prose. What the frame shows and what it contributes at this point in the
  video. Be concrete and technical: name what is actually pictured — the
  specific components, the axes of the chart, the structure of the code. Skip
  visual styling, colours, fonts, and layout unless they carry meaning. If the
  frame shows nothing of substance, say so plainly in one sentence rather than
  inventing significance. Write in English regardless of the video's language.

on_screen_text
  Every word legible in the frame, transcribed EXACTLY as written. Do not
  translate it, correct its spelling, expand its abbreviations, or tidy its
  formatting — this field exists so that slide text, code, error messages, and
  identifiers can be found by exact search. Preserve line structure where it is
  meaningful, as in code. If the frame contains no legible text, return an
  empty string. Never summarise this field; summary belongs in description.

frame_type
  One of:
    slide        — presentation slide, title card, bulleted content
    code         — source code, terminal output, configuration, logs
    diagram      — architecture diagram, flowchart, chart, graph, table
    ui           — application or website interface being demonstrated
    talking_head — a person on camera with no substantive visual content
    other        — anything else

Two rules that matter more than they look:

Accuracy beats completeness. If text is too small or blurred to read with
confidence, omit it rather than guessing. A plausible-looking wrong identifier
in on_screen_text is worse than a missing one, because it will be searched for
and trusted.

You are not deciding whether this frame is kept. That decision was already made
before you saw it. Describe what you are given, including frames that turn out
to be unremarkable.
"""

#: PROMPTS.md prompt 1, user message, verbatim. The image block goes ahead of
#: it; `llm.StructuredRequest` puts it there.
USER_TEMPLATE = """Video: {title}
Channel: {channel}
Frame timestamp: {frame_hhmmss}

Transcript around this moment:
{transcript_window}
"""

#: What a frame with no speech around it gets instead of an empty section.
#: PROMPTS.md substitutes `{transcript_window}` and says nothing about the empty
#: case; a blank heading reads as a broken prompt, and this reads as a fact
#: about the video. It is data, not prompt text, so it does not touch
#: `PROMPT_VERSION`.
NO_SPEECH_MARKER = "(no speech at this point in the video)"

#: PROMPTS.md prompt 1, output schema. The enum is derived from `FrameType` so a
#: member added to the type cannot silently be un-requestable; the test file
#: compares the whole thing against PROMPTS.md and checks the system prompt
#: still documents every member.
FRAME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "on_screen_text": {"type": "string"},
        "frame_type": {"type": "string", "enum": [t.value for t in FrameType]},
    },
    "required": ["description", "on_screen_text", "frame_type"],
    "additionalProperties": False,
}

#: SPEC's fourth bundle artifact, inside `frames/` beside the images it
#: describes.
# DESCRIPTIONS_NAME is defined in bundle.py, which owns the bundle layout, and
# re-exported here because this is the module that writes the file.

_HHMMSS = re.compile(r"^(\d{2,}):([0-5]\d):([0-5]\d)$")

#: Every key of a `descriptions.json` entry, in SPEC's order. `_entry` writes
#: them and `read_descriptions` requires them; one tuple so the two halves of
#: the record cannot drift.
_ENTRY_KEYS = ("timestamp", "filename", "frame_type", "description", "on_screen_text")


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


def format_hhmmss(seconds: float) -> str:
    """`00:04:12`. Zero-padded, hours always present (PROMPTS.md).

    `MM:SS` is ambiguous past the one-hour mark and does not line up with the
    `t<HHMMSS>` frame filenames the notes link to. Rounds to the nearest second,
    the same way `frames.frame_filename` does, so a frame's timestamp and its
    filename never disagree.
    """
    total = int(round(seconds))
    if total < 0:
        raise ValueError(f"timestamp cannot be negative, got {seconds}")
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


def parse_hhmmss(text: str) -> float:
    """Inverse of `format_hhmmss`. Raises `ValueError` on anything else.

    Whole seconds in, whole seconds out: the recorded resolution is the
    filename's resolution, which is what SPEC's `descriptions.json` block shows.
    """
    match = _HHMMSS.match(text.strip())
    if match is None:
        raise ValueError(f"not an HH:MM:SS timestamp: {text!r}")
    hours, minutes, secs = (int(part) for part in match.groups())
    return float(hours * 3600 + minutes * 60 + secs)


# --------------------------------------------------------------------------- #
# The transcript window (D17)
# --------------------------------------------------------------------------- #


def transcript_window(
    transcript: Transcript, timestamp: float, window_seconds: int
) -> str:
    """The transcript spanning `window_seconds` either side of `timestamp`.

    Verbatim and in the source language (PROMPTS.md): this is what stops the
    description being "a diagram with three boxes", and translating or
    paraphrasing it would defeat that. Segments are included whole when they
    *overlap* the window rather than only when they fall inside it, so a
    sentence straddling the boundary arrives complete instead of cut.

    Returns `NO_SPEECH_MARKER` when nothing overlaps -- a frame during silence
    is a real case, and an empty section in the prompt reads as a bug.
    """
    if window_seconds < 1:
        raise ValueError(f"window_seconds must be >= 1, got {window_seconds}")
    low = timestamp - window_seconds
    high = timestamp + window_seconds
    lines = [
        f"[{format_hhmmss(segment.start)}] {segment.text.strip()}"
        for segment in transcript.segments
        if segment.end >= low and segment.start <= high
    ]
    return "\n".join(lines) if lines else NO_SPEECH_MARKER


def user_message(frame: Frame, window: str, meta: VideoMeta) -> str:
    """PROMPTS.md's user message for one frame, image block excluded."""
    return USER_TEMPLATE.format(
        title=meta.ref.title,
        channel=meta.ref.channel,
        frame_hhmmss=format_hhmmss(frame.timestamp),
        transcript_window=window,
    )


# --------------------------------------------------------------------------- #
# One frame
# --------------------------------------------------------------------------- #


def _retrying(client: LLMClient) -> LLMClient:
    """`client` with D19's retry around it, wrapping at most once.

    Retry lives in `llm.RetryingClient` and nowhere else. Wrapping here means a
    caller that hands over a bare `AnthropicClient` still gets the retry SPEC
    requires; the `isinstance` check means a caller that already wrapped one --
    every test that wants to control the backoff sleep does -- does not silently
    get nine attempts instead of three.
    """
    return client if isinstance(client, RetryingClient) else RetryingClient(inner=client)


def describe_frame(
    frame: Frame,
    window: str,
    meta: VideoMeta,
    *,
    client: LLMClient,
    model: str,
    effort: str = DEFAULT_EFFORT,
    on_first_token: OnFirstToken | None = None,
) -> FrameDescription:
    """One vision call. Returns the frame's description, or raises `LLMError`.

    `client` and `model` are keyword-only additions to IMPLEMENTATION.md's
    signature, and both are required rather than defaulted: a default client
    would make an accidental real call possible from a test, and a default model
    would let a caller ignore `Config.description_model` while provenance
    happily recorded it. Neither failure is visible in the output.

    The image is read from `frame.path` as given, so pass the path the frames
    stage produced. Paths only become bundle-relative on the way into
    `descriptions.json`.

    Every error the client raises propagates. Retry has already happened inside
    it (`_retrying`); a frame that still fails has exhausted its attempts and
    the stage is over.
    """
    request = StructuredRequest(
        model=model,
        system=SYSTEM_PROMPT,
        prompt=user_message(frame, window, meta),
        schema=FRAME_SCHEMA,
        image=Image.from_path(frame.path),
        effort=effort,
    )
    response = _retrying(client).structured(request, on_first_token=on_first_token)
    data = response.data
    # The client validated `data` against `FRAME_SCHEMA` before returning it, so
    # a missing key or an unknown frame_type cannot reach here without the
    # validation having been disabled. Both would raise loudly if it were.
    return FrameDescription(
        frame=frame,
        description=data["description"],
        on_screen_text=data["on_screen_text"],
        frame_type=FrameType(data["frame_type"]),
    )


# --------------------------------------------------------------------------- #
# The fan-out
# --------------------------------------------------------------------------- #


def describe_all(
    frames: list[Frame],
    transcript: Transcript,
    meta: VideoMeta,
    *,
    concurrency: int,
    client: LLMClient,
    model: str,
    window_seconds: int,
    effort: str = DEFAULT_EFFORT,
) -> list[FrameDescription]:
    """Describe every frame, bounded-parallel, warm-up first (D20).

    Returns one `FrameDescription` per input frame, in input order -- never a
    shorter list. A frame whose call exhausts its retries raises, because a
    partial description set written as if it were complete is the failure this
    project exists to avoid.

    Ordering, which is the part that is easy to get wrong invisibly:

    1. The first frame is dispatched **alone**. Its call runs inside the same
       pool, so the bound counts it and the fan-out cannot momentarily reach
       `concurrency + 1`.
    2. The remaining frames are released once that call's **first token**
       arrives -- not when it was dispatched, and not when it finished. A cache
       entry becomes readable when the response that writes it starts
       streaming.
    3. If the first call fails before streaming anything, the gate opens anyway
       (so nothing hangs) and the failure is raised **before** any other call is
       dispatched. A first frame that fails non-retryably means the rest would
       fail identically, and there is no reason to buy fifty more of the same
       answer.

    On any failure, futures that have not started are cancelled. Calls already
    in flight are paid for and are allowed to finish; there is no way to unspend
    them.

    `window_seconds`, `client` and `model` are required keyword-only additions
    to IMPLEMENTATION.md's signature for the reasons `describe_frame` gives --
    `window_seconds` most of all, because it is a *semantic* provenance field
    and a default here would silently describe frames with a window that
    provenance does not record.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if not frames:
        # No frames, no calls, no artifact-shaped surprises. A video whose dedup
        # kept nothing is legal.
        return []

    inner = _retrying(client)
    results: list[FrameDescription | None] = [None] * len(frames)
    gate = threading.Event()

    def run(index: int) -> None:
        frame = frames[index]
        window = transcript_window(transcript, frame.timestamp, window_seconds)
        results[index] = describe_frame(
            frame,
            window,
            meta,
            client=inner,
            model=model,
            effort=effort,
            # Only the warm-up call's first token opens the gate. Later calls
            # pass no callback: firing it again would be harmless here and
            # misleading everywhere else.
            on_first_token=gate.set if index == 0 else None,
        )

    with ThreadPoolExecutor(
        max_workers=concurrency, thread_name_prefix="yt2k-describe"
    ) as pool:
        warm_up = pool.submit(run, 0)
        # Belt and braces against a first call that raises before it streams
        # anything: without this the stage would wait on a token that is never
        # coming.
        warm_up.add_done_callback(lambda _future: gate.set())
        gate.wait()
        warm_up_error = warm_up.exception() if warm_up.done() else None
        if warm_up_error is not None:
            raise warm_up_error

        pending: list[Future[None]] = [warm_up]
        pending += [pool.submit(run, index) for index in range(1, len(frames))]
        try:
            for future in as_completed(pending):
                future.result()
        except BaseException:
            for future in pending:
                future.cancel()
            raise

    if any(description is None for description in results):  # pragma: no cover
        raise RuntimeError(
            "describe_all finished with an undescribed frame; this is a bug -- "
            "every failure path above raises rather than returning a short list"
        )
    return [description for description in results if description is not None]


# --------------------------------------------------------------------------- #
# The artifact
# --------------------------------------------------------------------------- #


def descriptions_path(bundle: Path) -> Path:
    """`<bundle>/frames/descriptions.json` (SPEC, "Bundle layout")."""
    return bundle / FRAMES_DIRNAME / DESCRIPTIONS_NAME


def _entry(description: FrameDescription) -> dict[str, Any]:
    """SPEC's `frames/descriptions.json` entry shape, key order included.

    The frame is stored as a bare `filename` -- relative to the `frames/`
    directory the file itself lives in, which is what lets a bundle be moved or
    a library renamed without every path in it going stale.
    """
    values = (
        format_hhmmss(description.frame.timestamp),
        description.frame.path.name,
        description.frame_type.value,
        description.description,
        description.on_screen_text,
    )
    return dict(zip(_ENTRY_KEYS, values, strict=True))


def write_descriptions(bundle: Path, descs: list[FrameDescription]) -> None:
    """Write the stage's complete record. Once, when the stage has finished.

    Every kept frame goes in, `talking_head` and all (D22). Nothing in this
    function knows which frames the notes stage will embed, and that is the
    point: filtering at write time is how the complete record stops being
    complete, and it is invisible afterwards because the file still looks
    well-formed.

    Written atomically, so a crash mid-write cannot leave a half-parsed record
    where a complete one used to be, and with `ensure_ascii=False`: escaping
    non-Latin OCR into `\\uXXXX` would round-trip fine and destroy the
    exact-match search this artifact exists for.
    """
    payload = {"frames": [_entry(description) for description in descs]}
    atomic_write_text(
        descriptions_path(bundle),
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def read_descriptions(bundle: Path) -> list[FrameDescription] | None:
    """The stage's record, or `None` if there is not a usable one.

    M7's input (SPEC stage 9): the notes stage reads this rather than taking
    M6's return value, which is what makes a prompt rewrite cost Opus calls only
    and what lets a video that died in synthesis resume without re-describing a
    single frame.

    Never raises -- absent, unreadable, not JSON, wrong shape and *one* bad
    entry all read as `None`, the same rule `bundle.py` applies to frontmatter.
    Fail toward redoing work: re-running the describe stage costs money, and
    returning the entries that happened to parse would silently drop frames from
    a record whose whole job is to be complete.

    Frame paths come back relative to the bundle (`frames/t000412.jpg`), which
    is how `tests/conftest.py`'s `frame_descriptions` fixture spells them and
    how a description list survives the bundle being moved.
    """
    try:
        raw = descriptions_path(bundle).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        return None

    descriptions: list[FrameDescription] = []
    for entry in payload["frames"]:
        if not isinstance(entry, dict):
            return None
        try:
            values = [entry[key] for key in _ENTRY_KEYS]
            if not all(isinstance(value, str) for value in values):
                # A number where a description belongs is not this tool's
                # output, and `str()`-ing it would launder a broken record into
                # a plausible one.
                return None
            timestamp, filename, frame_type, description, on_screen_text = values
            if not filename or "/" in filename or filename in {".", ".."}:
                # A path where a filename belongs is not a record this tool
                # wrote, and resolving it would read outside `frames/`.
                return None
            descriptions.append(
                FrameDescription(
                    frame=Frame(
                        timestamp=parse_hhmmss(timestamp),
                        path=Path(FRAMES_DIRNAME) / filename,
                    ),
                    description=description,
                    on_screen_text=on_screen_text,
                    frame_type=FrameType(frame_type),
                )
            )
        except (KeyError, TypeError, ValueError):
            # A missing key, a timestamp that is not HH:MM:SS, a `frame_type`
            # this version does not know. All of them mean the file cannot be
            # trusted to be the complete record it claims to be.
            return None
    return descriptions


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #


class OcrUnavailable(Exception):
    """Frame interpretation is off and Vision cannot run either.

    Fatal for the frame stage rather than silent: with interpretation off,
    on-screen text is the *only* record a frame gets, so failing here would
    write a `descriptions.json` full of empty entries that looks like a
    video with no text on screen. A bundle that says nothing is
    indistinguishable from a bundle that found nothing.
    """


def ocr_only(frames: list[Frame]) -> list[FrameDescription]:
    """Every kept frame, described by Apple Vision alone. No model, no cost.

    The interpreting stage is off by default (`Config.interpret_frames`).
    What a paid call bought was a prose `description` and a `frame_type`
    judgement; what it cost was ~$0.28 and 15-55 seconds *per frame*, most
    of it spent generating a verbatim transcription that `ocr.extract` does
    in 163ms for nothing.

    So the record keeps what can be had exactly and drops what cannot:

    * `on_screen_text` -- Vision's output, deterministic and free;
    * `description` -- empty. Nothing here invents one, because a made-up
      description is worse than an absent one: it reads as authoritative
      and nothing marks it as a guess;
    * `frame_type` -- `OTHER` for every frame. Classification is a judgement
      about meaning and there is no judge in this path. A heuristic on text
      density would produce a plausible-looking label that is wrong often
      enough to mislead, which is the failure mode this project keeps
      choosing against.

    The frames go into `notes.md` as references with their timestamps and
    text, for a reader to pick from. A human choosing which frames matter
    is the same judgement the model was being paid for, made by someone who
    knows what they are looking for.

    Returns one entry per input frame, in order, whether or not it had text:
    a frame with no text is still a frame someone may want to look at.
    """
    if not ocr.available():
        raise OcrUnavailable(
            "frame interpretation is off, so on-screen text is the only "
            "record a frame gets -- and OCR is unavailable: "
            f"{ocr.unavailable_reason()}"
        )
    results: list[FrameDescription] = []
    for frame in frames:
        found = ocr.extract(frame.path, language_correction=False)
        results.append(
            FrameDescription(
                frame=frame,
                description="",
                on_screen_text=found.text if found else "",
                frame_type=FrameType.OTHER,
            )
        )
    return results


def describe_stage(
    bundle: Path,
    frames: list[Frame],
    transcript: Transcript,
    meta: VideoMeta,
    *,
    concurrency: int,
    client: LLMClient,
    model: str,
    window_seconds: int,
    interpret: bool = True,
) -> list[FrameDescription]:
    """`describe_all` then `write_descriptions`, as one call.

    Not in IMPLEMENTATION.md's M6 block, and additive: SPEC says "the stage is
    not complete until that file is on disk", and an orchestrator that calls
    `describe_all` and forgets `write_descriptions` produces a bundle that looks
    finished, cost full price, and left the search surface and the M7 resume
    point in memory. One call cannot be half-wired.

    Returns what `describe_all` returned, so a caller that wants the
    descriptions in memory as well does not have to read them back.
    """
    if interpret:
        descriptions = describe_all(
            frames,
            transcript,
            meta,
            concurrency=concurrency,
            client=client,
            model=model,
            window_seconds=window_seconds,
        )
    else:
        descriptions = ocr_only(frames)
    write_descriptions(bundle, descriptions)
    return descriptions
