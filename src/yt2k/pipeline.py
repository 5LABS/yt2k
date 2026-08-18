"""Stage 1 to stage 10, wired together — M8.

Every other module is a stage that knows how to do one thing and nothing about
what runs before or after it. This is the file that knows the order, owns the
temp directory across transcription and frame sampling, decides what a failure
means, and is the only place that writes `status: complete`.

Three obligations live here and nowhere else.

**`pending.json` is opened before the first video starts.** `ingest` calls
`state.open_queue` with the whole filtered work list up front and
`state.clear_entry` as each video completes, so a hard kill leaves an entry with
`failed_stage: None` rather than nothing at all. Recording only handled failures
would mean the crash — the case most likely to lose work — records nothing.

**The media temp directory spans transcribe and frames, and closes before the
first paid call.** `fetched_media` is held open across both stages and released
before `describe`, because vision and synthesis work from the bundle and the
multi-gigabyte download is dead weight by then. It is removed on every exit
path, by handle, and nothing already written into the bundle is ever inside it.

**No failure produces a bundle the guard reads as complete.** Everything else in
this system is recoverable by re-running the same URL; that one silently puts a
hole in the library that nothing reports. `_failure` marks the bundle `partial`
on every path out, including a failure in `finalize` *after* `mark_complete` has
run — where the conservative answer is to un-complete a bundle that really was
finished rather than to risk the other direction.

One consequence of being the file that knows the order: **a video with no
chapters is refused before the download**, not at stage 9 where the missing
segmentation prompt would actually be reached. `notes.segment_transcript` raises
because PROMPTS.md does not contain that prompt; discovering it after
transcribing, sampling and describing would turn a known gap into a bill for
work that is thrown away. The chapter list is known at stage 3, so that is where
it is checked — recorded as `failed_stage: notes`, because notes is the stage
that cannot run.

## What a resumed run does not repeat

A retry re-runs `ingest_video` from the top, and the bundle on disk decides how
much of it actually executes (SPEC, "Media fetch contract" — accepted cost):

* `frames/descriptions.json` present and readable → resume at `notes`. That file
  is written once, atomically, when the describe stage has fully succeeded, so
  its presence proves the stage finished. **Zero vision calls, no download, no
  metadata fetch.**
* transcript present and the bundle's recorded `failed_stage` is `describe` →
  resume at `describe` from the frames already in the bundle. Frames have no
  artifact of their own to prove the stage completed, so the recorded
  `failed_stage` is what says it did, cross-checked against `frame_count`.
* anything else — including a crash that recorded no stage — re-runs from
  `media`. Re-downloading is the accepted cost; guessing that a half-written
  frame set is complete is not.

A resumed video takes its metadata from its own frontmatter rather than
re-fetching it: the bundle already describes the video it holds, and a video
deleted from YouTube after transcription must not be able to block work that has
already been paid for.

`--force` turns all of that off. It means "reprocess this", and a forced run
that resumed from disk would re-synthesize the notes of a bundle whose
transcript and frames are exactly what the user asked to have rebuilt.

## Seams

Every effect on the world outside the library root goes through `Runtime`, whose
defaults are the real functions. It exists so the failure paths — which is all of
this module that matters — can be tested with faults injected at each stage
without a network, a GPU, or a key. Production calls `ingest(url, cfg)` and gets
the defaults.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from yt2k import TOOL_VERSION, state, vault
from yt2k.bundle import (
    FRAMES_DIRNAME,
    TRANSCRIPT_NAME,
    BundleError,
    atomic_write_text,
    bundle_path,
    is_processed,
    mark_complete,
    mark_partial,
    read_frontmatter,
    render_frontmatter,
    write_frontmatter,
)
from yt2k.captions import CaptionsError, CaptionsToolNotFound, vocabulary_prompt
from yt2k.describe import (
    PROMPT_VERSION as FRAME_PROMPT_VERSION,
)
from yt2k.describe import (
    describe_stage,
    descriptions_path,
    read_descriptions,
)
from yt2k.frames import (
    FrameBudgetExceeded,
    FrameSamplingError,
    dedup,
    enforce_budget,
    sample,
)
from yt2k.llm import AnthropicClient, LLMClient, RetryingClient
from yt2k.media import Media, MediaError, MediaToolNotFound, extract_audio, fetched_media
from yt2k.metadata import MetadataError, fetch_meta
from yt2k.notes import (
    CHAPTER_PROMPT_VERSION,
    TLDR_PROMPT_VERSION,
    SegmentationUnavailable,
    synthesize,
    write_notes,
)
from yt2k.resolve import YtdlpError, resolve
from yt2k.transcribe import (
    WhisperFailed,
    WhisperNotFound,
    WhisperOutputError,
    WhisperVersionError,
    transcribe,
    whisper_version,
)
from yt2k.types import (
    BundleStatus,
    Config,
    Frame,
    FrameDescription,
    Frontmatter,
    IngestResult,
    RunReport,
    Segment,
    Stage,
    Transcript,
    VideoMeta,
    VideoRef,
)

__all__ = [
    "DEFAULT_TMP_ROOT",
    "PromptVersionMismatch",
    "Runtime",
    "ingest",
    "ingest_video",
    "parse_transcript",
    "read_transcript",
    "render_transcript",
]


#: Per-video media directories are created under here — outside the library root
#: (SPEC stage 5), so a half-finished download can never be mistaken for bundle
#: content and cleanup can never walk into one.
DEFAULT_TMP_ROOT = Path(tempfile.gettempdir()) / "yt2k"

#: SPEC's `transcript.md` line: `**[00:04:12]** Wir schauen uns...`. One segment
#: per line, blank-line separated so each renders as its own paragraph rather
#: than the whole transcript collapsing into one.
_TRANSCRIPT_LINE = re.compile(r"^\*\*\[(\d{2,}):([0-5]\d):([0-5]\d)\]\*\*[ \t]+(.+)$")

#: A `t<HHMMSS>.jpg` frame in a bundle, as `frames.frame_filename` writes it.
_FRAME_NAME = re.compile(r"^t(\d{2,})([0-5]\d)([0-5]\d)\.jpg$")

#: Recorded `failed_stage` values that mean the frame stage got as far as
#: putting its complete output in the bundle. Frames are the one stage with no
#: artifact of their own to prove they finished — `descriptions.json` proves
#: `describe`, a transcript body proves `transcribe` — so this is what
#: distinguishes "kept zero frames" from "died before writing any".
_FRAMES_COMPLETE = frozenset({Stage.DESCRIBE, Stage.NOTES, Stage.FINALIZE})

#: Failures of the machine rather than of a video: every remaining video would
#: fail the same way, so the run aborts instead of recording two hundred
#: identical per-video failures (SPEC, "Failure taxonomy", Fatal).
_FATAL_ERRORS = (
    WhisperNotFound,
    WhisperVersionError,
    MediaToolNotFound,
    CaptionsToolNotFound,
)

#: Stages a video may be retried at within a run (D14). All of them are unpaid:
#: a second attempt costs bandwidth and local compute. `describe` and `notes`
#: are deliberately absent — per-call retry with backoff is `RetryingClient`'s
#: job (D19), and a call that has exhausted it has already been paid for three
#: times. Re-running an 80-frame stage automatically would quadruple that bill
#: without being asked.
_RETRY_STAGES = frozenset(
    {Stage.METADATA, Stage.CAPTIONS, Stage.MEDIA, Stage.TRANSCRIBE, Stage.FRAMES}
)

#: Transient failures: a network reset, a 5xx, an ffmpeg that fell over on a
#: truncated download. Worth exactly one more attempt.
_TRANSIENT_ERRORS = (
    YtdlpError,
    MediaError,
    CaptionsError,
    WhisperFailed,
    WhisperOutputError,
    FrameSamplingError,
    OSError,
)

#: Permanent, whatever their base class says. `MetadataError` is a `YtdlpError`
#: subclass and is what a private or deleted video looks like; `FrameBudgetExceeded`
#: fails identically until somebody changes a threshold, which is a decision to
#: make and not a condition to retry into.
_PERMANENT_ERRORS = (MetadataError, FrameBudgetExceeded)


# --------------------------------------------------------------------------- #
# transcript.md
# --------------------------------------------------------------------------- #
#
# No module owns this document's *body*: `transcribe.py` returns a `Transcript`
# and `bundle.py` owns the frontmatter block, but nothing renders one to
# markdown or reads one back. It lands here because the orchestrator is what
# holds both halves — and reading it back is what makes a resumed run able to
# synthesize notes without re-transcribing.


def render_transcript(transcript: Transcript) -> str:
    """SPEC's `transcript.md` body: verbatim, source language, one line each.

    Timestamps are `HH:MM:SS` like every other timestamp this tool writes, and
    at the same whole-second resolution as `frames.frame_filename`, so a
    transcript line and the frame beside it agree.

    Whitespace inside a segment is collapsed. One segment is one line: a
    transcriber that returned an embedded newline would otherwise write a line
    with no timestamp, which `parse_transcript` cannot attribute to anything and
    would silently drop on the way back in.
    """
    return "\n\n".join(
        f"**[{_hhmmss(segment.start)}]** {' '.join(segment.text.split())}"
        for segment in transcript.segments
        if segment.text.strip()
    )


def parse_transcript(text: str, *, language: str) -> Transcript | None:
    """The inverse, over a document body. `None` when there is nothing in it.

    Whole seconds in and whole seconds out; `end` is the next segment's start
    (the last runs to its own start), since the file records one timestamp per
    line. Nothing downstream of a resume reads `end` — `notes.chapter_transcript`
    assigns segments by their start — and inventing a duration would be worse
    than the flat one.

    `None` rather than an empty `Transcript` for a body with no transcript
    lines: `bundle.write_frontmatter` creates `transcript.md` with an empty body
    whenever a bundle needs somewhere to keep its status, and that file must not
    be mistaken for a transcription that succeeded and heard nothing.
    """
    starts: list[tuple[float, str]] = []
    for line in text.splitlines():
        match = _TRANSCRIPT_LINE.match(line.strip())
        if match is None:
            continue
        hours, minutes, seconds, spoken = match.groups()
        starts.append((int(hours) * 3600 + int(minutes) * 60 + int(seconds), spoken.strip()))
    if not starts:
        return None
    segments = [
        Segment(
            start=float(start),
            end=float(starts[index + 1][0] if index + 1 < len(starts) else start),
            text=spoken,
        )
        for index, (start, spoken) in enumerate(starts)
    ]
    return Transcript(language=language, segments=segments)


def read_transcript(bundle: Path) -> Transcript | None:
    """The bundle's transcript, or `None` if it does not have a usable one.

    Never raises. The language comes from the frontmatter, which records the
    language whisper *detected* (SPEC's frontmatter block: `language: de  #
    detected source language`) — see `_ingest_once`, which overwrites the
    metadata language with it once transcription has answered.
    """
    frontmatter = read_frontmatter(bundle)
    if frontmatter is None:
        return None
    try:
        text = (bundle / TRANSCRIPT_NAME).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):  # pragma: no cover -- frontmatter just read it
        return None
    return parse_transcript(text, language=frontmatter.meta.language)


def _hhmmss(seconds: float) -> str:
    total = max(int(round(seconds)), 0)
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


# --------------------------------------------------------------------------- #
# The seam
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _default_client() -> LLMClient:
    """The production client, with D19's retry already around it.

    Constructing it costs nothing and needs no credential — the SDK client
    underneath is built on first use — so a run that skips every video, or a
    dry run, never touches the API even though it holds one of these.
    """
    return RetryingClient(inner=AnthropicClient())


@dataclass(frozen=True)
class Runtime:
    """Everything the pipeline does that is not a read or a write in the library.

    The defaults are the real stages; a test replaces the ones it wants to fail.
    A dataclass rather than a pile of keyword arguments because the failure-path
    tests inject at several stages at once, and because the list of things this
    module can do to the outside world is worth being able to read in one place.
    """

    resolve: Callable[[str], list[VideoRef]] = resolve
    fetch_meta: Callable[[VideoRef], VideoMeta] = fetch_meta
    vocabulary_prompt: Callable[..., str | None] = vocabulary_prompt
    whisper_version: Callable[[Path], str] = whisper_version
    open_media: Callable[..., AbstractContextManager[Media]] = fetched_media
    extract_audio: Callable[[Media], Path] = extract_audio
    transcribe: Callable[..., Transcript] = transcribe
    sample: Callable[[Path, float, Path], list[Frame]] = sample
    dedup: Callable[[list[Frame], int], list[Frame]] = dedup
    describe: Callable[..., list[FrameDescription]] = describe_stage
    synthesize: Callable[..., str] = synthesize
    client: LLMClient = field(default_factory=_default_client)
    now: Callable[[], datetime] = _utcnow
    tmp_root: Path = DEFAULT_TMP_ROOT


# --------------------------------------------------------------------------- #
# Bundle helpers
# --------------------------------------------------------------------------- #


def _resume_target(root: Path, video_id: str, default: Path) -> Path:
    """Where this video's work in progress already is, if anywhere.

    A partial bundle is not in `index.json` — partials are deliberately not
    indexed, or the guard would skip them — so the queue is the only record of
    where an interrupted attempt put its files. Without this, a video whose
    title was edited between runs would resume into a second directory and
    re-transcribe work that is already on disk.

    The candidate has to actually be this video's bundle: a queue entry naming a
    directory that is now some other video's is ignored rather than written into.
    """
    for entry in state.load_pending(root):
        if entry.ref.video_id != video_id:
            continue
        frontmatter = read_frontmatter(entry.bundle_path)
        if frontmatter is not None and frontmatter.meta.ref.video_id == video_id:
            return entry.bundle_path
    return default


def _frames_on_disk(bundle: Path) -> list[Frame]:
    """The kept frames a previous run persisted, in timestamp order.

    Only `t<HHMMSS>.jpg` files: `descriptions.json` lives in the same directory,
    and so does anything a user dropped there.
    """
    directory = bundle / FRAMES_DIRNAME
    if not directory.is_dir():
        return []
    found: list[Frame] = []
    for path in sorted(directory.iterdir()):
        match = _FRAME_NAME.match(path.name)
        if match is None:
            continue
        hours, minutes, seconds = (int(part) for part in match.groups())
        found.append(Frame(timestamp=float(hours * 3600 + minutes * 60 + seconds), path=path))
    return sorted(found, key=lambda frame: frame.timestamp)


def _atomic_copy(source: Path, target: Path) -> None:
    """Copy bytes into place so a crash cannot leave a half-written frame.

    A truncated JPEG in `frames/` is worse than a missing one: it is still a
    file, so a resumed run counts it, and it is still an image, so the vision
    call describes whatever survived.
    """
    descriptor, temporary_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(source.read_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _persist_frames(bundle: Path, kept: list[Frame]) -> list[Frame]:
    """Copy the kept frames out of the temp directory into the bundle.

    Sampling writes *every* frame, and dedup throws most of them away; both
    happen in the media temp directory so that the bundle only ever contains the
    frames that were kept. Copied rather than moved because the temp directory
    is routinely on a different filesystem from the library.

    Frames from an earlier attempt that this one did not keep are removed — a
    lower `dhash_threshold` would otherwise leave the old set interleaved with
    the new one, and `frame_count` would describe neither.
    """
    directory = bundle / FRAMES_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    wanted = {frame.path.name for frame in kept}
    for existing in directory.iterdir():
        if _FRAME_NAME.match(existing.name) and existing.name not in wanted:
            existing.unlink()
    persisted: list[Frame] = []
    for frame in kept:
        target = directory / frame.path.name
        _atomic_copy(frame.path, target)
        persisted.append(replace(frame, path=target))
    return persisted


def _write_transcript(bundle: Path, transcript: Transcript, frontmatter: Frontmatter) -> None:
    """Put `transcript.md` in the bundle: the frontmatter block, then the body.

    This is the point the bundle acquires a status of its own — `partial`, with
    no `failed_stage`, meaning "started, nothing has failed yet" — and the point
    the expensive local work becomes something a later cheap failure cannot
    lose.

    Any `descriptions.json` from an earlier attempt is removed first. It
    describes frames sampled from a transcription that is being replaced, and
    leaving it would let the next run resume at `notes` against a frame set that
    no longer exists.
    """
    bundle.mkdir(parents=True, exist_ok=True)
    descriptions_path(bundle).unlink(missing_ok=True)
    body = render_transcript(transcript)
    atomic_write_text(bundle / TRANSCRIPT_NAME, f"{render_frontmatter(frontmatter)}\n{body}\n")


# --------------------------------------------------------------------------- #
# One video
# --------------------------------------------------------------------------- #


def _error_text(exc: BaseException) -> str:
    """What goes in `pending.json`'s `error` and in `IngestResult.error`."""
    message = str(exc).strip() or exc.__class__.__name__
    return f"{exc.__class__.__name__}: {message}"


def _mark_partial(bundle: Path, stage: Stage) -> BundleStatus | None:
    """Record the failure in the bundle, if the bundle can hold a record yet.

    Returns the status now on disk. `None` means the video failed before
    `transcript.md` existed, so there is nothing to mark and `pending.json` is
    the only record — which is exactly what it is for.
    """
    try:
        mark_partial(bundle, stage)
    except BundleError:
        return None
    return BundleStatus.PARTIAL


def _failure(
    cfg: Config, ref: VideoRef, bundle: Path, stage: Stage, exc: BaseException
) -> IngestResult:
    """Mark, record, and describe one failed video. The only way out on error."""
    error = _error_text(exc)
    status = _mark_partial(bundle, stage)
    state.record_failure(cfg.library_root, ref, bundle, stage, error)
    return IngestResult(
        ref=ref,
        bundle=bundle,
        status=status,
        failed_stage=stage,
        error=error,
        skipped=False,
    )


def ingest_video(
    ref: VideoRef,
    cfg: Config,
    *,
    runtime: Runtime | None = None,
    whisper_binary_version: str | None = None,
) -> IngestResult:
    """Ingest one video. One attempt: `ingest` owns D14's retry.

    Never raises for a failure of *this* video — that comes back as an
    `IngestResult` with `failed_stage` set and the bundle marked `partial`. A
    failure of the machine (`_FATAL_ERRORS`) propagates, because every remaining
    video would fail the same way.

    `whisper_binary_version` is the value `ingest` probed once for the run. Left
    at `None`, this probes for itself, so the normative `ingest_video(ref, cfg)`
    call still works and still records a real version rather than `"unknown"`.
    """
    result, _ = _ingest_once(ref, cfg, runtime or Runtime(), whisper_binary_version)
    return result


def _ingest_once(
    ref: VideoRef, cfg: Config, runtime: Runtime, whisper_binary_version: str | None
) -> tuple[IngestResult, BaseException | None]:
    """`ingest_video`, plus the exception, which is what decides a retry."""
    root = cfg.library_root
    default_bundle = bundle_path(root, ref.channel, ref.title, ref.video_id)

    if not cfg.force and is_processed(root, ref.video_id):
        # The D8 guard, resolved by video_id. The bundle reported back is the one
        # the index knows about, which after a channel rename is not the path
        # this run would have computed.
        indexed = state.resolve_bundle(root, ref.video_id) or default_bundle
        return (
            IngestResult(
                ref=ref, bundle=indexed, status=None, failed_stage=None, error=None, skipped=True
            ),
            None,
        )

    bundle = _resume_target(root, ref.video_id, default_bundle)
    stage = Stage.METADATA
    try:
        recorded = read_frontmatter(bundle)
        transcript = read_transcript(bundle)
        # `--force` re-does the work; it does not merely re-run the guard. A
        # forced run that resumed from disk would re-synthesize the notes of a
        # bundle whose transcript and frames are exactly what the user asked to
        # have rebuilt, which is a flag that reports doing something it did not.
        resuming = recorded is not None and transcript is not None and not cfg.force

        if resuming:
            # The bundle already describes the video it holds. Re-fetching would
            # let a video deleted since transcription block work already done.
            meta = recorded.meta
        else:
            meta = runtime.fetch_meta(ref)
            bundle = bundle_path(root, meta.ref.channel, meta.ref.title, meta.ref.video_id)
            transcript = None
        ref = meta.ref

        if not meta.chapters:
            # The chapterless path is blocked on a prompt PROMPTS.md does not
            # contain, and `notes.segment_transcript` raises rather than
            # inventing one. Checked *here*, before anything is downloaded,
            # because the alternative is to transcribe the video, sample it,
            # pay for a vision call on every kept frame, and only then discover
            # that the stage which would have used them cannot run. A blocked
            # video has to cost nothing, or the block is a bill.
            stage = Stage.NOTES
            raise SegmentationUnavailable(
                f"{ref.video_id} reports no chapters, and the segmentation "
                "prompt that would derive them from its transcript does not "
                "exist (PROMPTS.md, Open questions). Refusing before the "
                "download: every stage before notes would have been paid for "
                "and then thrown away. yt2k currently ingests videos that "
                "report chapters."
            )

        try:
            _check_prompt_versions(cfg)
        except PromptVersionMismatch as exc:
            stage = exc.stage
            raise

        # The one provenance field nothing upstream can supply. Probed here, so
        # a binary that is missing or too old fails before the first download
        # rather than after it. A resumed bundle keeps the version that made its
        # transcript: that is the binary that actually produced the words.
        if resuming and recorded.provenance.whisper_binary_version:
            binary_version = recorded.provenance.whisper_binary_version
        elif whisper_binary_version is not None:
            binary_version = whisper_binary_version
        else:
            binary_version = runtime.whisper_version(cfg.whisper_binary)

        frontmatter = Frontmatter(
            meta=meta,
            frame_count=0,
            processed_at=runtime.now(),
            status=BundleStatus.PARTIAL,
            failed_stage=None,
            provenance=cfg.provenance(TOOL_VERSION, whisper_binary_version=binary_version),
        )

        descriptions = read_descriptions(bundle) if resuming else None
        kept: list[Frame] = []
        if descriptions is not None:
            # descriptions.json is written once, atomically, when the describe
            # stage has fully succeeded. Its presence is the stage's completion
            # marker: resume at notes, spending nothing on vision.
            frontmatter = replace(frontmatter, frame_count=len(descriptions))
            write_frontmatter(bundle, frontmatter)
        elif resuming and _frames_are_complete(recorded, bundle):
            kept = _frames_on_disk(bundle)
            frontmatter = replace(frontmatter, frame_count=len(kept))
            write_frontmatter(bundle, frontmatter)
        else:
            stage = Stage.CAPTIONS
            vocabulary = runtime.vocabulary_prompt(
                ref, meta.language, token_budget=cfg.vocabulary_token_budget
            )

            stage = Stage.MEDIA
            tmp_root = _tmp_root(cfg, runtime)
            with runtime.open_media(
                ref, max_height=cfg.max_video_height, tmp_root=tmp_root
            ) as fetched:
                # `fetched.height` is what was actually obtained. Provenance has
                # no field for it — `media_max_height` records the cap that was
                # asked for — so it is not written anywhere. See the report.
                audio = runtime.extract_audio(fetched)

                stage = Stage.TRANSCRIBE
                transcript = runtime.transcribe(
                    audio,
                    cfg.whisper_model_path,
                    vocabulary_prompt=vocabulary,
                    binary=cfg.whisper_binary,
                    language=meta.language,
                )
                # SPEC's frontmatter: `language` is the *detected* source
                # language. yt-dlp's is a hint used to pick a caption track and
                # to seed whisper; what whisper heard is the answer (D7).
                meta = replace(meta, language=transcript.language)
                frontmatter = replace(frontmatter, meta=meta)
                _write_transcript(bundle, transcript, frontmatter)

                stage = Stage.FRAMES
                sampled = runtime.sample(
                    fetched.video,
                    float(cfg.sample_interval_seconds),
                    fetched.tmp_dir / FRAMES_DIRNAME,
                )
                survivors = runtime.dedup(sampled, cfg.dhash_threshold)
                # Before a single vision call, and before the frames are copied
                # into the bundle: the cap only saves money if it lands first.
                enforce_budget(survivors, cfg.max_kept_frames, threshold=cfg.dhash_threshold)
                kept = _persist_frames(bundle, survivors)

            # The media is gone. Nothing below looks at the video again.
            frontmatter = replace(frontmatter, frame_count=len(kept))
            write_frontmatter(bundle, frontmatter)

        if descriptions is None:
            stage = Stage.DESCRIBE
            descriptions = runtime.describe(
                bundle,
                kept,
                transcript,
                meta,
                concurrency=cfg.frame_concurrency,
                client=runtime.client,
                model=cfg.description_model,
                window_seconds=cfg.transcript_window_seconds,
                interpret=cfg.interpret_frames,
            )

        stage = Stage.NOTES
        document = runtime.synthesize(
            transcript,
            descriptions,
            meta,
            frontmatter,
            client=runtime.client,
            model=cfg.notes_model,
            # With interpretation off the frames carry no prose of their own,
            # so they go into notes.md as a picking list rather than being
            # embedded inline by a model that never saw them.
            frames_as_reference=not cfg.interpret_frames,
        )
        write_notes(bundle, document)

        stage = Stage.FINALIZE
        mark_complete(bundle)
        state.record_bundle(root, ref.video_id, bundle)
        state.clear_entry(root, ref.video_id)
    except _FATAL_ERRORS as exc:
        # The run is over, but this video's own record is still written: the
        # next run resumes it rather than starting from nothing.
        _failure(cfg, ref, bundle, stage, exc)
        raise
    except Exception as exc:
        return _failure(cfg, ref, bundle, stage, exc), exc

    # The bundle is complete and recorded. Emitting the vault note happens
    # OUTSIDE the failure-routing try above, deliberately: the note is a *view*
    # of the bundle, and a view failure must never un-complete a bundle that is
    # done -- that would put a hole in the library to report a display problem.
    # A failed emission surfaces as a warning; `yt2k vault-sync` is the repair.
    _emit_vault_note(cfg, ref, bundle, runtime)

    return (
        IngestResult(
            ref=ref,
            bundle=bundle,
            status=BundleStatus.COMPLETE,
            failed_stage=None,
            error=None,
            skipped=False,
        ),
        None,
    )


def _emit_vault_note(cfg: Config, ref: VideoRef, bundle: Path, runtime: Runtime) -> None:
    """Write the Obsidian note + `ingest-raw` log entry, best effort.

    No-op when `cfg.vault_root` is unset. Never raises: see the call site for
    why a view failure must not touch the bundle's status.
    """
    if cfg.vault_root is None:
        return
    try:
        note = vault.write_note(bundle, cfg.vault_root)
        if not vault.has_ingest_entry(cfg.vault_root, ref.video_id):
            vault.append_log(
                cfg.vault_root,
                "ingest-raw",
                ref.title,
                f"yt2k ingested {ref.url} (video id {ref.video_id}). "
                f"Bundle: `{bundle}`. Vault note: `{note.path}`. Wiki pass pending.",
                day=runtime.now().date(),
            )
    except Exception as exc:  # noqa: BLE001 -- a view failure must stay a warning
        print(
            f"warning: bundle complete but the vault note was not written "
            f"({exc}); run `yt2k vault-sync` to repair",
            file=sys.stderr,
        )


def _frames_are_complete(recorded: Frontmatter | None, bundle: Path) -> bool:
    """Whether the frame stage of an earlier attempt finished.

    The frames are the one stage whose output is not self-describing: an empty
    `frames/` is both "kept nothing" and "died before writing any", and reading
    it the optimistic way would produce a complete bundle with no frames in it.
    So the recorded `failed_stage` has to say the run got past `frames`, *and*
    the count on disk has to match the `frame_count` that attempt wrote.
    """
    if recorded is None or recorded.failed_stage not in _FRAMES_COMPLETE:
        return False
    return len(_frames_on_disk(bundle)) == recorded.frame_count


class PromptVersionMismatch(ValueError):
    """The configured `prompt_versions` name prompts this build does not ship.

    Carries the stage that would have used the first misnamed prompt, so the
    failure is recorded against the stage that cannot run rather than against
    whichever one happened to be next.
    """

    def __init__(self, message: str, *, stage: Stage) -> None:
        super().__init__(message)
        self.stage = stage


def _check_prompt_versions(cfg: Config) -> None:
    """Refuse a configuration whose prompt versions no prompt in this build has.

    `notes.synthesize` makes this check too, and by then the describe stage has
    already been paid for in full — the check is at the top of stage 9, and
    stage 8 is the expensive one. Since `prompt_versions` is a semantic
    provenance field (D21), a bundle written under a version string that names
    no prompt claims to be reproducible and is not, and staleness would clear it
    on every future run.

    Raised before anything is spent, from both entry points: fatally in `ingest`,
    because every video in the run would fail on the same config, and per video
    in `ingest_video`, because a caller using it directly gets no run-level
    check at all.
    """
    shipped = {
        "frame": FRAME_PROMPT_VERSION,
        "chapter": CHAPTER_PROMPT_VERSION,
        "tldr": TLDR_PROMPT_VERSION,
    }
    wrong = {
        name: cfg.prompt_versions.get(name)
        for name, version in shipped.items()
        if cfg.prompt_versions.get(name) != version
    }
    if wrong:
        detail = ", ".join(
            f"{name}: config says {got!r}, this build ships {shipped[name]!r}"
            for name, got in sorted(wrong.items())
        )
        raise PromptVersionMismatch(
            f"prompt version mismatch ({detail}). Provenance would record a "
            "version that names no prompt in this build; fix PROMPTS.md, the "
            "module constant and the config together.",
            stage=Stage.DESCRIBE if "frame" in wrong else Stage.NOTES,
        )


def _tmp_root(cfg: Config, runtime: Runtime) -> Path:
    """Where per-video media directories go. Never inside the library root.

    Checked rather than assumed: teardown removes its directory with
    `shutil.rmtree`, and a temp root configured under the library would put that
    call one bug away from a bundle.
    """
    tmp_root = runtime.tmp_root
    root = cfg.library_root
    if tmp_root == root or root in tmp_root.parents:
        raise ValueError(
            f"the media temp root {tmp_root} is inside the library root {root}; "
            "downloads must not live where bundles do (SPEC, stage 5)"
        )
    return tmp_root


# --------------------------------------------------------------------------- #
# A run
# --------------------------------------------------------------------------- #


def _retryable(exc: BaseException | None, stage: Stage | None) -> bool:
    """Whether this failure earns D14's one extra attempt within the run."""
    if exc is None or stage not in _RETRY_STAGES:
        return False
    if isinstance(exc, _PERMANENT_ERRORS):
        return False
    return isinstance(exc, _TRANSIENT_ERRORS)


def ingest(url: str, cfg: Config, *, runtime: Runtime | None = None) -> RunReport:
    """Resolve `url` and ingest everything it names, sequentially (D20).

    Ordering, which is the whole reason this function exists separately from
    `ingest_video`:

    0. refuse a configuration whose `prompt_versions` name no prompt this build
       ships, before the URL is even resolved;
    1. resolve, then apply the guard — SPEC's stage 2 filters the work list, so
       an already-complete video never enters the queue it would then never
       leave;
    2. probe the whisper binary once, before any video starts, so a missing or
       too-old binary is a message rather than a wasted download — and not at
       all when the guard left no work;
    3. `open_queue` with the whole filtered list, before the first video;
    4. one video at a time, each retried at most once (D14);
    5. `clear_entry` as each completes — inside `ingest_video`, next to the
       `mark_complete` that earns it.

    A failure of one video is recorded and the run continues. A fatal failure
    aborts the run with the queue intact, so the next one picks up where this
    stopped.
    """
    runtime = runtime or Runtime()
    started_at = runtime.now()
    root = cfg.library_root

    # Fatal, and checked before the URL is even resolved: every video in the run
    # would fail on the same configuration.
    _check_prompt_versions(cfg)

    references = runtime.resolve(url)
    results: list[IngestResult] = []
    work: list[tuple[VideoRef, Path]] = []
    for reference in references:
        target = bundle_path(root, reference.channel, reference.title, reference.video_id)
        if not cfg.force and is_processed(root, reference.video_id):
            indexed = state.resolve_bundle(root, reference.video_id) or target
            results.append(
                IngestResult(
                    ref=reference,
                    bundle=indexed,
                    status=None,
                    failed_stage=None,
                    error=None,
                    skipped=True,
                )
            )
            continue
        work.append((reference, target))

    if cfg.dry_run:
        # Nothing is written, nothing is fetched, nothing is spent. The report
        # says what a real run would have done.
        results.extend(
            IngestResult(
                ref=reference,
                bundle=target,
                status=None,
                failed_stage=None,
                error="dry run: would ingest",
                skipped=True,
            )
            for reference, target in work
        )
        return RunReport(
            results=_in_input_order(references, results),
            started_at=started_at,
            finished_at=runtime.now(),
        )

    if not work:
        # Nothing to do, so nothing is probed, queued or written. A run whose
        # every video is already complete must not need a whisper binary.
        return RunReport(
            results=_in_input_order(references, results),
            started_at=started_at,
            finished_at=runtime.now(),
        )

    binary_version = runtime.whisper_version(cfg.whisper_binary)
    state.open_queue(root, work)

    for reference, _target in work:
        result, exc = _ingest_once(reference, cfg, runtime, binary_version)
        if _retryable(exc, result.failed_stage):
            result, exc = _ingest_once(reference, cfg, runtime, binary_version)
        results.append(result)

    return RunReport(
        results=_in_input_order(references, results),
        started_at=started_at,
        finished_at=runtime.now(),
    )


def _in_input_order(
    references: list[VideoRef], results: list[IngestResult]
) -> list[IngestResult]:
    """Results in the order the work list arrived in, not in completion order.

    Skipped videos are appended as they are found and processed ones as they
    finish, so without this a playlist's report would read in an order that
    matches nothing the user can see.
    """
    by_id = {result.ref.video_id: result for result in results}
    ordered = [by_id[ref.video_id] for ref in references if ref.video_id in by_id]
    return ordered if len(ordered) == len(results) else results
