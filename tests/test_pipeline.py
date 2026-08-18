"""Orchestration — M8. Mostly a test of what happens when a stage fails.

The happy path is the small half of this file. The half that matters injects a
fault at every stage in turn and asserts the same thing each time: **no bundle
the guard would read as complete**. Everything else this system does wrong is
recovered by re-running the same URL; a partial bundle that reads as finished is
a hole in the library that nothing reports, and the only way to find it is to
notice a video you know you ingested has no notes in it.

## What is real here and what is not

Faked: `resolve`, `fetch_meta`, `vocabulary_prompt`, `transcribe`, frame
`sample`, and the three subprocesses `media.py` shells out to. Each of them is
either a network call, a GPU-bound binary, or a tool the machine may not have,
and each is covered by its own module's tests.

Real: `bundle.py`, `state.py`, `frames.dedup`, `frames.enforce_budget`,
`describe.py`, `notes.py`, and — importantly — `media.fetched_media` itself,
driven by a fake subprocess runner. The temp-directory lifetime assertions are
worth nothing against a faked context manager, so the context manager is the
production one and only the tools inside it are fakes.

The LLM stages run for real against `llm.FakeClient`, so the describe stage
really writes `frames/descriptions.json` and the notes stage really reads it.
No test in this file can make a paid call: `conftest.py` removes the credentials
and the two clients used here either count calls or raise on sight.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from fixtures import media as fixtures

from yt2k import state
from yt2k.bundle import (
    NOTES_NAME,
    TRANSCRIPT_NAME,
    bundle_path,
    is_complete,
    is_processed,
    read_frontmatter,
    read_status,
)
from yt2k.describe import descriptions_path, read_descriptions
from yt2k.llm import (
    FakeClient,
    RaisingClient,
    StructuredRequest,
    StructuredResponse,
    TextRequest,
    TextResponse,
)
from yt2k.media import extract_audio, fetched_media
from yt2k.metadata import MetadataError
from yt2k.pipeline import (
    Runtime,
    ingest,
    ingest_video,
    parse_transcript,
    read_transcript,
    render_transcript,
)
from yt2k.types import (
    BundleStatus,
    Chapter,
    Config,
    Frame,
    Segment,
    Stage,
    Transcript,
    VideoMeta,
    VideoRef,
)

# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #


class Boom(RuntimeError):
    """The injected failure.

    A type of its own so a test cannot pass on a real error that happened to
    land in the same place, and deliberately *not* an `LLMError`: the LLM stages
    wrap their client in `RetryingClient`, and a retryable error would make
    every failure test wait out a backoff it is not trying to test.
    """


#: What the fake yt-dlp writes. `frames.sample` is faked too, so nothing ever
#: decodes it -- it only has to exist, be one file, and have the stem
#: `download_command` asked for.
FAKE_VIDEO = b"\x00\x00\x00\x18ftypmp42 not really an mp4"

FROZEN_NOW = datetime(2026, 8, 17, 14, 22, 5, tzinfo=UTC)

WHISPER_VERSION = "1.9.2"

#: The language whisper "detects". Deliberately different from the metadata
#: language below, because SPEC's frontmatter says `language` is the *detected*
#: source language and the two are only distinguishable when they disagree.
DETECTED_LANGUAGE = "de"
METADATA_LANGUAGE = "en-US"


def tool_of(argv: Sequence[str]) -> str:
    """Which tool a command line invokes. yt-dlp may be a script or `-m`."""
    joined = " ".join(argv[:2])
    for name in ("yt-dlp", "yt_dlp"):
        if name in joined:
            return "yt-dlp"
    return Path(argv[0]).name


class FakeTools:
    """yt-dlp, ffprobe and ffmpeg, without any of the three being installed.

    `media.fetched_media` and `media.extract_audio` run for real against this,
    so the temp directory is really created and really removed, the download
    really lands where `download_command`'s `-o` template says, and the "exactly
    one download" property is a count of invocations rather than a promise.
    """

    def __init__(self, *, height: int = 720) -> None:
        self.height = height
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        tool = tool_of(argv)
        if tool == "yt-dlp":
            template = Path(argv[argv.index("-o") + 1])
            target = template.with_name(template.name.replace("%(ext)s", "mp4"))
            target.write_bytes(FAKE_VIDEO)
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        if tool == "ffprobe":
            payload = json.dumps({"streams": [{"height": self.height}]})
            return subprocess.CompletedProcess(list(argv), 0, payload, "")
        if tool == "ffmpeg":
            Path(argv[-1]).write_bytes(b"RIFF----WAVEfake")
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        raise AssertionError(f"unexpected tool: {argv}")  # pragma: no cover

    def count(self, tool: str) -> int:
        return sum(1 for argv in self.calls if tool_of(argv) == tool)


class SelectiveClient:
    """A `FakeClient` with one kind of call rigged to fail.

    Two of M8's criteria are about which *kind* of call happens: resuming at
    `notes` must make no vision call at all, and a notes failure must leave the
    describe stage's output alone. Both need a client that answers one method
    and refuses the other.
    """

    def __init__(
        self,
        inner: FakeClient,
        *,
        fail_structured: BaseException | None = None,
        fail_text: BaseException | None = None,
    ) -> None:
        self.inner = inner
        self.fail_structured = fail_structured
        self.fail_text = fail_text

    def structured(self, request: StructuredRequest, **kwargs: Any) -> StructuredResponse:
        if self.fail_structured is not None:
            raise self.fail_structured
        return self.inner.structured(request, **kwargs)

    def text(self, request: TextRequest, **kwargs: Any) -> TextResponse:
        if self.fail_text is not None:
            raise self.fail_text
        return self.inner.text(request, **kwargs)


def digest_tree(root: Path) -> dict[str, str]:
    """Every file under `root` by relative path, with its sha256."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


# --------------------------------------------------------------------------- #
# The harness
# --------------------------------------------------------------------------- #


def ref_for(index: int) -> VideoRef:
    return VideoRef(
        video_id=f"video{index:04d}",
        url=f"https://www.youtube.com/watch?v=video{index:04d}",
        title=f"Talk number {index}",
        channel="Some Channel",
    )


def meta_for(ref: VideoRef) -> VideoMeta:
    """What the metadata stage would have returned for `ref`.

    Chaptered, because `notes.segment_transcript` raises for a video without
    chapters — the chapterless path is blocked on a prompt PROMPTS.md does not
    contain, and M8 cannot unblock it. See the module's report.
    """
    return VideoMeta(
        ref=ref,
        upload_date=date(2026, 3, 14),
        duration_seconds=600,
        language=METADATA_LANGUAGE,
        chapters=[
            Chapter(start=0, end=184, title="Intro"),
            Chapter(start=184, end=420, title="Architecture"),
            Chapter(start=420, end=600, title="Wrapping up"),
        ],
    )


TRANSCRIPT = Transcript(
    language=DETECTED_LANGUAGE,
    segments=[
        Segment(start=0.0, end=6.0, text="Wir schauen uns jetzt Wiederholungen an."),
        Segment(start=184.0, end=191.0, text="Hier ist die Architektur."),
        Segment(start=252.0, end=258.5, text="Der Backoff verdoppelt sich."),
        Segment(start=420.0, end=427.0, text="Das war alles, danke."),
    ],
)


@dataclass
class Harness:
    """A `Runtime` whose every stage is observable and can be made to fail."""

    cfg: Config
    tmp_root: Path
    tools: FakeTools
    client: Any
    refs: list[VideoRef]
    events: list[str] = field(default_factory=list)
    failures: dict[str, BaseException] = field(default_factory=dict)
    frame_count: int = 7

    # -- observations ------------------------------------------------------ #

    def count(self, event: str) -> int:
        return sum(1 for recorded in self.events if recorded.split(":")[0] == event)

    def leftover_media(self) -> list[Path]:
        """Per-video temp directories still on disk. Must always be empty."""
        return sorted(self.tmp_root.iterdir()) if self.tmp_root.is_dir() else []

    # -- injection --------------------------------------------------------- #

    def fail(self, at: str, exc: BaseException | None = None) -> Harness:
        self.failures[at] = exc if exc is not None else Boom(f"injected at {at}")
        return self

    def _maybe_fail(self, at: str) -> None:
        exc = self.failures.get(at)
        if exc is not None:
            raise exc

    # -- the stages -------------------------------------------------------- #

    def resolve(self, url: str) -> list[VideoRef]:
        self.events.append(f"resolve:{url}")
        self._maybe_fail("resolve")
        return list(self.refs)

    def fetch_meta(self, ref: VideoRef) -> VideoMeta:
        self.events.append(f"metadata:{ref.video_id}")
        self._maybe_fail("metadata")
        return meta_for(ref)

    def vocabulary_prompt(self, ref: VideoRef, language: str, *, token_budget: int) -> str | None:
        self.events.append(f"captions:{ref.video_id}:{language}:{token_budget}")
        self._maybe_fail("captions")
        return "Zygotron, Backoff"

    def whisper_version(self, binary: Path) -> str:
        self.events.append(f"whisper_version:{binary}")
        self._maybe_fail("whisper_version")
        return WHISPER_VERSION

    def open_media(self, ref: VideoRef, **kwargs: Any):
        self.events.append(f"media:{ref.video_id}")
        self._maybe_fail("media")
        return fetched_media(ref, runner=self.tools, **kwargs)

    def extract_audio(self, media):
        self._maybe_fail("audio")
        return extract_audio(media, runner=self.tools)

    def transcribe(self, audio: Path, model: Path, **kwargs: Any) -> Transcript:
        self.events.append(f"transcribe:{audio.name}:{kwargs.get('vocabulary_prompt')}")
        self._maybe_fail("transcribe")
        assert audio.is_file(), "transcription was handed an audio path that is not there"
        return TRANSCRIPT

    def sample(self, video: Path, interval: float, dest: Path) -> list[Frame]:
        self.events.append(f"sample:{video.name}:{interval}")
        self._maybe_fail("sample")
        assert video.is_file(), "frame sampling was handed a video that is not there"
        dest.mkdir(parents=True, exist_ok=True)
        paths = fixtures.abrupt_change_frames(
            dest, leading=4, trailing=self.frame_count - 4, interval=interval
        )
        return [Frame(timestamp=index * interval, path=path) for index, path in enumerate(paths)]

    # -- assembly ---------------------------------------------------------- #

    def runtime(self, **overrides: Any) -> Runtime:
        base: dict[str, Any] = {
            "resolve": self.resolve,
            "fetch_meta": self.fetch_meta,
            "vocabulary_prompt": self.vocabulary_prompt,
            "whisper_version": self.whisper_version,
            "open_media": self.open_media,
            "extract_audio": self.extract_audio,
            "transcribe": self.transcribe,
            "sample": self.sample,
            "client": self.client,
            "now": lambda: FROZEN_NOW,
            "tmp_root": self.tmp_root,
        }
        base.update(overrides)
        return Runtime(**base)


@pytest.fixture
def harness(config_factory, tmp_path: Path) -> Harness:
    """One video, every stage faked, the LLM answered by a counting client."""
    return Harness(
        cfg=config_factory(interpret_frames=True),
        tmp_root=tmp_path / "media-tmp",
        tools=FakeTools(),
        client=FakeClient(),
        refs=[ref_for(1)],
    )


def bundle_of(harness: Harness, ref: VideoRef) -> Path:
    return bundle_path(harness.cfg.library_root, ref.channel, ref.title, ref.video_id)


# --------------------------------------------------------------------------- #
# transcript.md, which no other module owns
# --------------------------------------------------------------------------- #


def test_a_transcript_round_trips_through_the_document():
    """The body is the resume input for the notes stage, so it has to read back.

    Whole seconds each way — that is the resolution SPEC writes timestamps at
    and the resolution the frame filenames use.
    """
    body = render_transcript(TRANSCRIPT)
    assert body.splitlines()[0] == "**[00:00:00]** Wir schauen uns jetzt Wiederholungen an."
    parsed = parse_transcript(body, language="de")
    assert parsed is not None
    assert [segment.start for segment in parsed.segments] == [0.0, 184.0, 252.0, 420.0]
    assert [segment.text for segment in parsed.segments] == [
        segment.text for segment in TRANSCRIPT.segments
    ]


def test_a_segment_is_one_line_whatever_it_contains():
    """A segment carrying an embedded newline would write a line with no
    timestamp, which reads back as nothing at all."""
    body = render_transcript(
        Transcript(language="en", segments=[Segment(start=5.0, end=7.0, text="two\nlines  here")])
    )

    assert body == "**[00:00:05]** two lines here"
    parsed = parse_transcript(body, language="en")
    assert parsed is not None
    assert parsed.segments[0].text == "two lines here"


def test_an_empty_body_is_not_a_transcript():
    """`write_frontmatter` creates `transcript.md` with an empty body so a bundle
    has somewhere to keep its status. Reading that back as a successful
    transcription would let a run resume past a stage that never produced a
    word."""
    assert parse_transcript("", language="en") is None
    assert parse_transcript("---\ntitle: x\n---\n\n", language="en") is None


# --------------------------------------------------------------------------- #
# The happy path
# --------------------------------------------------------------------------- #


def test_a_run_writes_every_artifact_and_marks_the_bundle_complete(harness: Harness):
    report = ingest("https://example/playlist", harness.cfg, runtime=harness.runtime())

    bundle = bundle_of(harness, harness.refs[0])
    assert [result.status for result in report.results] == [BundleStatus.COMPLETE]
    assert report.succeeded == report.results
    assert is_complete(bundle)

    assert (bundle / TRANSCRIPT_NAME).is_file()
    assert (bundle / NOTES_NAME).is_file()
    assert descriptions_path(bundle).is_file()
    # Dedup keeps the first frame of each run of identical ones: two of seven.
    assert sorted(p.name for p in (bundle / "frames").glob("t*.jpg")) == [
        "t000000.jpg",
        "t000008.jpg",
    ]

    frontmatter = read_frontmatter(bundle)
    assert frontmatter is not None
    assert frontmatter.status is BundleStatus.COMPLETE
    assert frontmatter.failed_stage is None
    assert frontmatter.frame_count == 2
    assert len(read_descriptions(bundle) or []) == 2

    body = (bundle / TRANSCRIPT_NAME).read_text(encoding="utf-8")
    assert "**[00:03:04]** Hier ist die Architektur." in body
    assert "## TL;DR" in (bundle / NOTES_NAME).read_text(encoding="utf-8")


def test_the_bundle_is_indexed_and_the_queue_is_emptied(harness: Harness):
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    root = harness.cfg.library_root
    assert state.load_pending(root) == []
    assert is_processed(root, harness.refs[0].video_id)
    index = json.loads(state.index_path(root).read_text(encoding="utf-8"))
    assert list(index) == [harness.refs[0].video_id]


def test_the_real_whisper_binary_version_reaches_provenance(harness: Harness):
    """Nothing upstream of the orchestrator can supply this field.

    `Config.provenance()` defaults it to `"unknown"`, and `config.py` cannot
    import `transcribe` to read it off the binary. If M8 does not pass it, every
    bundle in the library records `"unknown"` and no test below this one notices.
    """
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    frontmatter = read_frontmatter(bundle_of(harness, harness.refs[0]))
    assert frontmatter is not None
    assert frontmatter.provenance.whisper_binary_version == WHISPER_VERSION
    assert harness.count("whisper_version") == 1, "one probe per run, not one per video"


def test_the_frontmatter_records_the_language_whisper_detected(harness: Harness):
    """SPEC's frontmatter: `language: de  # detected source language`.

    yt-dlp's `en-US` is a hint — it picks the caption track and seeds whisper's
    `-l`. What whisper heard is the answer, and it is what the transcript is
    actually in (D7).
    """
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    frontmatter = read_frontmatter(bundle_of(harness, harness.refs[0]))
    assert frontmatter is not None
    assert frontmatter.meta.language == DETECTED_LANGUAGE
    captions = [event for event in harness.events if event.startswith("captions:")]
    assert captions == [f"captions:{harness.refs[0].video_id}:{METADATA_LANGUAGE}:150"], (
        "the metadata language is still the hint the caption stage picks a track with"
    )


def test_the_vocabulary_prompt_reaches_transcription(harness: Harness):
    """Stage 4 exists to bias stage 6. A prompt that is computed and dropped
    looks exactly like one that worked."""
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    transcribe_events = [e for e in harness.events if e.startswith("transcribe:")]
    assert transcribe_events == ["transcribe:audio.wav:Zygotron, Backoff"]


def test_exactly_one_download_per_video(harness: Harness):
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.tools.count("yt-dlp") == 1
    assert harness.tools.count("ffmpeg") == 1, "audio comes from the file already downloaded"


def test_videos_are_processed_sequentially(harness: Harness):
    """D20. Frame calls fan out inside a video; videos do not overlap."""
    harness.refs = [ref_for(index) for index in (1, 2, 3)]

    ingest("https://example/playlist", harness.cfg, runtime=harness.runtime())

    order = [event.split(":")[1] for event in harness.events if event.startswith("metadata:")]
    assert order == ["video0001", "video0002", "video0003"]
    starts = [harness.events.index(f"metadata:{video_id}") for video_id in order]
    ends = [harness.events.index("sample:video.mp4:2.0", start) for start in starts]
    assert starts[1] > ends[0] and starts[2] > ends[1]


def test_the_media_directory_is_closed_before_the_first_paid_call(harness: Harness):
    """The vision and notes stages work from the bundle. Holding a multi-gigabyte
    download open across them is dead weight, and holding it across a whole
    playlist is tens of gigabytes."""
    seen: list[list[Path]] = []
    inner = FakeClient()

    class Watching(SelectiveClient):
        def structured(self, request, **kwargs):
            seen.append(harness.leftover_media())
            return super().structured(request, **kwargs)

    harness.client = Watching(inner)
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert seen and all(leftover == [] for leftover in seen)
    assert harness.leftover_media() == []


# --------------------------------------------------------------------------- #
# A failure at describe: the case the whole design is arranged around
# --------------------------------------------------------------------------- #


@pytest.fixture
def failed_at_describe(harness: Harness) -> Harness:
    """A run whose vision stage failed. The transcript is already paid for."""
    harness.client = SelectiveClient(FakeClient(), fail_structured=Boom("vision is down"))
    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    assert report.failed, "the fixture is supposed to fail"
    return harness


def test_a_describe_failure_keeps_the_transcript_and_records_the_stage(
    failed_at_describe: Harness,
):
    harness = failed_at_describe
    bundle = bundle_of(harness, harness.refs[0])

    assert read_status(bundle) is BundleStatus.PARTIAL
    assert not is_complete(bundle)
    frontmatter = read_frontmatter(bundle)
    assert frontmatter is not None
    assert frontmatter.failed_stage is Stage.DESCRIBE

    # The expensive local work survived the cheap failure that came after it.
    transcript = read_transcript(bundle)
    assert transcript is not None
    assert len(transcript.segments) == len(TRANSCRIPT.segments)
    assert sorted(p.name for p in (bundle / "frames").glob("*.jpg")) == [
        "t000000.jpg",
        "t000008.jpg",
    ]
    assert descriptions_path(bundle).exists() is False

    entries = state.load_pending(harness.cfg.library_root)
    assert [(e.ref.video_id, e.failed_stage, e.attempts) for e in entries] == [
        (harness.refs[0].video_id, Stage.DESCRIBE, 1)
    ]
    assert entries[0].error is not None and "vision is down" in entries[0].error
    assert entries[0].bundle_path == bundle
    assert harness.leftover_media() == []


def test_the_next_run_does_not_skip_the_partial(failed_at_describe: Harness):
    """A guard that skipped this is the failure D14 exists to prevent: the videos
    it silently drops are exactly the ones that failed."""
    harness = failed_at_describe
    root = harness.cfg.library_root
    assert not is_processed(root, harness.refs[0].video_id)

    harness.client = FakeClient()
    harness.events.clear()
    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert [result.skipped for result in report.results] == [False]
    assert report.succeeded == report.results
    assert is_complete(bundle_of(harness, harness.refs[0]))
    assert state.load_pending(root) == []


def test_resuming_at_describe_does_not_sample_or_download_again(
    failed_at_describe: Harness,
):
    """`transcript.md` and `frames/` are on disk, so SPEC's accepted cost does
    not apply: no stage below `describe` looks at the video again."""
    harness = failed_at_describe
    downloads_before = harness.tools.count("yt-dlp")

    harness.client = FakeClient()
    harness.events.clear()
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.count("sample") == 0
    assert harness.count("media") == 0
    assert harness.tools.count("yt-dlp") == downloads_before
    assert harness.client.structured_calls, "the frames still had to be described"
    assert len(harness.client.structured_calls) == 2


def test_resuming_at_notes_makes_no_vision_call(harness: Harness):
    """The payoff for writing `frames/descriptions.json` at all.

    A video that died in synthesis re-runs synthesis alone. If this ever breaks,
    every notes-prompt iteration silently re-pays for the whole frame stage.
    """
    harness.client = SelectiveClient(FakeClient(), fail_text=Boom("opus is down"))
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    bundle = bundle_of(harness, harness.refs[0])
    assert read_frontmatter(bundle).failed_stage is Stage.NOTES
    assert descriptions_path(bundle).is_file(), "the describe stage's record survived"

    harness.events.clear()
    harness.tools.calls.clear()
    harness.client = SelectiveClient(
        FakeClient(), fail_structured=AssertionError("no vision call may happen here")
    )
    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.succeeded == report.results
    assert is_complete(bundle)
    assert harness.tools.calls == [], "a notes resume downloads nothing"
    assert harness.count("metadata") == 0, "the bundle already describes its own video"
    assert harness.count("sample") == 0


def test_a_re_transcription_discards_the_previous_frame_record(
    harness: Harness, config_factory
):
    """`descriptions.json` describes frames sampled from one transcription.

    Leaving it in place across a re-transcription would let the *next* run
    resume at `notes` against a frame record whose files this run has already
    replaced — a complete-looking bundle whose notes cite frames that are not
    the ones in it. It is the only artifact here that can outlive its own
    inputs, which is why it is removed the moment a new transcript lands.
    """
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    bundle = bundle_of(harness, harness.refs[0])
    assert descriptions_path(bundle).is_file()

    harness.cfg = config_factory(force=True, interpret_frames=True)
    harness.client = SelectiveClient(FakeClient(), fail_structured=Boom("vision is down"))
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert not descriptions_path(bundle).exists()

    # And the next run therefore resumes at `describe`, not at `notes`.
    harness.cfg = config_factory(interpret_frames=True)
    harness.client = FakeClient()
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    assert len(harness.client.structured_calls) == 2


def test_a_partial_is_resumed_in_place_when_its_slug_would_have_moved(
    failed_at_describe: Harness,
):
    """Partials are not in `index.json` — the guard must not skip them — so the
    queue is the only record of where an interrupted attempt put its files. A
    title edited between runs would otherwise resume into a second directory and
    re-pay for the transcription already sitting in the first."""
    harness = failed_at_describe
    original = bundle_of(harness, harness.refs[0])
    harness.refs = [replace(harness.refs[0], title="The very same talk, renamed")]
    harness.client = FakeClient()

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.results[0].bundle == original
    assert is_complete(original)
    assert not bundle_of(harness, harness.refs[0]).exists()
    assert len(list(harness.cfg.library_root.glob("*/*/transcript.md"))) == 1


def test_a_notes_failure_leaves_the_describe_output_alone(harness: Harness):
    harness.client = SelectiveClient(FakeClient(), fail_text=Boom("opus is down"))
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    bundle = bundle_of(harness, harness.refs[0])
    assert not is_complete(bundle)
    assert (bundle / NOTES_NAME).exists() is False
    assert len(read_descriptions(bundle) or []) == 2


# --------------------------------------------------------------------------- #
# Playlists, the queue, and crashes
# --------------------------------------------------------------------------- #


def test_a_playlist_completes_the_videos_around_a_failure(harness: Harness):
    """One bad video in five must not cost the other four."""
    harness.refs = [ref_for(index) for index in range(1, 6)]
    third = harness.refs[2]

    def fetch_meta(ref: VideoRef) -> VideoMeta:
        harness.events.append(f"metadata:{ref.video_id}")
        if ref.video_id == third.video_id:
            raise MetadataError(f"{ref.video_id}: no usable duration (None)")
        return meta_for(ref)

    report = ingest(
        "https://example/playlist", harness.cfg, runtime=harness.runtime(fetch_meta=fetch_meta)
    )

    assert [result.ref.video_id for result in report.results] == [
        ref.video_id for ref in harness.refs
    ]
    assert [result.status for result in report.results] == [
        BundleStatus.COMPLETE,
        BundleStatus.COMPLETE,
        None,  # nothing was written: it failed before the bundle existed
        BundleStatus.COMPLETE,
        BundleStatus.COMPLETE,
    ]
    assert len(report.succeeded) == 4
    assert [result.ref.video_id for result in report.failed] == [third.video_id]
    for ref in harness.refs:
        assert is_complete(bundle_of(harness, ref)) is (ref.video_id != third.video_id)

    entries = state.load_pending(harness.cfg.library_root)
    assert [entry.ref.video_id for entry in entries] == [third.video_id]
    assert entries[0].failed_stage is Stage.METADATA
    assert harness.leftover_media() == []


def test_the_whole_queue_is_written_before_the_first_video_starts(harness: Harness):
    """`open_queue` up front is what makes the crash case the default case: an
    entry is already on disk, so anything not removed is by definition
    unfinished. Written lazily, a hard kill during video one would record
    nothing at all."""
    harness.refs = [ref_for(index) for index in range(1, 6)]
    seen: list[list[str]] = []

    def transcribe(audio: Path, model: Path, **kwargs: Any) -> Transcript:
        seen.append([entry.ref.video_id for entry in state.load_pending(harness.cfg.library_root)])
        return TRANSCRIPT

    ingest("https://example/playlist", harness.cfg, runtime=harness.runtime(transcribe=transcribe))

    assert seen[0] == [ref.video_id for ref in harness.refs], (
        "the queue during the first video must already name all five"
    )


def test_a_hard_kill_mid_video_leaves_a_resumable_entry(harness: Harness):
    """No exception the orchestrator can catch, no recorded failure — a SIGKILL,
    a dead battery. The entry `open_queue` already wrote is the whole record."""
    harness.refs = [ref_for(index) for index in range(1, 6)]
    second = harness.refs[1]

    def transcribe(audio: Path, model: Path, **kwargs: Any) -> Transcript:
        if f"metadata:{second.video_id}" in harness.events:
            raise KeyboardInterrupt("the power went out")
        return TRANSCRIPT

    with pytest.raises(KeyboardInterrupt):
        ingest(
            "https://example/playlist",
            harness.cfg,
            runtime=harness.runtime(transcribe=transcribe),
        )

    entries = state.load_pending(harness.cfg.library_root)
    assert [entry.ref.video_id for entry in entries] == [ref.video_id for ref in harness.refs[1:]]
    assert entries[0].failed_stage is None, "nothing failed; it was killed"
    assert entries[0].attempts == 0
    assert entries[0].last_attempt_at is None
    assert harness.leftover_media() == [], "the temp directory dies with the process's stack"


def test_a_crashed_video_re_runs_from_media(harness: Harness):
    """A bundle whose recorded `failed_stage` is `None` says nothing about how
    far it got. `frames/` has no artifact that proves the stage finished, so the
    conservative answer — re-download and re-sample — is the only safe one."""
    killed = {"done": False}

    def sample(video: Path, interval: float, dest: Path) -> list[Frame]:
        frames = harness.sample(video, interval, dest)
        if not killed["done"]:
            killed["done"] = True
            raise KeyboardInterrupt("killed after the transcript, during frames")
        return frames

    with pytest.raises(KeyboardInterrupt):
        ingest("https://example/video", harness.cfg, runtime=harness.runtime(sample=sample))

    bundle = bundle_of(harness, harness.refs[0])
    assert read_frontmatter(bundle).failed_stage is None
    assert read_transcript(bundle) is not None

    harness.events.clear()
    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime(sample=sample))

    assert report.succeeded == report.results
    assert harness.count("media") == 1 and harness.count("sample") == 1


def test_a_transient_failure_is_retried_once_within_the_run(harness: Harness):
    """SPEC's taxonomy: transient per-video failures get one more attempt. All
    the stages that qualify are unpaid ones — a second attempt costs bandwidth,
    not money."""
    attempts = {"count": 0}

    def transcribe(audio: Path, model: Path, **kwargs: Any) -> Transcript:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError("the disk hiccupped")
        return TRANSCRIPT

    report = ingest(
        "https://example/video", harness.cfg, runtime=harness.runtime(transcribe=transcribe)
    )

    assert attempts["count"] == 2
    assert report.succeeded == report.results
    assert state.load_pending(harness.cfg.library_root) == []


def test_a_permanent_failure_is_not_retried(harness: Harness):
    """A private video is not going to become public between two attempts."""
    harness.fail("metadata", MetadataError("private video"))

    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.count("metadata") == 1


def test_a_paid_stage_is_not_retried_at_the_video_level(harness: Harness):
    """D19 owns retry inside the describe stage. Re-running the whole stage
    automatically would multiply a bill nobody asked to multiply."""
    harness.client = SelectiveClient(FakeClient(), fail_structured=Boom("the stage died"))
    harness.events.clear()

    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.count("media") == 1, "one attempt at the video, whatever the stage did"


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #


def test_a_completed_video_is_skipped_on_the_next_run(harness: Harness):
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    harness.events.clear()
    harness.client = RaisingClient()

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert [result.skipped for result in report.results] == [True]
    assert report.results[0].status is None, "nothing ran; neither success nor failure"
    assert harness.count("metadata") == 0
    assert state.load_pending(harness.cfg.library_root) == []
    assert harness.count("whisper_version") == 0, (
        "a run with no work must not need a whisper binary to be installed"
    )


def test_a_renamed_channel_still_skips_and_creates_no_second_bundle(harness: Harness):
    """The guard resolves by `video_id` through the index. Keyed on the slug
    path it would miss here and re-ingest the whole playlist into duplicates."""
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    original = bundle_of(harness, harness.refs[0])

    renamed = replace(harness.refs[0], channel="A Whole New Name", title="A new title")
    harness.refs = [renamed]
    harness.client = RaisingClient()
    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.results[0].skipped
    assert report.results[0].bundle == original
    assert not bundle_of(harness, renamed).exists()
    assert len(list(harness.cfg.library_root.glob("*/*/transcript.md"))) == 1


def test_force_redoes_the_work_rather_than_only_the_guard(harness: Harness, config_factory):
    """`--force` reprocesses a bundle the guard would skip. If it resumed from
    what is on disk it would re-synthesize the notes of a bundle whose
    transcript and frames are exactly what the user asked to have rebuilt —
    a flag that reports doing something it did not do."""
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    harness.cfg = config_factory(force=True)
    harness.events.clear()

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert [result.skipped for result in report.results] == [False]
    assert report.succeeded == report.results
    assert harness.count("metadata") == 1
    assert harness.count("media") == 1
    assert harness.count("sample") == 1


def test_a_dry_run_writes_nothing_and_spends_nothing(harness: Harness, config_factory):
    harness.cfg = config_factory(dry_run=True)
    harness.client = RaisingClient()

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert [result.skipped for result in report.results] == [True]
    assert report.results[0].error == "dry run: would ingest"
    assert harness.count("metadata") == 0
    assert not state.pending_path(harness.cfg.library_root).exists()
    assert not bundle_of(harness, harness.refs[0]).exists()


# --------------------------------------------------------------------------- #
# The blocked path
# --------------------------------------------------------------------------- #


def test_a_chapterless_video_fails_before_it_spends_anything(harness: Harness):
    """`notes.segment_transcript` raises: the prompt that would derive sections
    from a transcript is not written (PROMPTS.md, Open questions), and yt-dlp
    reports no chapters for most videos.

    The orchestrator's only real choice here is *when* to find out. Discovering
    it at stage 9 means a download, a transcription, and one paid vision call
    per kept frame, all thrown away — the block would arrive as a bill. So the
    check is at the top, where the chapter list is already known.
    """
    harness.client = RaisingClient()

    def chapterless(ref: VideoRef) -> VideoMeta:
        harness.events.append(f"metadata:{ref.video_id}")
        return replace(meta_for(ref), chapters=[])

    report = ingest(
        "https://example/video", harness.cfg, runtime=harness.runtime(fetch_meta=chapterless)
    )

    result = report.results[0]
    assert result.failed_stage is Stage.NOTES
    assert result.status is None, "nothing was written, so there is nothing to mark"
    assert "segmentation prompt" in (result.error or "")
    assert harness.tools.calls == [], "not one byte was downloaded"
    assert harness.count("captions") == 0
    assert not bundle_of(harness, harness.refs[0]).exists()

    entries = state.load_pending(harness.cfg.library_root)
    assert [(entry.ref.video_id, entry.failed_stage) for entry in entries] == [
        (harness.refs[0].video_id, Stage.NOTES)
    ]


def test_a_prompt_version_the_build_does_not_ship_aborts_the_run(
    harness: Harness, config_factory
):
    """`notes.synthesize` refuses this too — at the top of stage 9, after every
    vision call of stage 8 has been paid for. The configuration is wrong before
    the run starts, and it is wrong for every video in it."""
    harness.cfg = config_factory(prompt_versions={"frame": "frame/2"})
    harness.client = RaisingClient()

    with pytest.raises(ValueError, match="prompt version mismatch"):
        ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.events == [], "not even the URL was resolved"
    assert not state.pending_path(harness.cfg.library_root).exists()


def test_a_prompt_version_mismatch_costs_one_video_nothing(harness: Harness, config_factory):
    """`ingest_video` gets no run-level check, so it makes the same one itself."""
    harness.cfg = config_factory(prompt_versions={"chapter": "chapter/7"})
    harness.client = RaisingClient()

    result = ingest_video(harness.refs[0], harness.cfg, runtime=harness.runtime())

    # Recorded against the stage that cannot run — `chapter/N` is the notes
    # prompt — rather than against whichever stage was next.
    assert result.failed_stage is Stage.NOTES
    assert result.status is None
    assert harness.tools.calls == []
    assert harness.count("captions") == 0


def test_a_frame_prompt_mismatch_is_recorded_against_the_describe_stage(
    harness: Harness, config_factory
):
    harness.cfg = config_factory(prompt_versions={"frame": "frame/9"})
    harness.client = RaisingClient()

    result = ingest_video(harness.refs[0], harness.cfg, runtime=harness.runtime())

    assert result.failed_stage is Stage.DESCRIBE


# --------------------------------------------------------------------------- #
# The frame budget
# --------------------------------------------------------------------------- #


def test_the_frame_budget_fails_at_frames_and_spends_nothing(harness: Harness, config_factory):
    """`Stage.FRAMES` is the frame-budget failure stage. There is no
    `Stage.SAMPLE`, whatever SPEC's frame-budget paragraph used to say — and the
    abort lands before a single vision call, which is the only thing that makes
    the cap a cost bound at all."""
    harness.cfg = config_factory(max_kept_frames=1)
    harness.client = RaisingClient()

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    result = report.results[0]
    assert result.failed_stage is Stage.FRAMES
    assert result.status is BundleStatus.PARTIAL
    assert "max_kept_frames=1" in (result.error or "")
    assert "dhash_threshold=8" in (result.error or "")

    bundle = bundle_of(harness, harness.refs[0])
    assert not is_complete(bundle)
    assert read_transcript(bundle) is not None, "the transcript was already paid for"
    assert harness.leftover_media() == []


def test_the_budget_failure_is_not_retried(harness: Harness, config_factory):
    """It fails identically until somebody raises a threshold. That is a
    decision to make, not a condition to retry into."""
    harness.cfg = config_factory(max_kept_frames=1)
    harness.client = RaisingClient()

    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert harness.count("sample") == 1


# --------------------------------------------------------------------------- #
# The temp directory
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("at", ["media", "audio", "transcribe", "sample"])
def test_the_temp_directory_is_gone_on_every_exit_path(harness: Harness, at: str):
    """Including the paths nobody exercises by hand. A playlist that fails
    partway must not leave tens of gigabytes behind."""
    harness.fail(at)

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.failed
    assert harness.leftover_media() == []


def test_cleanup_does_not_touch_anything_already_in_the_bundle(harness: Harness):
    """Cleanup handed the wrong path is a data-loss bug that only shows up on
    the failure path. Two failing runs in a row: the second must find the
    first's bundle byte-for-byte where it left it."""
    harness.client = SelectiveClient(FakeClient(), fail_structured=Boom("vision is down"))
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    bundle = bundle_of(harness, harness.refs[0])
    before = digest_tree(bundle)
    assert set(before) == {"transcript.md", "frames/t000000.jpg", "frames/t000008.jpg"}

    ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert digest_tree(bundle) == before
    assert harness.leftover_media() == []


def test_the_media_temp_root_may_not_live_inside_the_library(harness: Harness):
    """Teardown is an `rmtree`. A temp root under the library root would put
    that call one bug away from a bundle."""
    harness.tmp_root = harness.cfg.library_root / "tmp"

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.results[0].failed_stage is Stage.MEDIA
    assert "inside the library root" in (report.results[0].error or "")


# --------------------------------------------------------------------------- #
# The invariant
# --------------------------------------------------------------------------- #
#
# Everything above is one example each. This is the property: across a failure
# injected at *every* stage, with several shapes of exception, and whether or
# not the bundle already had files in it, no bundle ends up in a state the guard
# reads as complete.


#: Every point in the pipeline a fault can be injected at, and the stage the
#: orchestrator must record for it. `finalize` is injected by monkeypatching
#: `state.record_bundle`, which is the first thing after `mark_complete` — the
#: one place a failure arrives at a bundle that really is finished.
INJECTION_POINTS: list[tuple[str, Stage]] = [
    ("metadata", Stage.METADATA),
    ("captions", Stage.CAPTIONS),
    ("media", Stage.MEDIA),
    ("audio", Stage.MEDIA),
    ("transcribe", Stage.TRANSCRIBE),
    ("sample", Stage.FRAMES),
    ("dedup", Stage.FRAMES),
    ("budget", Stage.FRAMES),
    ("describe", Stage.DESCRIBE),
    ("notes", Stage.NOTES),
    ("finalize", Stage.FINALIZE),
]

#: Shapes of failure. A `RuntimeError` nobody planned for, an `OSError` (which
#: is transient, so the run retries it and has to be idempotent about it), and a
#: `ValueError`, which is what a contract violation inside a stage looks like.
INJECTED_ERRORS: list[BaseException] = [
    Boom("injected"),
    OSError("the disk went away"),
    ValueError("a stage was handed something it could not use"),
]

def _apply(harness: Harness, at: str, exc: BaseException, monkeypatch) -> Runtime:
    """A runtime that fails at `at`, however that stage has to be reached."""
    if at == "dedup":
        def dedup(frames: list[Frame], threshold: int) -> list[Frame]:
            raise exc

        return harness.runtime(dedup=dedup)
    if at == "budget":
        # Not an injected exception at all: the real `enforce_budget`, over a
        # real cap the real dedup exceeds. The stage still has to be `frames`.
        harness.cfg = replace(harness.cfg, max_kept_frames=1)
        return harness.runtime()
    if at == "describe":
        harness.client = SelectiveClient(FakeClient(), fail_structured=exc)
        return harness.runtime()
    if at == "notes":
        harness.client = SelectiveClient(FakeClient(), fail_text=exc)
        return harness.runtime()
    if at == "finalize":
        def record_bundle(root: Path, video_id: str, bundle: Path) -> None:
            raise exc

        monkeypatch.setattr(state, "record_bundle", record_bundle)
        return harness.runtime()
    return harness.fail(at, exc).runtime()


def _assert_not_complete(harness: Harness, report, expected: Stage) -> None:
    """The invariant, stated five ways, plus everything that must still hold."""
    root = harness.cfg.library_root
    video_id = harness.refs[0].video_id
    result = report.results[0]
    bundle = result.bundle

    assert read_status(bundle) is not BundleStatus.COMPLETE
    assert not is_complete(bundle)
    assert not is_processed(root, video_id)
    assert result.status is not BundleStatus.COMPLETE
    assert not result.skipped
    assert result.failed_stage is expected

    # The video is still outstanding work, and the temp directory is gone.
    entries = state.load_pending(root)
    assert [entry.ref.video_id for entry in entries] == [video_id]
    assert entries[0].failed_stage is result.failed_stage
    assert entries[0].attempts >= 1
    assert harness.leftover_media() == []

    # A bundle that exists at all is one a later run can pick up from.
    frontmatter = read_frontmatter(bundle)
    if frontmatter is not None:
        assert frontmatter.status is BundleStatus.PARTIAL


@pytest.mark.parametrize("error", INJECTED_ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(("at", "expected"), INJECTION_POINTS, ids=[p[0] for p in INJECTION_POINTS])
def test_no_injected_failure_leaves_a_bundle_the_guard_reads_as_complete(
    harness: Harness, monkeypatch, at: str, expected: Stage, error: BaseException
):
    runtime = _apply(harness, at, error, monkeypatch)

    report = ingest("https://example/video", harness.cfg, runtime=runtime)

    _assert_not_complete(harness, report, expected)


#: The stages that still run when a bundle already holds a transcript and its
#: frames. Injecting at an earlier one on this path proves nothing: the stage is
#: skipped, and the run correctly completes.
RESUMED_INJECTION_POINTS = [
    (at, stage) for at, stage in INJECTION_POINTS if at in {"describe", "notes", "finalize"}
]


@pytest.mark.parametrize("error", INJECTED_ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(
    ("at", "expected"),
    RESUMED_INJECTION_POINTS,
    ids=[point[0] for point in RESUMED_INJECTION_POINTS],
)
def test_no_injected_failure_completes_a_resumed_bundle(
    harness: Harness, monkeypatch, at: str, expected: Stage, error: BaseException
):
    """The same sweep against the dangerous shape: most of the bundle exists.

    A bundle with a transcript and a full set of frames is one stage away from
    looking finished, and it is the shape every retry starts from.
    """
    harness.client = SelectiveClient(FakeClient(), fail_structured=Boom("stop after frames"))
    ingest("https://example/video", harness.cfg, runtime=harness.runtime())
    harness.client = FakeClient()
    harness.events.clear()
    assert read_transcript(bundle_of(harness, harness.refs[0])) is not None

    runtime = _apply(harness, at, error, monkeypatch)
    report = ingest("https://example/video", harness.cfg, runtime=runtime)

    _assert_not_complete(harness, report, expected)
    assert harness.count("media") == 0, "a resumed run re-downloads nothing"


def test_the_property_sweep_covers_every_stage_a_video_can_fail_at():
    """The sweep is only a property if the list is the whole list.

    `resolve` is missing on purpose: it fails before there is a work list, a
    bundle, or a video to record anything against.
    """
    covered = {stage for _, stage in INJECTION_POINTS}
    assert covered == set(Stage) - {Stage.RESOLVE}


# --------------------------------------------------------------------------- #
# ingest_video on its own
# --------------------------------------------------------------------------- #


def test_ingest_video_runs_one_video_and_probes_the_binary_itself(harness: Harness):
    """`ingest` probes once for the run and passes the answer down. Called on its
    own, `ingest_video` has nobody to pass it one — and a bundle recording
    `whisper_binary_version: "unknown"` is the silent result of forgetting."""
    result = ingest_video(harness.refs[0], harness.cfg, runtime=harness.runtime())

    assert result.status is BundleStatus.COMPLETE
    assert harness.count("whisper_version") == 1
    frontmatter = read_frontmatter(result.bundle)
    assert frontmatter is not None
    assert frontmatter.provenance.whisper_binary_version == WHISPER_VERSION


def test_the_runtime_defaults_are_the_production_stages():
    """The seam is a test seam. Its defaults have to be the real thing, or the
    tests above are asserting about a pipeline nobody runs."""
    from yt2k import describe as describe_module
    from yt2k import frames as frames_module
    from yt2k import media as media_module
    from yt2k import metadata as metadata_module
    from yt2k import notes as notes_module
    from yt2k import resolve as resolve_module
    from yt2k import transcribe as transcribe_module

    runtime = Runtime()
    assert runtime.resolve is resolve_module.resolve
    assert runtime.fetch_meta is metadata_module.fetch_meta
    assert runtime.whisper_version is transcribe_module.whisper_version
    assert runtime.transcribe is transcribe_module.transcribe
    assert runtime.open_media is media_module.fetched_media
    assert runtime.extract_audio is media_module.extract_audio
    assert runtime.sample is frames_module.sample
    assert runtime.dedup is frames_module.dedup
    assert runtime.describe is describe_module.describe_stage
    assert runtime.synthesize is notes_module.synthesize
    assert runtime.tmp_root not in runtime.tmp_root.parents


def test_a_resolve_failure_aborts_the_run_before_anything_is_queued(harness: Harness):
    harness.fail("resolve")

    with pytest.raises(Boom):
        ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert not state.pending_path(harness.cfg.library_root).exists()


def test_a_lifetime_attempt_count_does_not_suppress_this_run(harness: Harness):
    """Finding 8: `attempts` is durable audit, not D14's per-run budget.

    A video that failed twice in previous runs must still be attempted today.
    D14 says "retried once *within a run*", and `ingest` keeps that count in its
    own control flow -- reading `PendingEntry.attempts` instead would be correct
    in run one and permanently wrong afterwards, quietly abandoning exactly the
    videos that have been failing.
    """
    ref = harness.refs[0]
    root = harness.cfg.library_root
    bundle = bundle_of(harness, ref)
    for _ in range(3):
        state.record_failure(root, ref, bundle, Stage.MEDIA, "a transient failure")
    before = {entry.ref.video_id: entry.attempts for entry in state.load_pending(root)}
    assert before[ref.video_id] >= 3

    report = ingest("https://example/video", harness.cfg, runtime=harness.runtime())

    assert report.succeeded, "a high lifetime attempt count must not skip the video"
    assert not state.load_pending(root), "a completed video clears its entry"
