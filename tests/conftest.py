"""Shared pytest fixtures.

Three rules this file enforces on every test that does not opt out:

1. **No test reads the developer's own config.** `~/.config/yt2k/config.toml`
   exists on the machine this was written on; a test whose result depends on it
   passes here and fails in CI, or worse, the other way round.
2. **No test can make a paid call.** Anthropic credentials are removed from the
   environment and the SDK's base URL is pointed at a closed port for everything
   not marked `api`, so an accidental real call fails in milliseconds instead of
   appearing on a bill.
3. **No test writes outside `tmp_path`.** The default `Config` points every path
   it owns -- library root, whisper binary, model weights -- inside the test's
   own directory.

Fixtures that need a tool the machine may not have (`say`, `ffmpeg`) skip rather
than fail. A missing tool must not read like a bug in the code under test.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

# `fixtures.media` imports as a plain module rather than an installed package.
# pytest usually inserts this directory anyway; doing it explicitly means a test
# run from an unusual working directory behaves the same as one from the root.
sys.path.insert(0, str(Path(__file__).parent))

from fixtures import media  # noqa: E402

from yt2k.config import CONFIG_PATH_ENV_VAR, load_config  # noqa: E402
from yt2k.llm import FakeClient, RaisingClient  # noqa: E402
from yt2k.types import (  # noqa: E402
    BundleStatus,
    Chapter,
    Config,
    Frame,
    FrameDescription,
    FrameType,
    Frontmatter,
    Provenance,
    Segment,
    Transcript,
    VideoMeta,
    VideoRef,
)

FIXTURE_ROOT = Path(__file__).parent / "fixtures"
YTDLP_FIXTURES = FIXTURE_ROOT / "ytdlp"

#: The tool version tests record in provenance. A literal rather than the real
#: `yt2k.TOOL_VERSION`: it is a recorded-only field, and a staleness test that
#: silently changed meaning on every release bump would be worse than useless.
TEST_TOOL_VERSION = "0.0.0-test"


# --------------------------------------------------------------------------- #
# Isolation
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _isolate_environment(request: pytest.FixtureRequest, monkeypatch) -> None:
    monkeypatch.delenv(CONFIG_PATH_ENV_VAR, raising=False)
    if request.node.get_closest_marker("api") is None:
        # Belt and braces against SPEC's "no test ever makes a paid call": no
        # credential to authenticate with, and a base URL that refuses.
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@pytest.fixture
def library_root(tmp_path: Path) -> Path:
    """An empty library root. Bundles and `.state/` go under here."""
    root = tmp_path / "library"
    root.mkdir()
    return root


@pytest.fixture
def config_factory(tmp_path: Path, library_root: Path):
    """Build a `Config` with defaults for everything you do not override.

        cfg = config_factory(dhash_threshold=12, dry_run=True)

    Reads no config file: the path handed to `load_config` deliberately does not
    exist, so the result is defaults-plus-overrides and nothing else.
    """

    def build(**overrides: Any) -> Config:
        base: dict[str, Any] = {
            "library_root": library_root,
            "whisper_binary": tmp_path / "bin" / "whisper-cli",
            "whisper_model_path": tmp_path / "models" / "ggml-large-v3.bin",
        }
        base.update(overrides)
        return load_config(
            overrides=base, config_path=tmp_path / "absent-config.toml"
        )

    return build


@pytest.fixture
def config(config_factory) -> Config:
    """The default `Config`, pointed entirely inside `tmp_path`."""
    return config_factory()


@pytest.fixture
def provenance(config: Config) -> Provenance:
    return config.provenance(TEST_TOOL_VERSION, whisper_binary_version="1.9.2")


# --------------------------------------------------------------------------- #
# LLM clients
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_client() -> FakeClient:
    """A counting, recording client. See `yt2k.llm.FakeClient`."""
    return FakeClient()


@pytest.fixture
def raising_client() -> RaisingClient:
    """A client that fails if called at all.

    Use it for the three "spends nothing here" criteria: the frame-budget abort
    (M6), notes resumed from `descriptions.json` (M7), and
    `refresh-stale --dry-run` (M9).
    """
    return RaisingClient()


class SleepRecorder:
    """A drop-in for `time.sleep` that records instead of waiting.

    Pass it to `RetryingClient(sleep=...)` so a backoff test asserts on the
    delays rather than sitting through them.
    """

    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleep_recorder() -> SleepRecorder:
    return SleepRecorder()


# --------------------------------------------------------------------------- #
# Canonical domain objects
# --------------------------------------------------------------------------- #


@pytest.fixture
def video_ref() -> VideoRef:
    return VideoRef(
        video_id="dQw4w9WgXcQ",
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        title="Building a retry policy that does not lie",
        channel="Some Channel",
    )


@pytest.fixture
def video_meta(video_ref: VideoRef) -> VideoMeta:
    """A chaptered video. For the chapterless path, replace `chapters` with []."""
    return VideoMeta(
        ref=video_ref,
        upload_date=date(2026, 3, 14),
        duration_seconds=600,
        language="en",
        chapters=[
            Chapter(start=0, end=184, title="Intro"),
            Chapter(start=184, end=420, title="Architecture"),
            Chapter(start=420, end=600, title="Wrapping up"),
        ],
    )


@pytest.fixture
def transcript() -> Transcript:
    return Transcript(
        language="en",
        segments=[
            Segment(start=0.0, end=6.0, text="Today we are looking at retries."),
            Segment(start=184.0, end=191.0, text="Here is the architecture."),
            Segment(start=252.0, end=258.5, text="The backoff doubles each attempt."),
            Segment(start=420.0, end=427.0, text="That is everything, thanks."),
        ],
    )


@pytest.fixture
def frame_descriptions() -> list[FrameDescription]:
    """Four described frames, one of them `talking_head`.

    M6 asserts `descriptions.json` holds every kept frame including the talking
    head; M7 asserts `frames_for` drops it before the call. Both halves need a
    talking head in the fixture, so it is here rather than in either test.
    """
    return [
        FrameDescription(
            frame=Frame(timestamp=12.0, path=Path("frames/t000012.jpg")),
            description="Title slide naming the talk.",
            on_screen_text="Building a retry policy that does not lie",
            frame_type=FrameType.SLIDE,
        ),
        FrameDescription(
            frame=Frame(timestamp=190.0, path=Path("frames/t000310.jpg")),
            description="The speaker on camera with no visual content.",
            on_screen_text="",
            frame_type=FrameType.TALKING_HEAD,
        ),
        FrameDescription(
            frame=Frame(timestamp=252.0, path=Path("frames/t000412.jpg")),
            description="A flowchart of the retry path, showing the give-up branch.",
            on_screen_text="retry -> backoff -> give up",
            frame_type=FrameType.DIAGRAM,
        ),
        FrameDescription(
            frame=Frame(timestamp=430.0, path=Path("frames/t000710.jpg")),
            description="The backoff helper, four lines of Python.",
            on_screen_text="def backoff(attempt):\n    return 2 ** attempt",
            frame_type=FrameType.CODE,
        ),
    ]


@pytest.fixture
def frontmatter(video_meta: VideoMeta, provenance: Provenance) -> Frontmatter:
    """A complete bundle's frontmatter. `failed_stage` is None iff complete."""
    return Frontmatter(
        meta=video_meta,
        frame_count=4,
        processed_at=datetime(2026, 8, 17, 14, 22, 5, tzinfo=UTC),
        status=BundleStatus.COMPLETE,
        failed_stage=None,
        provenance=provenance,
    )


# --------------------------------------------------------------------------- #
# Captured yt-dlp payloads
# --------------------------------------------------------------------------- #


@pytest.fixture
def ytdlp_payload():
    """Load a saved `yt-dlp -J` payload by stem.

        payload = ytdlp_payload("video_with_chapters")

    See `tests/fixtures/README.md` for what each one is and how it was captured.
    """
    import json

    def load(name: str) -> dict[str, Any]:
        path = YTDLP_FIXTURES / f"{name}.json"
        if not path.exists():
            available = sorted(p.stem for p in YTDLP_FIXTURES.glob("*.json"))
            raise AssertionError(f"no fixture {name!r}; have {available}")
        return json.loads(path.read_text(encoding="utf-8"))

    return load


# --------------------------------------------------------------------------- #
# Generated media
# --------------------------------------------------------------------------- #


@pytest.fixture
def frames_dir(tmp_path: Path) -> Path:
    path = tmp_path / "frames"
    path.mkdir()
    return path


@pytest.fixture
def identical_frames(frames_dir: Path) -> list[Path]:
    """Five byte-identical frames. Dedup must keep exactly one."""
    return media.identical_frames(frames_dir, 5)


@pytest.fixture
def drift_frames(frames_dir: Path) -> list[Path]:
    """Eight frames, each 4 bits from the last and 28 from the first.

    Under the required policy (compare against the last *kept* frame) this keeps
    frames 0, 2, 4 and 6 at the default threshold of 8. Under
    compare-against-predecessor it keeps only frame 0 — which is the bug.
    """
    return media.drift_frames(frames_dir, 8)


@pytest.fixture
def abrupt_change_frames(frames_dir: Path) -> list[Path]:
    """Four identical frames, a hard cut, then three more. Keeps exactly two."""
    return media.abrupt_change_frames(frames_dir)


@pytest.fixture
def slide_image(tmp_path: Path) -> Path:
    """A drawn slide with legible text — see `media.SLIDE_LINES`."""
    return media.slide_frame(tmp_path)


@pytest.fixture
def tone_audio(tmp_path: Path) -> Path:
    """Two seconds of 16 kHz mono sine. No speech; plumbing tests only."""
    return media.tone_wav(tmp_path)


@pytest.fixture
def spoken_audio(tmp_path: Path) -> Path:
    """Real synthesized speech containing `media.UNUSUAL_PROPER_NOUN`."""
    try:
        return media.spoken_wav(tmp_path)
    except media.FixtureUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """A six-second H.264 video with an audio track."""
    try:
        return media.synthetic_video(tmp_path)
    except media.FixtureUnavailable as exc:
        pytest.skip(str(exc))
