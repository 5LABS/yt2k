"""Shared types.

Every module imports this one and no module may edit it. Frozen dataclasses; no
dicts cross a module boundary.

The design decisions recorded in IMPLEMENTATION.md's "Shared types" section are
preserved here deliberately and are noted at the point they apply.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

__all__ = [
    "BundleStatus",
    "Chapter",
    "Config",
    "Frame",
    "FrameDescription",
    "FrameType",
    "Frontmatter",
    "IngestResult",
    "PendingEntry",
    "Provenance",
    "RunReport",
    "Segment",
    "Stage",
    "Transcript",
    "VideoMeta",
    "VideoRef",
]


class Stage(StrEnum):
    """The name a failure is recorded under.

    Names rather than SPEC's pipeline numbers: `failed_stage` stores these, and a
    name does not shift when a stage is inserted ahead of it.
    """

    RESOLVE = "resolve"
    METADATA = "metadata"
    CAPTIONS = "captions"
    MEDIA = "media"
    TRANSCRIBE = "transcribe"
    FRAMES = "frames"
    DESCRIBE = "describe"
    NOTES = "notes"
    FINALIZE = "finalize"


class BundleStatus(StrEnum):
    """The recorded state of a bundle on disk.

    No third member for "absent". `read_status` returns `BundleStatus | None`, so
    a missing bundle cannot be confused with a recorded state.
    """

    COMPLETE = "complete"
    PARTIAL = "partial"


class FrameType(StrEnum):
    """What a kept frame contains. Drives rendering, never retention (D3)."""

    SLIDE = "slide"
    CODE = "code"
    DIAGRAM = "diagram"
    UI = "ui"
    TALKING_HEAD = "talking_head"
    OTHER = "other"


@dataclass(frozen=True)
class VideoRef:
    video_id: str
    url: str
    title: str
    channel: str


@dataclass(frozen=True)
class Chapter:
    start: int  # seconds
    end: int  # seconds
    title: str


@dataclass(frozen=True)
class VideoMeta:
    ref: VideoRef
    upload_date: date
    duration_seconds: int
    language: str
    chapters: list[Chapter]  # empty list, never None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    language: str
    segments: list[Segment]


@dataclass(frozen=True)
class Frame:
    timestamp: float
    path: Path  # serialised relative to the bundle


@dataclass(frozen=True)
class FrameDescription:
    frame: Frame
    description: str
    on_screen_text: str
    frame_type: FrameType


@dataclass(frozen=True)
class Provenance:
    """What a bundle was built with. Written into both files' frontmatter.

    Field names here are the Python names IMPLEMENTATION.md specifies. Two of
    them differ from the YAML keys SPEC.md's frontmatter block shows
    (`max_video_height` / `media_max_height`, `frame_concurrency` /
    `max_concurrent_calls`); `YAML_NAMES` and the two helpers below are the one
    place that mapping lives.
    """

    tool_version: str
    whisper_model: str
    whisper_binary_version: str  # recorded only, see SPEC's rationale
    vocabulary_token_budget: int  # semantic
    description_model: str
    notes_model: str
    interpret_frames: bool  # semantic: whether frames were described at all
    description_effort: str  # semantic: changes what the model produces
    notes_effort: str  # semantic
    dhash_threshold: int
    sample_interval_seconds: int
    max_kept_frames: int
    max_video_height: int
    transcript_window_seconds: int
    frame_concurrency: int
    prompt_versions: dict[str, str]

    # D21. Changing one of these means existing bundles were built differently
    # enough to be worth rebuilding. Everything else is recorded for the audit
    # trail and never marks a bundle stale.
    SEMANTIC_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "whisper_model",
            "vocabulary_token_budget",
            "description_model",
            "notes_model",
            "interpret_frames",
            "description_effort",
            "notes_effort",
            "dhash_threshold",
            "sample_interval_seconds",
            "max_kept_frames",
            "max_video_height",
            "transcript_window_seconds",
            "prompt_versions",
        }
    )

    # Recorded only. `tool_version` because a patch release changes nothing in
    # the output; `frame_concurrency` because fan-out changes throughput, not
    # content; `whisper_binary_version` as SPEC's deliberate judgment call — it
    # *can* change transcription, but treating it as semantic would stale the
    # whole library on every routine upstream upgrade.
    # (`processed_at` is the fourth recorded-only field and lives on Frontmatter.)
    RECORDED_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"tool_version", "whisper_binary_version", "frame_concurrency"}
    )

    # Fields whose provenance value is derived from the environment rather than
    # read from a Config knob. See Config.LOCATION_FIELDS for the other half of
    # the Config <-> Provenance correspondence.
    DERIVED_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"tool_version", "whisper_binary_version"}
    )

    # Python field name -> the key SPEC's frontmatter block uses. Only the two
    # renamed fields appear; everything else is identity.
    YAML_NAMES: ClassVar[dict[str, str]] = {
        "max_video_height": "media_max_height",
        "frame_concurrency": "max_concurrent_calls",
    }

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(f.name for f in fields(cls))

    def to_yaml_dict(self) -> dict[str, Any]:
        """Render to SPEC's `provenance:` block, key names and all."""
        out: dict[str, Any] = {}
        for f in fields(self):
            key = self.YAML_NAMES.get(f.name, f.name)
            value = getattr(self, f.name)
            out[key] = dict(value) if isinstance(value, dict) else value
        return out

    @classmethod
    def from_yaml_dict(cls, data: dict[str, Any]) -> Provenance:
        """Inverse of `to_yaml_dict`. Raises `ValueError` on a missing key.

        Callers reading a bundle off disk must treat that error as "this bundle
        is not complete" — never as a reason to abort a scan.
        """
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            key = cls.YAML_NAMES.get(f.name, f.name)
            if key not in data:
                raise ValueError(f"provenance is missing {key!r}")
            kwargs[f.name] = data[key]
        return cls(**kwargs)

    def semantic_differences(self, other: Provenance) -> frozenset[str]:
        """Semantic fields on which `self` and `other` disagree (D21).

        `prompt_versions` is compared entry by entry, so a changed, added or
        removed prompt version all count — reported as `prompt_versions.<name>`.
        A bundle is stale exactly when this returns a non-empty set.
        """
        differing: set[str] = set()
        for name in self.SEMANTIC_FIELDS:
            mine, theirs = getattr(self, name), getattr(other, name)
            if name == "prompt_versions":
                for key in set(mine) | set(theirs):
                    if mine.get(key) != theirs.get(key):
                        differing.add(f"prompt_versions.{key}")
            elif mine != theirs:
                differing.add(name)
        return frozenset(differing)


@dataclass(frozen=True)
class Frontmatter:
    """The YAML block both `notes.md` and `transcript.md` carry (D15).

    `meta` is nested rather than copied field-by-field and is flattened on write
    to SPEC's shape — one source of truth beats copying eight fields.

    Invariant: `failed_stage` is set iff `status` is PARTIAL. It is *not*
    enforced in the constructor, deliberately: `bundle.py` has to be able to
    represent whatever is actually on disk in order to decide it is incomplete,
    and a validating constructor would turn a hand-edited file into an exception
    on the read path instead of a `False` from `is_complete`.
    """

    meta: VideoMeta  # supplies title, video_id, url, channel, ...
    frame_count: int
    processed_at: datetime
    status: BundleStatus
    failed_stage: Stage | None
    provenance: Provenance


@dataclass(frozen=True)
class PendingEntry:
    """One row of `pending.json`.

    `failed_stage`/`error` are None while queued *and* after a crash that
    recorded no failure — `open_queue` writes every video up front, so that is
    the common shape, not an edge case.

    **`attempts` is a lifetime counter, not a this-run one.** It survives
    across runs deliberately: it is the durable record of how often a video
    has been tried. D14's "retried once within a run" is a *different*
    number, and `pipeline.ingest` keeps it in its own control flow rather
    than reading this field.

    Do not implement D14 as `if entry.attempts >= 2: skip`. That is right in
    run one and permanently wrong afterwards — a video carrying `attempts: 1`
    from last week would be abandoned after a single failure today, and once
    it reached 2 `retry-pending` would never touch it again.
    """

    ref: VideoRef
    bundle_path: Path
    failed_stage: Stage | None
    error: str | None
    attempts: int  # 0 for a freshly queued entry
    last_attempt_at: datetime | None


@dataclass(frozen=True)
class Config:
    """The effective configuration for one invocation.

    Every field except the two per-invocation flags has a `Provenance`
    counterpart, which is SPEC's "every configurable value appears in
    provenance" rule written as code — with the documented exception of
    `LOCATION_FIELDS` below. `provenance()` is the only place that mapping
    lives; `tests/test_config.py` compares the two field sets so a knob added on
    one side only fails.
    """

    library_root: Path
    whisper_binary: Path  # the whisper-cli executable, >= v1.8.1
    whisper_model: str  # "large-v3" -- the name in provenance
    whisper_model_path: Path  # the weights on disk
    vocabulary_token_budget: int  # 150, of whisper's hard 223 ceiling
    description_model: str
    notes_model: str
    interpret_frames: bool  # False -- Vision supplies text, a human picks
    description_effort: str  # "high" -- see llm.DEFAULT_EFFORT
    notes_effort: str
    dhash_threshold: int
    sample_interval_seconds: int
    max_kept_frames: int  # 300 (D8's cost bound, applied per video)
    max_video_height: int  # 1080
    transcript_window_seconds: int  # 30
    frame_concurrency: int  # 4-6 (D20)
    prompt_versions: dict[str, str]
    #: Obsidian vault to emit per-video notes into (vault.write_note) after a
    #: bundle completes. None = no vault emission. A location, not a knob.
    vault_root: Path | None
    force: bool  # per-invocation; never in provenance
    dry_run: bool  # per-invocation; never in provenance

    # Per-invocation flags. SPEC: "never in provenance".
    PER_INVOCATION_FIELDS: ClassVar[frozenset[str]] = frozenset({"force", "dry_run"})

    # Filesystem locations, not knobs. They say where something lives, not what
    # it does, so recording them would pin a bundle's provenance to one machine
    # and would stale the library on a path change that altered nothing. Each is
    # represented in provenance by what it *means*:
    #   whisper_binary     -> whisper_binary_version
    #   whisper_model_path -> whisper_model
    #   library_root       -> the bundle's own location; recording it is circular
    #   vault_root         -> where a *view* of the bundle goes; the bundle is
    #                         identical whether or not a vault note was emitted
    # Adding a field here is a deliberate act that needs the same justification.
    LOCATION_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"library_root", "whisper_binary", "whisper_model_path", "vault_root"}
    )

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(f.name for f in fields(cls))

    def provenance(
        self, tool_version: str, *, whisper_binary_version: str = "unknown"
    ) -> Provenance:
        """The provenance record this configuration produces.

        `whisper_binary_version` is not configurable — it is read off the binary
        by `transcribe.whisper_version()` at startup, which `config.py` must not
        import or shell out to. The pipeline passes it in. The default is
        deliberately a legible placeholder rather than an empty string: it is a
        recorded-only field, so it never affects staleness, but a bundle written
        without it should say so out loud in its own frontmatter.
        """
        return Provenance(
            tool_version=tool_version,
            whisper_model=self.whisper_model,
            whisper_binary_version=whisper_binary_version,
            vocabulary_token_budget=self.vocabulary_token_budget,
            description_model=self.description_model,
            notes_model=self.notes_model,
            interpret_frames=self.interpret_frames,
            description_effort=self.description_effort,
            notes_effort=self.notes_effort,
            dhash_threshold=self.dhash_threshold,
            sample_interval_seconds=self.sample_interval_seconds,
            max_kept_frames=self.max_kept_frames,
            max_video_height=self.max_video_height,
            transcript_window_seconds=self.transcript_window_seconds,
            frame_concurrency=self.frame_concurrency,
            prompt_versions=dict(self.prompt_versions),
        )


@dataclass(frozen=True)
class IngestResult:
    ref: VideoRef
    bundle: Path
    status: BundleStatus | None  # None when skipped -- nothing ran
    failed_stage: Stage | None
    error: str | None
    skipped: bool  # guard hit: neither success nor failure


@dataclass(frozen=True)
class RunReport:
    """One run's outcome. Counts are derived from `results`, never stored --
    two places to update is one place to forget."""

    results: list[IngestResult]
    started_at: datetime
    finished_at: datetime

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def skipped(self) -> list[IngestResult]:
        """Videos the guard dropped. Nothing ran; neither success nor failure."""
        return [r for r in self.results if r.skipped]

    @property
    def succeeded(self) -> list[IngestResult]:
        return [
            r for r in self.results if not r.skipped and r.status is BundleStatus.COMPLETE
        ]

    @property
    def failed(self) -> list[IngestResult]:
        """Everything that ran and did not reach `complete`.

        Includes the videos that died before a bundle status was ever written
        (`status is None`, `skipped` False) as well as the partials, so
        `total == len(succeeded) + len(failed) + len(skipped)` always holds.
        """
        return [
            r
            for r in self.results
            if not r.skipped and r.status is not BundleStatus.COMPLETE
        ]

    @property
    def partial(self) -> list[IngestResult]:
        """The subset of `failed` that left a bundle marked `partial` on disk."""
        return [r for r in self.results if r.status is BundleStatus.PARTIAL]

    @property
    def duration(self) -> timedelta:
        return self.finished_at - self.started_at
