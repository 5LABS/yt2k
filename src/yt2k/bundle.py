"""Bundle paths, frontmatter I/O, and the skip guard (D8, D14, D21).

Every other module writes into a bundle; this one decides what a bundle *is* and
whether it counts as done. Three rules hold everywhere below.

**Fail toward redoing work.** A bundle that cannot be read — no frontmatter, a
truncated block, unparseable YAML, a missing provenance key, a `status` string
this version does not know — is *incomplete*, never complete, and reading it
never raises. Re-ingesting a video that was already fine costs time; skipping one
that was not costs the user a hole in their library that nothing reports.

**`transcript.md` is authoritative for `status`** (SPEC, "Frontmatter"). It is
written first and exists in every bundle worth skipping; `notes.md` is absent in
every bundle that failed before synthesis, so a guard reading it would treat
those as unprocessed. `notes.md` carries the same block for self-containedness,
and `read_status` deliberately does not fall back to it: a `notes.md` left behind
by an older run saying `complete` must not outvote the transcript.

**The slug path is presentation.** `is_processed` resolves by `video_id` through
`.state/index.json` (see `state.py`), never by recomputing a path from the
current channel and title. Renaming a channel or editing a title changes the path
and not the identity, and a path-keyed guard would re-ingest the whole playlist
into a second set of bundles at the new slugs.

## The frontmatter write contract

`write_frontmatter` is how a bundle first acquires a block: it creates
`transcript.md` if that file does not exist yet, and updates every document that
does, preserving each body verbatim. The transcribe stage should call it as soon
as `transcript.md` has content, with `status=PARTIAL` and `failed_stage=None`
("started, nothing has failed yet"). `mark_partial` and `mark_complete` then flip
just that pair in place — which is why they need no `Frontmatter` argument, and
why they raise `BundleError` on a bundle that has no block to update. Before that
point a bundle has no state of its own and `pending.json` is the only record,
which is exactly what it is for.

## Slug collisions (IMPLEMENTATION.md M1 leaves this open)

`bundle_path` **always** ends the video directory with the video id:

    <root>/<channel-slug>/<title-slug>-<video_id>/

Not "on collision" — always. Appending it only when something is already there
would make `bundle_path` a function of the filesystem rather than of its
arguments, so the same video would resolve to different paths depending on the
order videos were ingested in. Unconditional means two videos sharing a channel
and a title get two directories with no lookup, and one video always gets one
path. The cost is a slightly uglier directory name, which is presentation, which
is the layer that was already declared not to matter.
"""

from __future__ import annotations

import json
import os
import string
import tempfile
import unicodedata
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from yt2k.types import (
    BundleStatus,
    Chapter,
    Frontmatter,
    Provenance,
    Stage,
    VideoMeta,
    VideoRef,
)

__all__ = [
    "DESCRIPTIONS_NAME",
    "DOCUMENT_NAMES",
    "FRAMES_DIRNAME",
    "NOTES_NAME",
    "REQUIRED_ARTIFACTS",
    "TRANSCRIPT_NAME",
    "BundleError",
    "atomic_write_text",
    "bundle_path",
    "format_timestamp",
    "is_complete",
    "is_complete_record",
    "is_processed",
    "is_stale",
    "mark_complete",
    "mark_partial",
    "missing_artifacts",
    "parse_frontmatter",
    "parse_timestamp",
    "read_frontmatter",
    "read_status",
    "render_frontmatter",
    "slugify",
    "stale_differences",
    "write_frontmatter",
]

#: Written first, and the only document `read_status` trusts.
TRANSCRIPT_NAME = "transcript.md"
NOTES_NAME = "notes.md"

#: Every document that carries the frontmatter block (D15). Transcript first:
#: the order is load-bearing for `write_frontmatter`, which creates the
#: transcript when it is missing and only updates the rest.
DOCUMENT_NAMES = (TRANSCRIPT_NAME, NOTES_NAME)

FRAMES_DIRNAME = "frames"

#: The describe stage's artifact, inside `FRAMES_DIRNAME`. Defined here rather
#: than in `describe.py` because this module owns the bundle layout and
#: `describe` already imports from it -- the reverse would be a cycle.
DESCRIPTIONS_NAME = "descriptions.json"

#: Every artifact that must exist before a bundle may be called complete.
#: `mark_complete` enforces this; see its docstring for why the check lives on
#: the write rather than on the read.
REQUIRED_ARTIFACTS = (
    TRANSCRIPT_NAME,
    NOTES_NAME,
    f"{FRAMES_DIRNAME}/{DESCRIPTIONS_NAME}",
)

#: Longest slug segment. Nothing forces this but the 255-byte filename limit;
#: 80 plus a 12-character id suffix leaves room to spare on every filesystem
#: this runs on.
SLUG_MAX_LENGTH = 80

_YAML_DELIMITER = "---"
_ID_SAFE_CHARACTERS = frozenset(string.ascii_letters + string.digits + "-_")


class BundleError(Exception):
    """An operation asked of a bundle that cannot support it.

    Raised by `mark_partial` / `mark_complete` when there is no frontmatter to
    update. Deliberately loud: silently doing nothing there would leave a bundle
    the caller believes is marked, and the whole point of the status field is
    that it is the one thing the guard trusts.
    """


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def slugify(text: str, *, fallback: str = "untitled") -> str:
    """A filesystem-safe, human-readable directory name for `text`.

    Alphanumerics are kept and lowercased, everything else becomes a separator.
    Letters outside ASCII are kept rather than folded away: dropping them turns
    every title in a non-Latin script into the same empty string, and the id
    suffix already guarantees uniqueness. `fallback` covers the case where
    nothing survives — a title that is entirely punctuation, or `..`.
    """
    normalized = unicodedata.normalize("NFC", text)
    folded = "".join(character.lower() if character.isalnum() else "-" for character in normalized)
    slug = "-".join(part for part in folded.split("-") if part)
    return slug[:SLUG_MAX_LENGTH].strip("-") or fallback


def _safe_id(video_id: str) -> str:
    """`video_id` reduced to characters that cannot escape a directory.

    YouTube ids are already `[A-Za-z0-9_-]{11}`, so in practice this is the
    identity function. It exists for the case where they are not: an id
    containing `/` or `..` must not be able to steer `bundle_path` out of the
    library root. Case is preserved — YouTube ids are case-sensitive.
    """
    cleaned = "".join(
        character if character in _ID_SAFE_CHARACTERS else "-" for character in video_id
    )
    return "-".join(part for part in cleaned.split("-") if part) or "unknown-id"


def bundle_path(root: Path, channel: str, title: str, video_id: str) -> Path:
    """Where a video's bundle lives. A pure function of its arguments.

    Presentation only — nothing keys off the result (SPEC, "Bundle layout"). See
    the module docstring for why the id is always part of the directory name.
    """
    channel_slug = slugify(channel, fallback="unknown-channel")
    title_slug = slugify(title, fallback="untitled")
    return root / channel_slug / f"{title_slug}-{_safe_id(video_id)}"


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` so that a crash cannot leave it half-written.

    Content goes to a temporary file in the same directory, is flushed to the
    platform, and is then moved into place with `os.replace`, which is atomic on
    every filesystem this tool supports. A reader therefore sees either the
    previous file or the new one, never a truncated mixture. `pending.json` is
    the resume record for work already paid for, so "the process died during the
    write" has to be a case that costs nothing.

    Lives here rather than in `state.py` because `state.py` already imports this
    module and the reverse import would be a cycle. M1 owns two modules; a third
    for one helper is not its call to make.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    """Best effort: make the rename itself durable, not just the bytes."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:  # pragma: no cover -- platform without directory fds
        return
    try:
        os.fsync(descriptor)
    except OSError:  # pragma: no cover -- filesystem that refuses it
        pass
    finally:
        os.close(descriptor)


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


def format_timestamp(moment: datetime) -> str:
    """`2026-08-17T14:22:05Z`, the shape SPEC's frontmatter block shows.

    Naive input is read as UTC rather than as local time: a bundle written in one
    timezone and read in another must not appear to have been processed at a
    different instant. Precision is whole seconds, as SPEC's block shows, so a
    `processed_at` carrying microseconds does not survive a round trip — nothing
    reads that field for anything finer, and it is recorded-only (D21).
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_timestamp(value: Any) -> datetime:
    """Inverse of `format_timestamp`, tolerant of what a YAML loader hands back.

    PyYAML resolves an unquoted `...Z` timestamp to a *naive* datetime in UTC, so
    both a `datetime` and a string have to be accepted, and a naive result is
    always UTC. Raises `ValueError` on anything else — callers on a read path
    turn that into "this bundle is incomplete".
    """
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    raise ValueError(f"not a timestamp: {value!r}")


def _parse_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"not a date: {value!r}")


# --------------------------------------------------------------------------- #
# Frontmatter rendering
# --------------------------------------------------------------------------- #


class _FlowMap(dict):
    """A mapping rendered inline, so a chapter list reads as SPEC shows it."""


class _FrontmatterDumper(yaml.SafeDumper):
    """SafeDumper plus the two representers SPEC's shape needs."""


def _represent_flow_map(dumper: yaml.SafeDumper, data: _FlowMap) -> Any:
    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=True)


def _represent_datetime(dumper: yaml.SafeDumper, data: datetime) -> Any:
    # An explicit tag that the implicit resolver agrees with is omitted on
    # output, so this emits a plain `2026-08-17T14:22:05Z`.
    return dumper.represent_scalar("tag:yaml.org,2002:timestamp", format_timestamp(data))


_FrontmatterDumper.add_representer(_FlowMap, _represent_flow_map)
_FrontmatterDumper.add_representer(datetime, _represent_datetime)


def _frontmatter_to_yaml_dict(frontmatter: Frontmatter) -> dict[str, Any]:
    """The flattened shape SPEC's frontmatter block specifies.

    `Frontmatter` nests `VideoMeta`; the file does not. Provenance goes through
    `Provenance.to_yaml_dict()` because two of its keys are not the Python field
    names, and hand-writing them here would be the second place that mapping
    lives.
    """
    meta = frontmatter.meta
    return {
        "title": meta.ref.title,
        "video_id": meta.ref.video_id,
        "url": meta.ref.url,
        "channel": meta.ref.channel,
        "upload_date": meta.upload_date,
        "duration_seconds": meta.duration_seconds,
        "language": meta.language,
        "chapters": [
            _FlowMap(start=chapter.start, end=chapter.end, title=chapter.title)
            for chapter in meta.chapters
        ],
        "frame_count": frontmatter.frame_count,
        "processed_at": frontmatter.processed_at,
        "status": frontmatter.status.value,
        "failed_stage": frontmatter.failed_stage.value if frontmatter.failed_stage else None,
        "provenance": frontmatter.provenance.to_yaml_dict(),
    }


def render_frontmatter(frontmatter: Frontmatter) -> str:
    """The complete `---`-delimited block, trailing newline included.

    Public because the transcribe and synthesis stages assemble a document body
    and this block in one write. `write_frontmatter` is the right call when the
    file already exists.
    """
    body = yaml.dump(
        _frontmatter_to_yaml_dict(frontmatter),
        Dumper=_FrontmatterDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=1_000_000,  # never wrap: a folded title is legal YAML and unreadable
    )
    return f"{_YAML_DELIMITER}\n{body}{_YAML_DELIMITER}\n"


# --------------------------------------------------------------------------- #
# Frontmatter parsing
# --------------------------------------------------------------------------- #


def _split_document(text: str) -> tuple[str | None, str]:
    """`(yaml_block, body)`. The block is None when there is not a complete one.

    "Complete" means an opening `---` on the first line and a closing one later.
    A file cut off mid-block has no closing delimiter and yields None, which is
    how a truncated bundle ends up reading as incomplete rather than as whatever
    survived.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != _YAML_DELIMITER:
        return None, text
    for index in range(1, len(lines)):
        if lines[index].strip() == _YAML_DELIMITER:
            return "".join(lines[1:index]), "".join(lines[index + 1 :])
    return None, text


def _parse_chapters(raw: Any, duration_seconds: int) -> list[Chapter]:
    """SPEC's chapter list, whose entries may carry no `end`.

    SPEC's frontmatter block shows `{start, title}` only; `Chapter` also has an
    end. This module writes `end` as well — see `write_frontmatter` — and derives
    it here for blocks that do not carry one, from the next chapter's start and,
    for the last, the video duration.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("chapters is not a list")
    starts = [int(entry["start"]) for entry in raw]
    chapters: list[Chapter] = []
    for index, entry in enumerate(raw):
        end = entry.get("end")
        if end is None:
            end = starts[index + 1] if index + 1 < len(starts) else duration_seconds
        chapters.append(
            Chapter(start=starts[index], end=int(end), title=str(entry["title"]))
        )
    return chapters


def parse_frontmatter(text: str) -> Frontmatter | None:
    """The frontmatter of one document, or None if it does not have a usable one.

    Never raises. Absent, truncated, syntactically invalid, missing a required
    key, or carrying a `status` or `failed_stage` this version does not know: all
    of them are None, and every caller reads None as "not complete".
    """
    block, _ = _split_document(text)
    if block is None:
        return None
    try:
        data = yaml.safe_load(block)
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None

    try:
        reference = VideoRef(
            video_id=str(data["video_id"]),
            url=str(data["url"]),
            title=str(data["title"]),
            channel=str(data["channel"]),
        )
        duration_seconds = int(data["duration_seconds"])
        meta = VideoMeta(
            ref=reference,
            upload_date=_parse_date(data["upload_date"]),
            duration_seconds=duration_seconds,
            language=str(data["language"]),
            chapters=_parse_chapters(data.get("chapters"), duration_seconds),
        )
        failed = data.get("failed_stage")
        return Frontmatter(
            meta=meta,
            frame_count=int(data["frame_count"]),
            processed_at=parse_timestamp(data["processed_at"]),
            status=BundleStatus(data["status"]),
            failed_stage=Stage(failed) if failed is not None else None,
            provenance=Provenance.from_yaml_dict(data["provenance"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        # Every one of these is a bundle that cannot be trusted to describe
        # itself. `from_yaml_dict` raises ValueError on a missing provenance key,
        # which is the truncation case, and `BundleStatus(...)` raises it on a
        # status string from a future version.
        return None


def _read_document(bundle: Path, name: str) -> str | None:
    try:
        return (bundle / name).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # Missing file, a directory where a file should be, unreadable bytes.
        # All of them mean "this bundle does not say it is complete".
        return None


def read_frontmatter(bundle: Path) -> Frontmatter | None:
    """`transcript.md`'s frontmatter — the authoritative record for the bundle."""
    text = _read_document(bundle, TRANSCRIPT_NAME)
    return None if text is None else parse_frontmatter(text)


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #


def read_status(bundle: Path) -> BundleStatus | None:
    """What the bundle *says* it is. None when there is no readable record.

    This reports the recorded value; `is_complete` is the guard and applies one
    further consistency rule on top of it.
    """
    frontmatter = read_frontmatter(bundle)
    return None if frontmatter is None else frontmatter.status


def is_complete_record(frontmatter: Frontmatter | None) -> bool:
    """Whether a frontmatter record means "every stage ran".

    One rule, two callers: `is_complete` on a path, and `state.rebuild_index`
    over a scan that has already read the frontmatter.

    `status: complete` **and** no `failed_stage`. The second half is not
    redundant: `types.Frontmatter` deliberately does not enforce the "set iff
    partial" invariant in its constructor so that this module can represent a
    hand-edited file, and a file claiming both is contradictory. Contradictory
    resolves to incomplete, like everything else here.
    """
    if frontmatter is None:
        return False
    return frontmatter.status is BundleStatus.COMPLETE and frontmatter.failed_stage is None


def is_complete(bundle: Path) -> bool:
    """The path-level primitive. `status: partial` is not complete (D14).

    If this ever returns True for a partial bundle, re-runs silently skip exactly
    the videos that failed — which is the single failure this codebase is least
    able to detect by looking at it.
    """
    return is_complete_record(read_frontmatter(bundle))


def is_processed(root: Path, video_id: str) -> bool:
    """The D8 guard: has this video already been ingested completely?

    Resolves by id through `.state/index.json` and asks `is_complete` about
    whatever path comes back, so a channel rename or a title edit — which change
    the slug path and not the id — still hits.
    """
    # Imported here rather than at module scope: `state` imports this module for
    # its frontmatter reader, and a top-level import back would be a cycle.
    from yt2k import state

    resolved = state.resolve_bundle(root, video_id)
    return resolved is not None and is_complete(resolved)


# --------------------------------------------------------------------------- #
# Staleness (D21)
# --------------------------------------------------------------------------- #


def stale_differences(bundle: Path, current: Provenance) -> frozenset[str]:
    """Semantic provenance fields on which the bundle disagrees with `current`.

    Delegates to `Provenance.semantic_differences`, which owns the field split
    and the entry-by-entry `prompt_versions` comparison. `yt2k status` can name
    what changed instead of only that something did.
    """
    frontmatter = read_frontmatter(bundle)
    if frontmatter is None:
        return frozenset()
    return frontmatter.provenance.semantic_differences(current)


def is_stale(bundle: Path, current: Provenance) -> bool:
    """Whether the bundle was built with different *semantic* settings (D21).

    `tool_version`, `whisper_binary_version`, `frame_concurrency` and
    `processed_at` never make a bundle stale; every other provenance field does,
    including each `prompt_versions` entry.

    A bundle with no readable frontmatter is **not** stale. It is already not
    complete, so the guard reprocesses it on its own terms — reporting it as
    stale as well would put one broken bundle in two lists and invite
    `refresh-stale` to spend money on a directory it cannot even read.
    """
    return bool(stale_differences(bundle, current))


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def write_frontmatter(bundle: Path, frontmatter: Frontmatter) -> None:
    """Write the block into every document of the bundle, bodies preserved.

    `transcript.md` is created (with an empty body) if it does not exist yet, so
    that a bundle always has somewhere for its status to live; `notes.md` is only
    ever updated, never created, because a bundle that has not synthesized notes
    must not appear to have them.

    Raises `ValueError` for `status: complete` with a `failed_stage` — the one
    combination that lies in the dangerous direction. `partial` with no stage is
    allowed and is the correct record for "started, nothing has failed yet",
    which is also what a crash leaves behind.

    Chapters are written with their `end` as well as their `start`. SPEC's block
    shows only `start`, but `Chapter` carries both and deriving the end back from
    the next chapter's start is lossy whenever chapters do not abut. Readers that
    follow SPEC ignore the extra key, and `parse_frontmatter` still accepts a
    block without it.
    """
    if frontmatter.status is BundleStatus.COMPLETE and frontmatter.failed_stage is not None:
        raise ValueError(
            f"refusing to write status=complete with failed_stage="
            f"{frontmatter.failed_stage.value!r}: a bundle cannot be both"
        )

    block = render_frontmatter(frontmatter)
    bundle.mkdir(parents=True, exist_ok=True)
    for name in DOCUMENT_NAMES:
        existing = _read_document(bundle, name)
        if existing is None:
            if name != TRANSCRIPT_NAME:
                continue
            body = ""
        else:
            _, body = _split_document(existing)
        atomic_write_text(bundle / name, block + body)


def _restatus(bundle: Path, status: BundleStatus, failed: Stage | None) -> None:
    frontmatter = read_frontmatter(bundle)
    if frontmatter is None:
        raise BundleError(
            f"{bundle} has no readable frontmatter to update. Write one with "
            "write_frontmatter as soon as transcript.md exists; until then "
            "pending.json is the record of the video."
        )
    write_frontmatter(bundle, replace(frontmatter, status=status, failed_stage=failed))


def mark_partial(bundle: Path, failed: Stage) -> None:
    """Record that the bundle stopped at `failed`. Keeps everything on disk."""
    _restatus(bundle, BundleStatus.PARTIAL, failed)


def missing_artifacts(bundle: Path) -> list[str]:
    """Which of `REQUIRED_ARTIFACTS` are absent, empty, or unreadable.

    `descriptions.json` is additionally parsed: a truncated write is a file that
    exists and is worthless, and this is the one place where noticing costs
    nothing.
    """
    missing: list[str] = []
    for name in REQUIRED_ARTIFACTS:
        path = bundle / name
        try:
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
                continue
        except OSError:
            missing.append(name)
            continue
        if name.endswith(DESCRIPTIONS_NAME):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                missing.append(name)
    return missing


def mark_complete(bundle: Path) -> None:
    """Record that every stage ran. Clears `failed_stage` (SPEC stage 10).

    Raises `BundleError` unless every `REQUIRED_ARTIFACTS` entry is present and
    `descriptions.json` parses.

    SPEC's strongest sentence is that no failure may produce a bundle the guard
    reads as complete. Without this check that invariant lives entirely in
    `pipeline.py`'s call ordering -- one caller, in a different module, written
    by someone else. The module that owns completeness should own the check: it
    costs three `is_file()` calls on the single path where being wrong is
    unrecoverable, and it converts a whole class of orchestration bug from
    silent to loud.

    Does *not* touch `processed_at`, and does not add the bundle to the index:
    `state.record_bundle` is a separate call the orchestrator makes, because the
    index is a cache and this is the record.
    """
    missing = missing_artifacts(bundle)
    if missing:
        raise BundleError(
            f"{bundle} cannot be marked complete: missing or unreadable "
            f"{', '.join(missing)}. A bundle is complete when every stage "
            "produced its artifact; if a stage did not run, mark_partial is "
            "the correct call."
        )
    _restatus(bundle, BundleStatus.COMPLETE, None)
