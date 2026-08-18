"""Everything under `<library-root>/.state/`: the work queue and the id index.

Both files are **derived**. The frontmatter in each bundle is the record of what
happened; these two exist so that a run does not have to walk the whole library
to find out. Losing `.state/` costs a directory scan, never a re-ingest, and
every read path here is written to make that true:

- nothing in this module raises because a file is missing, truncated or corrupt;
- a lookup that the index cannot answer honestly falls back to scanning
  frontmatter rather than answering wrongly;
- every write goes through `bundle.atomic_write_text`, so an interrupted run
  leaves the previous version intact rather than a half-written one.

## `pending.json` is a queue, not a failure log

`open_queue` writes an entry for every video in the resolved work list *before*
the first one starts, and `clear_entry` removes each on success. That ordering is
the whole design: a hard kill — SIGKILL, a dead battery, a full disk — leaves an
entry already on disk with `failed_stage: None`, so `status` and `retry-pending`
still know about the video it was halfway through. If entries were written only
when a failure was *handled*, the crash case — the one most likely to lose work —
would record nothing at all.

`open_queue` therefore never drops or rewrites an entry it already has. Queuing a
playlist twice does not reset a recorded failure, and does not discard work left
pending by an earlier, unrelated run.

## `index.json` is a cache with a scan behind it

`resolve_bundle` re-reads the frontmatter of whatever path the index gives it and
checks that the bundle is complete and really is that video. If the index is
unreadable, or its answer does not hold up, the lookup falls back to a scan and
answers from that — so a stale entry can never make the guard skip a video that
is not actually done. A clean miss in a readable index is taken at face value:
that is the common case for a new video, and scanning the library once per new
video would make ingesting a playlist quadratic for no benefit.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yt2k.bundle import (
    TRANSCRIPT_NAME,
    atomic_write_text,
    format_timestamp,
    is_complete_record,
    parse_timestamp,
    read_frontmatter,
)
from yt2k.types import PendingEntry, Stage, VideoRef

__all__ = [
    "INDEX_NAME",
    "PENDING_NAME",
    "STATE_DIRNAME",
    "clear_entry",
    "index_path",
    "load_pending",
    "open_queue",
    "pending_path",
    "rebuild_index",
    "record_bundle",
    "record_failure",
    "resolve_bundle",
    "state_dir",
]

STATE_DIRNAME = ".state"
INDEX_NAME = "index.json"
PENDING_NAME = "pending.json"


def state_dir(root: Path) -> Path:
    return root / STATE_DIRNAME


def index_path(root: Path) -> Path:
    return state_dir(root) / INDEX_NAME


def pending_path(root: Path) -> Path:
    return state_dir(root) / PENDING_NAME


def _read_json(path: Path) -> Any | None:
    """Parsed JSON, or None for absent, unreadable or malformed. Never raises."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _relative_to_root(root: Path, path: Path) -> str:
    """`path` as SPEC stores it: relative to the library root, POSIX separators.

    A bundle outside the root is stored absolute rather than as a pile of `..`
    segments. That is not a shape the tool produces, but a hand-edited config can
    produce it and a silently wrong path is worse than an ugly one.
    """
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _absolute_from_root(root: Path, stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else root / path


# --------------------------------------------------------------------------- #
# index.json
# --------------------------------------------------------------------------- #


def _read_index(root: Path) -> dict[str, Path] | None:
    """The index as stored, or None if it cannot be used at all.

    None and `{}` are different answers: an empty index is a library with nothing
    complete in it, and None is "ask the frontmatter instead".

    One malformed row makes the whole file unusable rather than being dropped
    from it. Keeping the rows that happen to parse would mean answering "not
    processed" for a video whose row was the broken one, on the strength of a
    file already known to be damaged — and the fallback costs a directory scan,
    which is the price this design was willing to pay in the first place.
    """
    data = _read_json(index_path(root))
    if not isinstance(data, dict):
        return None
    entries: dict[str, Path] = {}
    for video_id, stored in data.items():
        if not (isinstance(video_id, str) and isinstance(stored, str)) or not (
            video_id and stored
        ):
            return None
        entries[video_id] = _absolute_from_root(root, stored)
    return entries


def _write_index(root: Path, entries: dict[str, Path]) -> None:
    _write_json(
        index_path(root),
        {video_id: _relative_to_root(root, path) for video_id, path in sorted(entries.items())},
    )


def _scan_bundles(root: Path) -> dict[str, Path]:
    """Walk the library and map `video_id` → bundle for every *complete* bundle.

    Partials are deliberately left out: the guard must not skip them (D14). A
    bundle whose frontmatter is unreadable is skipped too — one broken directory
    must not abort the rebuild and take the rest of the library's entries with
    it. `.state/` and any other dot-directory are not bundles.

    Sorted so that the pathological case of two directories claiming one
    `video_id` resolves the same way on every run rather than by directory order.
    """
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    try:
        transcripts = sorted(root.rglob(TRANSCRIPT_NAME))
    except OSError:  # pragma: no cover -- unreadable library root
        return found
    for transcript in transcripts:
        relative = transcript.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        frontmatter = read_frontmatter(transcript.parent)
        if frontmatter is None or not is_complete_record(frontmatter):
            continue
        found.setdefault(frontmatter.meta.ref.video_id, transcript.parent)
    return found


def rebuild_index(root: Path) -> dict[str, Path]:
    """Rebuild `index.json` from the bundles on disk and return the mapping.

    The repair operation, and the answer to "what if `.state/` is deleted". It
    writes: the read paths deliberately do not, so that a lookup in a read-only
    or shared library cannot fail on a write it never needed.
    """
    entries = _scan_bundles(root)
    _write_index(root, entries)
    return entries


def resolve_bundle(root: Path, video_id: str) -> Path | None:
    """Where this video's completed bundle is, or None if it does not have one.

    Answers only for bundles that reached `complete` — partials are not indexed
    (SPEC), and a partial's location is in `pending.json` instead.

    The index's answer is verified against the frontmatter it points at: the
    bundle must exist, be complete, and record *this* `video_id`. A stale entry —
    a directory that was deleted, moved, or is now some other video's bundle —
    falls through to a scan rather than being believed.
    """
    index = _read_index(root)
    if index is not None:
        candidate = index.get(video_id)
        if candidate is None:
            # A readable index that does not know this video is taken at its
            # word. `record_bundle` runs on every completion, so the alternative
            # -- scanning the whole library for every new video -- buys nothing.
            return None
        frontmatter = read_frontmatter(candidate)
        if is_complete_record(frontmatter) and frontmatter.meta.ref.video_id == video_id:
            return candidate
    return _scan_bundles(root).get(video_id)


def record_bundle(root: Path, video_id: str, bundle: Path) -> None:
    """Add a completed bundle to the index (SPEC stage 10).

    An index that cannot be read is rebuilt from a scan first rather than
    replaced with a single-entry file: one corrupt read must not cost every other
    bundle its entry.
    """
    entries = _read_index(root)
    if entries is None:
        entries = _scan_bundles(root)
    entries[video_id] = bundle
    _write_index(root, entries)


# --------------------------------------------------------------------------- #
# pending.json
# --------------------------------------------------------------------------- #


def _entry_to_json(root: Path, entry: PendingEntry) -> dict[str, Any]:
    """One row of SPEC's `pending.json`, plus the two fields it forgot.

    SPEC's example carries `video_id` and `url` but not `title` or `channel`,
    and `PendingEntry.ref` is a `VideoRef`, which needs all four. Persisting only
    SPEC's two would mean `retry-pending` could not reconstruct the ref without
    re-fetching metadata for every entry. The extra keys are additive and a
    reader following SPEC ignores them.
    """
    return {
        "video_id": entry.ref.video_id,
        "url": entry.ref.url,
        "title": entry.ref.title,
        "channel": entry.ref.channel,
        "bundle_path": _relative_to_root(root, entry.bundle_path),
        "failed_stage": entry.failed_stage.value if entry.failed_stage else None,
        "error": entry.error,
        "attempts": entry.attempts,
        "last_attempt_at": (
            format_timestamp(entry.last_attempt_at) if entry.last_attempt_at else None
        ),
    }


def _entry_from_json(root: Path, data: Any) -> PendingEntry | None:
    """One row back into a `PendingEntry`, or None if the row is unusable.

    `bundle_path` comes back absolute: it is stored relative to the library root
    and callers want a path they can use. `title` and `channel` default to empty
    strings so that a file written by something following SPEC's example to the
    letter still loads.
    """
    if not isinstance(data, dict):
        return None
    try:
        video_id = str(data["video_id"])
        stage = data.get("failed_stage")
        last_attempt = data.get("last_attempt_at")
        return PendingEntry(
            ref=VideoRef(
                video_id=video_id,
                url=str(data["url"]),
                title=str(data.get("title", "")),
                channel=str(data.get("channel", "")),
            ),
            bundle_path=_absolute_from_root(root, str(data["bundle_path"])),
            failed_stage=Stage(stage) if stage is not None else None,
            error=None if data.get("error") is None else str(data["error"]),
            attempts=int(data.get("attempts", 0)),
            last_attempt_at=None if last_attempt is None else parse_timestamp(last_attempt),
        )
    except (KeyError, TypeError, ValueError):
        return None


def load_pending(root: Path) -> list[PendingEntry]:
    """The outstanding work queue, in the order it was written.

    An absent file is an empty queue. A file that cannot be parsed is also an
    empty queue rather than an exception: `status` and `retry-pending` both read
    this, and the cost of the empty answer is bounded — the bundles themselves
    still say what is complete, so a lost queue means a video is re-ingested when
    its URL is next passed in, not that anything is reported as done that is not.
    A single malformed row is dropped and the rest of the queue survives.
    """
    data = _read_json(pending_path(root))
    if not isinstance(data, dict):
        return []
    rows = data.get("entries")
    if not isinstance(rows, list):
        return []
    entries = [_entry_from_json(root, row) for row in rows]
    return [entry for entry in entries if entry is not None]


def _write_pending(root: Path, entries: list[PendingEntry]) -> None:
    _write_json(
        pending_path(root),
        {"entries": [_entry_to_json(root, entry) for entry in entries]},
    )


def open_queue(root: Path, work: list[tuple[VideoRef, Path]]) -> None:
    """Write the whole run's work list before any of it starts.

    Entries already in the file are kept exactly as they are — including their
    `attempts`, their recorded failure and their existing `bundle_path`, which
    may point at a partial bundle written under an older title. Only videos the
    queue does not already know about are appended.
    """
    existing = load_pending(root)
    known = {entry.ref.video_id for entry in existing}
    queued = list(existing)
    for reference, bundle in work:
        if reference.video_id in known:
            continue
        known.add(reference.video_id)
        queued.append(
            PendingEntry(
                ref=reference,
                bundle_path=bundle,
                failed_stage=None,
                error=None,
                attempts=0,
                last_attempt_at=None,
            )
        )
    _write_pending(root, queued)


def record_failure(
    root: Path, ref: VideoRef, bundle: Path, stage: Stage, error: str
) -> None:
    """Record that a video failed at `stage`, incrementing its attempt count.

    Adds the entry if it is not there. `open_queue` normally put it there first,
    but a failure that reaches this function is a fact about work that was done,
    and dropping it because the queue disagrees would be the failure log losing
    the failure.
    """
    entries = load_pending(root)
    now = datetime.now(UTC)
    updated: list[PendingEntry] = []
    seen = False
    for entry in entries:
        if entry.ref.video_id == ref.video_id:
            seen = True
            updated.append(
                PendingEntry(
                    ref=ref,
                    bundle_path=bundle,
                    failed_stage=stage,
                    error=error,
                    attempts=entry.attempts + 1,
                    last_attempt_at=now,
                )
            )
        else:
            updated.append(entry)
    if not seen:
        updated.append(
            PendingEntry(
                ref=ref,
                bundle_path=bundle,
                failed_stage=stage,
                error=error,
                attempts=1,
                last_attempt_at=now,
            )
        )
    _write_pending(root, updated)


def clear_entry(root: Path, video_id: str) -> None:
    """Remove one video from the queue. Called on successful completion only.

    A no-op when the queue has no such entry, and when there is no queue at all.
    """
    path = pending_path(root)
    if not path.exists():
        return
    entries = load_pending(root)
    remaining = [entry for entry in entries if entry.ref.video_id != video_id]
    _write_pending(root, remaining)
