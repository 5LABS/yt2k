"""Stage 3 — the frontmatter fields for one video.

A second `yt-dlp -J`, this time per video and **without** `--flat-playlist`:
stage 1's flat listing deliberately does not carry a duration, an upload date or
chapters, and by the time this runs the guard has already dropped the videos
that were processed in an earlier run, so nothing is fetched that will not be
used.

The subprocess and the JSON decode live in `resolve.py` — `ytdlp_json` is
imported, not reimplemented — so there is still one file to fix when yt-dlp's
output shape changes. What is added here is the video-shaped reading of that
payload: dates, durations, chapters.

Three rules earn their keep:

* **No chapters is an empty list, never `None`.** yt-dlp reports
  `chapters: null` for most videos, and stage 9 branches on emptiness to decide
  whether to segment the transcript itself.
* **A chapter list that is present but unreadable raises.** Returning `[]`
  would look exactly like the common case and would silently downgrade a
  chaptered video to a segmented one — the notes would still be produced, and
  nothing would say why they are worse.
* **`language` is passed through verbatim**, region subtag included
  (`en-US`, not `en`). Stage 4 compares it against caption track languages and
  owns that comparison; normalising it here would throw away the information it
  needs to reject a mismatched track.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from yt2k.resolve import (
    UNKNOWN_CHANNEL,
    JsonRunner,
    YtdlpError,
    is_playlist,
    watch_url,
    ytdlp_json,
)
from yt2k.types import Chapter, VideoMeta, VideoRef

__all__ = [
    "UNKNOWN_LANGUAGE",
    "MetadataError",
    "fetch_meta",
    "meta_from_payload",
    "parse_chapters",
    "parse_upload_date",
]


class MetadataError(YtdlpError):
    """A payload that cannot be turned into a `VideoMeta`.

    A subclass of `YtdlpError` so a caller that only wants to know "yt-dlp did
    not give us a usable video" catches one type, per SPEC's permanent
    per-video class: record it, skip the video, keep the playlist running.
    """


#: ISO 639-2 for "undetermined". yt-dlp reports no language for a fair number of
#: videos; whisper detects the real one at stage 6 and that value is what ends up
#: on the `Transcript`. Recording a guess here would be indistinguishable from a
#: detection, so it says "unknown" instead.
UNKNOWN_LANGUAGE = "und"


def _text(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _seconds(value: Any) -> int | None:
    """A yt-dlp time value as whole seconds, or `None` if it is not a number.

    `bool` is excluded explicitly: it is a subclass of `int`, and
    `start_time: true` should read as malformed rather than as second one.
    Rounded rather than truncated so that a chapter's end and the next chapter's
    start stay equal — chapters tile, and half-second drift would open gaps the
    transcript slicing would fall into.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(round(value))


def parse_upload_date(payload: dict[str, Any]) -> date:
    """The upload date, from `upload_date` or failing that a timestamp.

    Raises `MetadataError` rather than substituting today: the date goes into
    frontmatter that is meant to be citable, and a bundle that quietly claims to
    be from the day it was processed is worse than one that fails loudly.
    """
    raw = _text(payload, "upload_date")
    if raw is not None:
        try:
            return datetime.strptime(raw, "%Y%m%d").date()
        except ValueError as exc:
            raise MetadataError(f"unreadable upload_date {raw!r}: {exc}") from exc
    for key in ("timestamp", "release_timestamp"):
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        return datetime.fromtimestamp(value, UTC).date()
    raise MetadataError("payload carries no upload_date and no timestamp")


def parse_chapters(raw: Any, duration_seconds: int) -> list[Chapter]:
    """yt-dlp's `chapters` value as `Chapter`s, sorted and tiling.

    `None` (the common case) and `[]` both give `[]`. Anything else that cannot
    be read as chapters raises — see this module's docstring for why silence is
    the wrong answer here.

    Ends are taken from yt-dlp when it supplies them, from the next chapter's
    start when it does not, and from the video duration for the last chapter.
    Nothing is allowed to run past the duration, and a chapter that ends where it
    starts is dropped: it would slice an empty transcript and buy an LLM call
    that has nothing to summarise.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise MetadataError(f"chapters is a {type(raw).__name__}, expected a list")
    if not raw:
        return []

    parsed: list[tuple[int, int | None, str]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise MetadataError(
                f"chapter {index} is a {type(item).__name__}, expected an object"
            )
        start = _seconds(item.get("start_time"))
        if start is None:
            raise MetadataError(f"chapter {index} has no usable start_time")
        # YouTube's own auto-generated chapter titles look like
        # "<Untitled Chapter 1>"; those are kept as they are. This fallback is
        # for a chapter with no title key at all.
        title = _text(item, "title") or f"Chapter {index}"
        parsed.append((max(start, 0), _seconds(item.get("end_time")), title))

    parsed.sort(key=lambda item: item[0])
    chapters: list[Chapter] = []
    for position, (start, end, title) in enumerate(parsed):
        if end is None:
            following = parsed[position + 1][0] if position + 1 < len(parsed) else None
            end = following if following is not None else duration_seconds
        end = min(end, duration_seconds)
        if end <= start:
            continue
        chapters.append(Chapter(start=start, end=end, title=title))

    if not chapters:
        raise MetadataError(
            f"{len(raw)} chapters were reported but none of them are usable"
        )
    return chapters


def meta_from_payload(payload: dict[str, Any], *, ref: VideoRef | None = None) -> VideoMeta:
    """A per-video `yt-dlp -J` payload as a `VideoMeta`.

    `ref` is the work-list entry this payload was fetched for. Its id must match
    the payload's — a mismatch means yt-dlp resolved a different video than the
    one queued, and continuing would write one video's transcript into another
    video's bundle. Its other fields are only fallbacks: title and channel from
    the per-video payload are authoritative, and for a playlist entry they are
    strictly better, since the flat listing had to borrow the playlist's channel.
    """
    if is_playlist(payload):
        raise MetadataError(
            "expected a single video payload, got a playlist — "
            "fetch_meta runs per video, after resolve() has expanded it"
        )

    video_id = _text(payload, "id", "display_id")
    if video_id is None:
        raise MetadataError("payload carries no video id")
    if ref is not None and ref.video_id != video_id:
        raise MetadataError(
            f"asked for {ref.video_id!r}, yt-dlp returned {video_id!r}"
        )

    duration = _seconds(payload.get("duration"))
    if duration is None or duration <= 0:
        raise MetadataError(
            f"{video_id}: no usable duration ({payload.get('duration')!r}); "
            "a live stream or an unavailable video"
        )

    resolved_ref = VideoRef(
        video_id=video_id,
        url=_text(payload, "webpage_url", "original_url", "url")
        or (ref.url if ref else watch_url(video_id)),
        title=_text(payload, "title", "fulltitle")
        or (ref.title if ref else video_id),
        channel=_text(payload, "channel", "uploader")
        or (ref.channel if ref else UNKNOWN_CHANNEL),
    )
    return VideoMeta(
        ref=resolved_ref,
        upload_date=parse_upload_date(payload),
        duration_seconds=duration,
        language=_text(payload, "language") or UNKNOWN_LANGUAGE,
        chapters=parse_chapters(payload.get("chapters"), duration),
    )


def fetch_meta(ref: VideoRef, *, runner: JsonRunner | None = None) -> VideoMeta:
    """Stage 3: fetch and parse one video's metadata.

    Full `-J`, no `--flat-playlist` — the flat form omits everything this stage
    exists to read.

    `runner` is a test seam; the signature IMPLEMENTATION.md specifies,
    `fetch_meta(ref)`, is unchanged.
    """
    return meta_from_payload(ytdlp_json(ref.url, runner=runner), ref=ref)
