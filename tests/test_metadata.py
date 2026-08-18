"""M2 — `metadata.py`.

Offline, against the same captures `test_resolve.py` uses. The chaptered capture
is a real 26-minute talk with 11 YouTube chapters, which is what makes the
tiling assertions worth writing: they are checked against a chapter list nobody
here authored.

The failure cases are the point of the rest. Every one of them is a shape that
would otherwise produce a plausible-looking bundle: no chapters where there were
chapters, a date that is not the upload date, one video's metadata under another
video's id.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest
from test_resolve import RecordingRunner  # sibling test module; see conftest's sys.path

from yt2k import metadata, resolve
from yt2k.metadata import (
    UNKNOWN_LANGUAGE,
    MetadataError,
    fetch_meta,
    meta_from_payload,
    parse_chapters,
    parse_upload_date,
)
from yt2k.resolve import UNKNOWN_CHANNEL, YtdlpError
from yt2k.types import Chapter, VideoRef


def runner_for(payload: dict[str, Any]) -> RecordingRunner:
    return RecordingRunner(json.dumps(payload))


def ref_for(payload: dict[str, Any], **overrides: Any) -> VideoRef:
    fields: dict[str, Any] = {
        "video_id": payload["id"],
        "url": payload["webpage_url"],
        "title": payload["title"],
        "channel": payload["channel"],
    }
    fields.update(overrides)
    return VideoRef(**fields)


def video(**extra: Any) -> dict[str, Any]:
    """A minimal well-formed video payload, before the case under test."""
    return {
        "_type": "video",
        "id": "abc123",
        "title": "A talk",
        "channel": "A channel",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "upload_date": "20260314",
        "duration": 600,
        "language": "en",
        "chapters": None,
        **extra,
    }


# --------------------------------------------------------------------------- #
# The captured payloads
# --------------------------------------------------------------------------- #


def test_the_chaptered_capture_parses(ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")
    meta = meta_from_payload(payload, ref=ref_for(payload))

    assert meta.ref.video_id == "8aGhZQkoFbQ"
    assert meta.ref.channel == "JSConf"
    assert meta.ref.title == "What the heck is the event loop anyway? | Philip Roberts | JSConf EU"
    assert meta.upload_date == date(2014, 10, 9)
    assert meta.duration_seconds == 1612
    assert len(meta.chapters) == 11
    assert meta.chapters[0] == Chapter(start=0, end=31, title="<Untitled Chapter 1>")
    assert meta.chapters[1] == Chapter(start=31, end=255, title="The Event Loop")
    assert meta.chapters[-1].end == meta.duration_seconds


def test_chapters_tile_the_video(ytdlp_payload):
    """No gaps and no overlaps: stage 9 slices the transcript on these bounds."""
    payload = ytdlp_payload("video_with_chapters")
    chapters = meta_from_payload(payload).chapters
    assert [c.start for c in chapters] == sorted(c.start for c in chapters)
    for earlier, later in zip(chapters, chapters[1:], strict=False):
        assert earlier.end == later.start
    assert all(c.end > c.start for c in chapters)
    assert all(isinstance(c, Chapter) for c in chapters)


def test_a_chapterless_video_gives_an_empty_list_not_none(ytdlp_payload):
    """`chapters: null` is the common case, and the one that must not be `None`."""
    payload = ytdlp_payload("video_no_chapters")
    assert payload["chapters"] is None

    meta = meta_from_payload(payload)
    assert meta.chapters == []
    assert meta.chapters is not None
    assert isinstance(meta.chapters, list)
    assert meta.duration_seconds == 213
    assert meta.upload_date == date(2009, 10, 25)


def test_the_language_subtag_is_preserved(ytdlp_payload):
    """`en-US`, not `en`.

    Stage 4 prefers a caption track matching the audio language and owns that
    comparison. The capture has 19 tracks against `language: en-US`; collapsing
    it here would throw away the distinction that rule is made of.
    """
    assert meta_from_payload(ytdlp_payload("video_with_chapters")).language == "en-US"
    assert meta_from_payload(ytdlp_payload("video_no_chapters")).language == "en"


# --------------------------------------------------------------------------- #
# Identity
# --------------------------------------------------------------------------- #


def test_a_different_video_than_the_one_asked_for_raises(ytdlp_payload):
    """Continuing would write this video's transcript into that video's bundle."""
    payload = ytdlp_payload("video_no_chapters")
    wrong = ref_for(payload, video_id="8aGhZQkoFbQ")
    with pytest.raises(MetadataError, match="8aGhZQkoFbQ"):
        meta_from_payload(payload, ref=wrong)


def test_the_payloads_channel_corrects_the_playlists_guess(ytdlp_payload):
    """Stage 1 borrows the playlist's channel for its entries. This undoes that."""
    payload = ytdlp_payload("video_with_chapters")
    borrowed = ref_for(payload, channel="3Blue1Brown", title="stale title")
    meta = meta_from_payload(payload, ref=borrowed)
    assert meta.ref.channel == "JSConf"
    assert meta.ref.title.startswith("What the heck is the event loop")


def test_the_refs_values_are_used_when_the_payload_has_none():
    ref = VideoRef(
        video_id="abc123",
        url="https://www.youtube.com/watch?v=abc123",
        title="From the work list",
        channel="From the work list",
    )
    meta = meta_from_payload(
        video(title=None, channel=None, webpage_url=None, url=None), ref=ref
    )
    assert meta.ref.title == "From the work list"
    assert meta.ref.channel == "From the work list"
    assert meta.ref.url == ref.url


def test_with_no_ref_and_no_names_the_placeholders_stand():
    meta = meta_from_payload(video(title=None, channel=None, webpage_url=None))
    assert meta.ref.title == "abc123"
    assert meta.ref.channel == UNKNOWN_CHANNEL
    assert meta.ref.url == "https://www.youtube.com/watch?v=abc123"


def test_a_playlist_payload_is_refused(ytdlp_payload):
    with pytest.raises(MetadataError, match="playlist"):
        meta_from_payload(ytdlp_payload("playlist_flat"))


def test_a_payload_with_no_id_raises():
    with pytest.raises(MetadataError, match="no video id"):
        meta_from_payload(video(id=None))


# --------------------------------------------------------------------------- #
# Duration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("duration", [None, 0, -1, "1612", True])
def test_an_unusable_duration_raises(duration):
    """A live stream reports no duration. Frames and chapters both need one."""
    with pytest.raises(MetadataError, match="duration"):
        meta_from_payload(video(duration=duration))


def test_a_fractional_duration_is_rounded():
    assert meta_from_payload(video(duration=1612.4)).duration_seconds == 1612
    assert meta_from_payload(video(duration=1612.6)).duration_seconds == 1613


# --------------------------------------------------------------------------- #
# Upload date
# --------------------------------------------------------------------------- #


def test_upload_date_is_read_as_a_date():
    assert parse_upload_date({"upload_date": "20260314"}) == date(2026, 3, 14)


def test_a_timestamp_stands_in_for_a_missing_upload_date():
    # 2026-03-14T00:00:00Z
    assert parse_upload_date({"timestamp": 1773446400}) == date(2026, 3, 14)


def test_release_timestamp_is_the_last_resort():
    assert parse_upload_date({"release_timestamp": 1773446400}) == date(2026, 3, 14)


def test_no_date_at_all_raises_rather_than_guessing():
    """A bundle silently dated the day it was processed is worse than no bundle."""
    with pytest.raises(MetadataError, match="no upload_date"):
        parse_upload_date({"id": "abc123"})


def test_an_unreadable_upload_date_raises():
    with pytest.raises(MetadataError, match="unreadable"):
        parse_upload_date({"upload_date": "14 March 2026"})


# --------------------------------------------------------------------------- #
# Language
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("language", [None, "", "   ", 7])
def test_an_absent_language_is_recorded_as_undetermined(language):
    assert meta_from_payload(video(language=language)).language == UNKNOWN_LANGUAGE


# --------------------------------------------------------------------------- #
# Chapters
# --------------------------------------------------------------------------- #


def test_no_chapters_key_and_null_both_give_an_empty_list():
    assert parse_chapters(None, 600) == []
    assert parse_chapters([], 600) == []


def test_a_missing_end_time_comes_from_the_next_chapter():
    chapters = parse_chapters(
        [
            {"start_time": 0, "title": "One"},
            {"start_time": 120, "title": "Two"},
        ],
        600,
    )
    assert chapters == [
        Chapter(start=0, end=120, title="One"),
        Chapter(start=120, end=600, title="Two"),
    ]


def test_the_last_chapter_ends_at_the_duration():
    assert parse_chapters([{"start_time": 0, "title": "Only"}], 600)[-1].end == 600


def test_an_end_past_the_duration_is_clamped():
    chapters = parse_chapters([{"start_time": 0, "end_time": 9999, "title": "Only"}], 600)
    assert chapters == [Chapter(start=0, end=600, title="Only")]


def test_chapters_are_sorted_by_start():
    chapters = parse_chapters(
        [
            {"start_time": 300, "end_time": 600, "title": "Second"},
            {"start_time": 0, "end_time": 300, "title": "First"},
        ],
        600,
    )
    assert [c.title for c in chapters] == ["First", "Second"]


def test_fractional_bounds_still_tile():
    """Rounding both ends the same way is what keeps `end == next start`."""
    chapters = parse_chapters(
        [
            {"start_time": 0, "end_time": 30.6, "title": "One"},
            {"start_time": 30.6, "end_time": 90.2, "title": "Two"},
        ],
        600,
    )
    assert chapters[0].end == chapters[1].start == 31
    assert all(isinstance(c.start, int) and isinstance(c.end, int) for c in chapters)


def test_a_titleless_chapter_gets_a_numbered_one():
    chapters = parse_chapters(
        [{"start_time": 0, "end_time": 60}, {"start_time": 60, "title": ""}], 600
    )
    assert [c.title for c in chapters] == ["Chapter 1", "Chapter 2"]


def test_a_zero_length_chapter_is_dropped():
    """It would slice an empty transcript and buy an LLM call with nothing in it."""
    chapters = parse_chapters(
        [
            {"start_time": 0, "end_time": 60, "title": "Real"},
            {"start_time": 60, "end_time": 60, "title": "Empty"},
            {"start_time": 60, "end_time": 120, "title": "Also real"},
        ],
        600,
    )
    assert [c.title for c in chapters] == ["Real", "Also real"]


def test_a_chapter_starting_past_the_end_is_dropped():
    chapters = parse_chapters(
        [
            {"start_time": 0, "end_time": 600, "title": "Real"},
            {"start_time": 900, "end_time": 1000, "title": "Beyond"},
        ],
        600,
    )
    assert [c.title for c in chapters] == ["Real"]


@pytest.mark.parametrize(
    "raw",
    [
        {"start_time": 0},  # a dict where a list belongs
        ["Intro", "Architecture"],  # a list of the wrong thing
        [{"title": "no start"}],
        [{"start_time": None, "title": "null start"}],
        [{"start_time": "0:31", "title": "a string start"}],
        [{"start_time": True, "title": "a bool start"}],
    ],
)
def test_unreadable_chapters_raise_rather_than_vanishing(raw):
    """This is the silent-downgrade guard.

    Returning `[]` here is indistinguishable from `chapters: null`, so stage 9
    would segment the transcript itself and emit synthetic headings for a video
    that had real ones. The notes would still look fine.
    """
    with pytest.raises(MetadataError):
        parse_chapters(raw, 600)


def test_chapters_that_are_all_degenerate_raise():
    with pytest.raises(MetadataError, match="none of them are usable"):
        parse_chapters([{"start_time": 700, "end_time": 800, "title": "Beyond"}], 600)


# --------------------------------------------------------------------------- #
# The yt-dlp call
# --------------------------------------------------------------------------- #


def test_fetch_meta_does_not_ask_for_a_flat_playlist(ytdlp_payload):
    """The flat form omits duration, upload date and chapters — everything here."""
    payload = ytdlp_payload("video_with_chapters")
    runner = runner_for(payload)
    fetch_meta(ref_for(payload), runner=runner)
    assert "--flat-playlist" not in runner.argv
    assert "-J" in runner.argv
    # And if a work-list URL ever carries `&list=`, this stage still fetches the
    # one video it was asked about rather than a playlist payload it refuses.
    assert "--no-playlist" in runner.argv
    assert runner.argv[-1] == payload["webpage_url"]


def test_fetch_meta_end_to_end(ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")
    meta = fetch_meta(ref_for(payload), runner=runner_for(payload))
    assert meta.duration_seconds == 1612
    assert len(meta.chapters) == 11


def test_one_yt_dlp_call_per_video(ytdlp_payload):
    payload = ytdlp_payload("video_no_chapters")
    runner = runner_for(payload)
    fetch_meta(ref_for(payload), runner=runner)
    assert len(runner.calls) == 1


def test_a_failing_yt_dlp_surfaces_as_a_ytdlp_error(ytdlp_payload):
    def boom(argv: Sequence[str]) -> str:
        return "ERROR: Video unavailable"

    payload = ytdlp_payload("video_no_chapters")
    with pytest.raises(YtdlpError):
        fetch_meta(ref_for(payload), runner=boom)


def test_metadata_errors_are_ytdlp_errors():
    """One `except` catches "yt-dlp did not give us a usable video"."""
    assert issubclass(MetadataError, YtdlpError)


def test_there_is_one_json_entry_point():
    """`metadata.py` runs no subprocess of its own — see M2's "one place" rule."""
    assert metadata.ytdlp_json is resolve.ytdlp_json
