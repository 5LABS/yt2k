"""M2 — `resolve.py`.

Everything here is offline. The three payloads under `tests/fixtures/ytdlp/`
are real `yt-dlp -J` captures, so the parsing is tested against shapes yt-dlp
actually emits rather than against what this module wishes it emitted; the
hand-built payloads below cover the shapes a capture cannot conveniently
contain (a nested playlist, a duplicated entry, an entry yt-dlp could not
extract).

The subprocess is replaced by a `runner` that returns a saved capture and
records the argv it was handed. That is what lets a test assert the flag the
brief cares about most — `--flat-playlist` on stage 1, never on stage 3.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from yt2k import resolve as resolve_module
from yt2k.resolve import (
    UNKNOWN_CHANNEL,
    YTDLP_TIMEOUT_SECONDS,
    YtdlpError,
    is_playlist,
    ref_from_entry,
    refs_from_payload,
    resolve,
    watch_url,
    ytdlp_command,
    ytdlp_json,
)
from yt2k.types import VideoRef


class RecordingRunner:
    """Returns a canned stdout and remembers every argv it was called with."""

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> str:
        self.calls.append(list(argv))
        return self.stdout

    @property
    def argv(self) -> list[str]:
        assert len(self.calls) == 1, f"expected one yt-dlp call, got {len(self.calls)}"
        return self.calls[0]


def runner_for(payload: dict[str, Any]) -> RecordingRunner:
    return RecordingRunner(json.dumps(payload))


def playlist(*entries: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"_type": "playlist", "id": "PL1", "title": "A list", "entries": list(entries), **extra}


def entry(video_id: str, **extra: Any) -> dict[str, Any]:
    return {"_type": "url", "id": video_id, "title": f"Video {video_id}", **extra}


# --------------------------------------------------------------------------- #
# The fixtures are the shape this module was written against
# --------------------------------------------------------------------------- #


def test_the_playlist_fixture_is_the_flat_form(ytdlp_payload):
    """If this fails, `resolve()` and the fixture have drifted apart.

    `resolve()` passes `--flat-playlist`, so its entries are `_type: "url"`
    pointers carrying an id, a title and a URL and nothing else. A fixture
    re-captured without the flag would hold fully extracted videos, and the
    parsing below would be exercised against a shape production never sees.
    """
    payload = ytdlp_payload("playlist_flat")
    assert payload["_type"] == "playlist"
    assert [e["_type"] for e in payload["entries"]] == ["url"] * 5
    # The give-away: no flat entry has a duration-bearing full extraction.
    assert all("chapters" not in e for e in payload["entries"])


def test_single_video_fixtures_are_videos(ytdlp_payload):
    for name in ("video_with_chapters", "video_no_chapters"):
        assert not is_playlist(ytdlp_payload(name))


def test_a_playlist_payload_is_detected_as_one(ytdlp_payload):
    assert is_playlist(ytdlp_payload("playlist_flat"))


def test_a_payload_with_no_type_key_is_a_video():
    # yt-dlp omits `_type` on a plain video from some extractors.
    assert not is_playlist({"id": "abc", "title": "t"})


# --------------------------------------------------------------------------- #
# Single video
# --------------------------------------------------------------------------- #


def test_a_video_payload_resolves_to_one_ref(ytdlp_payload):
    refs = refs_from_payload(ytdlp_payload("video_no_chapters"))
    assert refs == [
        VideoRef(
            video_id="dQw4w9WgXcQ",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Rick Astley - Never Gonna Give You Up (Official Video) (4K Remaster)",
            channel="Rick Astley",
        )
    ]


def test_the_chaptered_video_resolves_too(ytdlp_payload):
    (ref,) = refs_from_payload(ytdlp_payload("video_with_chapters"))
    assert ref.video_id == "8aGhZQkoFbQ"
    assert ref.channel == "JSConf"
    assert ref.url == "https://www.youtube.com/watch?v=8aGhZQkoFbQ"


def test_a_video_payload_with_no_id_raises():
    with pytest.raises(YtdlpError, match="no id"):
        refs_from_payload({"_type": "video", "title": "nameless"})


def test_an_unsupported_type_raises():
    with pytest.raises(YtdlpError, match="unsupported _type"):
        refs_from_payload({"_type": "compat_list", "entries": []})


# --------------------------------------------------------------------------- #
# Playlist
# --------------------------------------------------------------------------- #


def test_a_playlist_expands_to_its_videos(ytdlp_payload):
    refs = refs_from_payload(ytdlp_payload("playlist_flat"))
    assert [r.video_id for r in refs] == [
        "aircAruvnKk",
        "IHZwWFHWa-w",
        "Ilg3gGewQ5U",
        "tIeHLnjs5U8",
        "LPZh9BOjkQs",
    ]
    assert refs[0].title == "But what is a neural network? | Deep learning chapter 1"
    assert refs[0].url == "https://www.youtube.com/watch?v=aircAruvnKk"
    assert all(isinstance(r, VideoRef) for r in refs)


def test_playlist_entries_inherit_the_playlist_channel(ytdlp_payload):
    """The flat form carries `channel_url: null` per entry — every one of them.

    Stage 3 replaces this with the video's own channel, but until then the
    playlist owner is the only answer available and is right for the overwhelming
    majority of playlists.
    """
    payload = ytdlp_payload("playlist_flat")
    assert all(e.get("channel") is None for e in payload["entries"])
    assert {r.channel for r in refs_from_payload(payload)} == {"3Blue1Brown"}


def test_an_entrys_own_channel_wins_over_the_playlists():
    refs = refs_from_payload(
        playlist(entry("a"), entry("b", channel="Guest Channel"), channel="Owner")
    )
    assert [r.channel for r in refs] == ["Owner", "Guest Channel"]


def test_a_playlist_with_no_channel_falls_back_to_a_placeholder():
    (ref,) = refs_from_payload(playlist(entry("a")))
    assert ref.channel == UNKNOWN_CHANNEL


def test_uploader_stands_in_for_channel():
    (ref,) = refs_from_payload(playlist(entry("a"), uploader="Some Uploader"))
    assert ref.channel == "Some Uploader"


def test_a_channel_url_is_refused_rather_than_expanded():
    """This is the shape `yt-dlp -J --flat-playlist` returns for a channel.

    Verified live against `@3blue1brown`: a playlist of three playlists — Videos
    151, Live 10, Shorts 80. Flattening it queues 241 videos from a URL that
    named none, and D8 excludes channel-wide ingestion for exactly that reason.
    A refusal the user can read beats a run they have to kill.
    """
    channel_payload = playlist(
        playlist(entry("a"), entry("b"), id="UC1", title="Chan - Videos"),
        playlist(entry("c"), id="UC1", title="Chan - Shorts"),
        channel="Chan",
    )
    with pytest.raises(YtdlpError, match="channel-wide ingestion"):
        refs_from_payload(channel_payload)


def test_an_unexpanded_tab_entry_is_refused_too():
    """The other channel shape: a pointer at a listing, not an extracted one."""
    channel_payload = playlist(
        {
            "_type": "url",
            "ie_key": "YoutubeTab",
            "id": "UCYO_jab_esuFRV4b17AJtAw",
            "title": "3Blue1Brown - Videos",
            "url": "https://www.youtube.com/@3blue1brown/videos",
        },
        channel="3Blue1Brown",
    )
    with pytest.raises(YtdlpError, match="channel-wide ingestion"):
        refs_from_payload(channel_payload)


def test_ordinary_playlist_entries_are_not_mistaken_for_listings(ytdlp_payload):
    payload = ytdlp_payload("playlist_flat")
    assert {e["ie_key"] for e in payload["entries"]} == {"Youtube"}
    assert len(refs_from_payload(payload)) == 5


def test_a_video_listed_twice_is_resolved_once():
    """Otherwise one run processes it twice.

    The D8 guard only knows about bundles completed by an *earlier* run, so a
    duplicate inside one playlist gets past it and is transcribed twice.
    """
    refs = refs_from_payload(playlist(entry("a"), entry("b"), entry("a")))
    assert [r.video_id for r in refs] == ["a", "b"]


def test_entries_yt_dlp_could_not_extract_are_skipped():
    refs = refs_from_payload(
        {"_type": "playlist", "id": "PL1", "entries": [None, entry("a"), "junk"]}
    )
    assert [r.video_id for r in refs] == ["a"]


def test_an_entry_with_no_id_is_skipped():
    refs = refs_from_payload(playlist({"_type": "url", "title": "no id here"}, entry("a")))
    assert [r.video_id for r in refs] == ["a"]


def test_a_playlist_with_nothing_usable_raises():
    with pytest.raises(YtdlpError, match="contained no videos"):
        refs_from_payload(playlist())


def test_a_private_entry_is_kept_rather_than_filtered():
    """It fails visibly at stage 3; dropping it here would fail invisibly."""
    (ref,) = refs_from_payload(playlist(entry("x", title="[Private video]")))
    assert ref.title == "[Private video]"


def test_entries_that_are_not_a_list_raise():
    with pytest.raises(YtdlpError, match="expected a list"):
        refs_from_payload({"_type": "playlist", "id": "PL1", "entries": {"a": 1}})


def test_a_playlist_with_no_entries_key_raises():
    with pytest.raises(YtdlpError, match="contained no videos"):
        refs_from_payload({"_type": "playlist", "id": "PL1", "title": "Empty"})


# --------------------------------------------------------------------------- #
# Ref construction details
# --------------------------------------------------------------------------- #


def test_a_missing_url_is_reconstructed_from_the_id():
    ref = ref_from_entry({"id": "abc123", "title": "t"})
    assert ref is not None
    assert ref.url == watch_url("abc123") == "https://www.youtube.com/watch?v=abc123"


def test_webpage_url_wins_over_the_entry_url():
    ref = ref_from_entry(
        {
            "id": "abc123",
            "url": "https://youtu.be/abc123",
            "webpage_url": "https://www.youtube.com/watch?v=abc123",
        }
    )
    assert ref is not None
    assert ref.url == "https://www.youtube.com/watch?v=abc123"


def test_a_titleless_entry_falls_back_to_its_id():
    ref = ref_from_entry({"id": "abc123"})
    assert ref is not None
    assert ref.title == "abc123"


def test_blank_strings_do_not_count_as_values():
    ref = ref_from_entry({"id": "abc123", "title": "   ", "channel": ""})
    assert ref is not None
    assert ref.title == "abc123"
    assert ref.channel == UNKNOWN_CHANNEL


def test_an_entry_with_no_id_gives_none():
    assert ref_from_entry({"title": "t"}) is None


# --------------------------------------------------------------------------- #
# The yt-dlp call
# --------------------------------------------------------------------------- #


def test_resolve_asks_for_a_flat_playlist(ytdlp_payload):
    runner = runner_for(ytdlp_payload("playlist_flat"))
    resolve("https://www.youtube.com/playlist?list=PL1", runner=runner)
    assert "--flat-playlist" in runner.argv
    assert "-J" in runner.argv
    assert runner.argv[-1] == "https://www.youtube.com/playlist?list=PL1"


def test_a_watch_url_inside_a_playlist_is_one_video():
    """`--no-playlist`, which is a different knob from `--flat-playlist`.

    `watch?v=X&list=Y` is what the address bar holds while a playlist plays.
    Without the flag yt-dlp reads that as the playlist, so copying a link to one
    video would enqueue the whole list — two hundred transcriptions from a URL
    that named one. A URL naming only a list is unaffected by it.
    """
    runner = runner_for({"_type": "video", "id": "X", "title": "t", "channel": "c"})
    refs = resolve("https://www.youtube.com/watch?v=X&list=PL1", runner=runner)
    assert "--no-playlist" in runner.argv
    assert [r.video_id for r in refs] == ["X"]


def test_resolve_end_to_end_on_a_playlist_url(ytdlp_payload):
    runner = runner_for(ytdlp_payload("playlist_flat"))
    assert len(resolve("https://www.youtube.com/playlist?list=PL1", runner=runner)) == 5


def test_resolve_end_to_end_on_a_video_url(ytdlp_payload):
    """The caller does not say which kind of URL it is; the payload does."""
    refs = resolve(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        runner=runner_for(ytdlp_payload("video_no_chapters")),
    )
    assert [r.video_id for r in refs] == ["dQw4w9WgXcQ"]


def test_one_yt_dlp_call_per_resolve(ytdlp_payload):
    runner = runner_for(ytdlp_payload("playlist_flat"))
    resolve("https://www.youtube.com/playlist?list=PL1", runner=runner)
    assert len(runner.calls) == 1


def test_empty_output_raises():
    with pytest.raises(YtdlpError, match="no output"):
        ytdlp_json("https://example.com/v", runner=lambda argv: "   ")


def test_non_json_output_raises():
    with pytest.raises(YtdlpError, match="not JSON"):
        ytdlp_json("https://example.com/v", runner=lambda argv: "ERROR: nope")


def test_json_that_is_not_an_object_raises():
    with pytest.raises(YtdlpError, match="expected an object"):
        ytdlp_json("https://example.com/v", runner=lambda argv: "[1, 2]")


# The three subprocess failures are tested through the real subprocess — with a
# stand-in command, so nothing touches the network. Faking them by raising
# `CalledProcessError` from a runner would assert only that the `except` clause
# exists, not that it catches what `subprocess.run` actually throws.


def _stub_command(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(resolve_module, "ytdlp_command", lambda: list(argv))


def test_a_failing_yt_dlp_reports_its_stderr(monkeypatch):
    _stub_command(
        monkeypatch, "sh", "-c", "echo 'WARNING: x' >&2; echo 'ERROR: Private video' >&2; exit 1"
    )
    with pytest.raises(YtdlpError, match="Private video"):
        ytdlp_json("https://example.com/v")


def test_a_missing_yt_dlp_says_so(monkeypatch, tmp_path):
    _stub_command(monkeypatch, str(tmp_path / "no-such-yt-dlp"))
    with pytest.raises(YtdlpError, match="not installed"):
        ytdlp_json("https://example.com/v")


def test_a_hung_yt_dlp_is_not_waited_on_forever(monkeypatch):
    _stub_command(monkeypatch, "sh", "-c", "sleep 30")
    monkeypatch.setattr(resolve_module, "YTDLP_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(YtdlpError, match="did not finish"):
        ytdlp_json("https://example.com/v")


def test_the_timeout_is_a_real_bound():
    assert 0 < YTDLP_TIMEOUT_SECONDS <= 600


def test_the_command_names_yt_dlp():
    """The console script if PATH has it, else `python -m yt_dlp` — yt-dlp is a
    dependency of this project, so the module form is always available."""
    argv = ytdlp_command()
    assert argv
    assert argv[0].endswith("yt-dlp") or argv[-1] == "yt_dlp"
