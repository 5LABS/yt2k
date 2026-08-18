"""Stage 1 — a URL becomes a work list.

`yt-dlp -J` on a video URL returns one object; on a playlist URL it returns an
object with `_type: "playlist"` and an `entries` array (D8). This module runs
that call, decides which of the two it got, and hands back `VideoRef`s.

**This is the only place in the project that shells out to yt-dlp for JSON and
the only place that reads its keys.** `metadata.py` imports `ytdlp_json` from
here rather than running its own subprocess: yt-dlp's output shape changes
between releases, and one file to fix is the whole point. `media.py` downloads
with yt-dlp, which is a different call with a different failure mode; JSON
parsing stays here.

**The playlist call passes `--flat-playlist`.** Without it, yt-dlp extracts full
metadata for every entry — minutes of network and megabytes of JSON to obtain an
id, a title and a channel, all of which stage 3 fetches again per video anyway,
after the guard has dropped the ones already processed. Paying for metadata on
videos that are about to be skipped is the cost that flag avoids.

**A channel URL is refused rather than expanded.** yt-dlp answers one for
`@3blue1brown` with a playlist of three playlists — Videos, Live, Shorts — which
flattens to 241 videos from a URL that named none. D8 excludes channel-wide
ingestion precisely because that cost is bounded by nothing the user chose, so
this module says so instead of quietly queueing it. The one form it cannot catch
is a tab URL such as `/@channel/videos`: yt-dlp returns that as an ordinary flat
playlist, indistinguishable from a hand-made one, and it expands. Asking for the
uploads list by name is at least asking.

Every function that parses a payload is pure and public, so the tests read saved
captures instead of the network. `resolve()` is the thin part on top.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from yt2k.types import VideoRef

__all__ = [
    "UNKNOWN_CHANNEL",
    "YTDLP_TIMEOUT_SECONDS",
    "JsonRunner",
    "YtdlpError",
    "is_playlist",
    "ref_from_entry",
    "refs_from_payload",
    "resolve",
    "watch_url",
    "ytdlp_command",
    "ytdlp_json",
]


class YtdlpError(Exception):
    """yt-dlp could not be run, failed, or returned something unusable.

    Per SPEC's failure taxonomy this is per-video and mostly permanent — a
    private or deleted video lands here — so the orchestrator records it against
    the stage that raised it and moves to the next video. A yt-dlp that is
    missing from PATH entirely is fatal for the run, but this layer cannot tell
    the difference; the message says which it was.
    """


#: The argv prefix, as a `Callable` so tests can assert on it without a
#: subprocess. Signature: argv -> the process's stdout.
JsonRunner = Callable[[Sequence[str]], str]

#: A hung metadata call must not hang the run. Generous: yt-dlp retries some
#: HTTP failures internally, and a large playlist's flat listing is paginated.
YTDLP_TIMEOUT_SECONDS = 120

#: Used when a payload names no channel at all. Playlist entries frequently do
#: not carry one (the flat form has `channel_url: null` per entry), so the
#: playlist's own channel is tried first; this is the last resort. Stage 3
#: replaces it with the real value from the per-video payload, which is why a
#: legible placeholder beats an empty string that would slug to nothing.
UNKNOWN_CHANNEL = "Unknown channel"

#: `_type` values that describe one video. `url`/`url_transparent` are what a
#: flat playlist's entries carry: a pointer, not an extracted video, which is
#: exactly the shape `--flat-playlist` exists to produce.
_VIDEO_TYPES = frozenset({"video", "url", "url_transparent"})
_PLAYLIST_TYPES = frozenset({"playlist", "multi_video"})

#: Extractors that mean "this entry is another listing, not a video". Some
#: channel URL forms flatten to entries of this kind instead of nested playlists.
_LISTING_IE_KEYS = frozenset({"YoutubeTab", "YoutubePlaylist"})

#: Verified against `https://www.youtube.com/@3blue1brown`: yt-dlp returns a
#: playlist whose three entries are themselves playlists — Videos (151), Live
#: (10), Shorts (80). Flattening it would have queued 241 videos from a URL that
#: named none, which is the cost D8 refuses to let a user incur by accident.
_CHANNEL_REFUSAL = (
    "this URL lists playlists rather than videos — a channel, most likely. Pass a "
    "video or a playlist URL: D8 excludes channel-wide ingestion, because its cost "
    "is bounded by nothing you chose."
)


def watch_url(video_id: str) -> str:
    """The canonical watch URL for a video id.

    Only used when a payload carries no URL of its own. SPEC scopes this tool to
    YouTube, so synthesising a YouTube URL is safe here in a way it would not be
    in a general-purpose downloader.
    """
    return f"https://www.youtube.com/watch?v={video_id}"


def ytdlp_command() -> list[str]:
    """How to invoke yt-dlp: the console script if it is on PATH, else the module.

    yt-dlp is a Python dependency of this project (SPEC's prerequisites table),
    so `python -m yt_dlp` under the interpreter running us is always correct and
    is preferred to failing when the console script is shadowed or absent from a
    venv's PATH.
    """
    found = shutil.which("yt-dlp")
    return [found] if found else [sys.executable, "-m", "yt_dlp"]


def _run(argv: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            list(argv),
            check=True,
            capture_output=True,
            text=True,
            timeout=YTDLP_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise YtdlpError(
            f"yt-dlp is not installed or not runnable as {argv[0]!r}: {exc}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise YtdlpError(
            f"yt-dlp did not finish within {YTDLP_TIMEOUT_SECONDS}s: {' '.join(argv)}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip().splitlines()
        tail = detail[-1] if detail else "no stderr"
        raise YtdlpError(f"yt-dlp exited {exc.returncode}: {tail}") from exc
    return completed.stdout


def ytdlp_json(
    url: str, *, flat: bool = False, runner: JsonRunner | None = None
) -> dict[str, Any]:
    """Run `yt-dlp -J` on `url` and return the parsed payload.

    `flat=True` adds `--flat-playlist`, which is what stage 1 wants and stage 3
    must not use. `runner` replaces the subprocess; tests pass a function that
    returns a saved capture and records the argv it was given.

    `--no-playlist` is always passed, and it is not the same knob. It decides
    only what a URL carrying *both* a video and a list — `watch?v=X&list=Y`, the
    URL the YouTube UI puts in the address bar while a playlist plays — means:
    without it yt-dlp reads that as the whole playlist, so copying a link to one
    video would enqueue two hundred. A URL naming only a playlist is unaffected
    (yt-dlp's `_yes_playlist` ignores the flag when there is no video id), so
    playlists still expand. The kind of URL decides, which is what D8 asks for.
    """
    argv = [*ytdlp_command(), "-J", "--no-warnings", "--no-playlist"]
    if flat:
        argv.append("--flat-playlist")
    argv.append(url)

    raw = (runner or _run)(argv)
    if not raw or not raw.strip():
        raise YtdlpError(f"yt-dlp returned no output for {url}")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise YtdlpError(f"yt-dlp output for {url} is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise YtdlpError(
            f"yt-dlp output for {url} is a {type(payload).__name__}, expected an object"
        )
    return payload


def is_playlist(payload: dict[str, Any]) -> bool:
    """Whether this payload is a playlist rather than a single video (D8).

    yt-dlp omits `_type` on a plain video, so a missing key means video.
    """
    return _payload_type(payload) in _PLAYLIST_TYPES


def _payload_type(payload: dict[str, Any]) -> str:
    kind = payload.get("_type")
    return kind if isinstance(kind, str) and kind else "video"


def _text(payload: dict[str, Any], *keys: str) -> str | None:
    """The first key present with a non-empty string value."""
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def ref_from_entry(
    entry: dict[str, Any], *, channel_fallback: str | None = None
) -> VideoRef | None:
    """One video payload or flat-playlist entry as a `VideoRef`.

    Returns `None` for an entry with no video id — nothing downstream can
    reference such an entry, and the guard, the bundle path and `pending.json`
    are all keyed by id. `refs_from_payload` treats that as "skip this entry",
    and raises only if a playlist yields no usable entry at all.

    `channel_fallback` is the enclosing playlist's channel. Flat entries usually
    carry no channel of their own, and a playlist's owner is a better guess than
    a placeholder — a wrong guess here is corrected by stage 3 before anything is
    written to disk.
    """
    video_id = _text(entry, "id", "display_id")
    if video_id is None:
        return None
    return VideoRef(
        video_id=video_id,
        url=_text(entry, "webpage_url", "url", "original_url") or watch_url(video_id),
        # A deleted or private entry in a flat playlist carries a placeholder
        # title such as "[Private video]" and no channel. It is kept rather than
        # filtered: it fails at stage 3 and is recorded as a per-video failure,
        # which is visible, where dropping it here would be silent.
        title=_text(entry, "title", "fulltitle") or video_id,
        channel=_text(entry, "channel", "uploader")
        or channel_fallback
        or UNKNOWN_CHANNEL,
    )


def refs_from_payload(payload: dict[str, Any]) -> list[VideoRef]:
    """Parse a resolve payload — video or playlist — into the work list.

    A video listed twice in one playlist yields one entry: without that, a run
    processes it twice, since the D8 guard only knows about bundles that
    completed in an *earlier* run.

    A playlist whose entries are themselves playlists is **refused**, not
    flattened — see `_CHANNEL_REFUSAL`.
    """
    kind = _payload_type(payload)
    if kind in _VIDEO_TYPES:
        ref = ref_from_entry(payload)
        if ref is None:
            raise YtdlpError("yt-dlp returned a video payload with no id")
        return [ref]
    if kind not in _PLAYLIST_TYPES:
        raise YtdlpError(f"yt-dlp returned an unsupported _type: {kind!r}")

    refs: list[VideoRef] = []
    seen: set[str] = set()
    for ref in _playlist_refs(payload):
        if ref.video_id in seen:
            continue
        seen.add(ref.video_id)
        refs.append(ref)
    if not refs:
        title = _text(payload, "title") or _text(payload, "id") or "playlist"
        raise YtdlpError(f"{title!r} contained no videos")
    return refs


def _playlist_refs(payload: dict[str, Any]) -> Iterator[VideoRef]:
    channel = _text(payload, "channel", "uploader")
    entries = payload.get("entries")
    if entries is None:
        return
    if not isinstance(entries, list):
        raise YtdlpError(
            f"playlist entries are a {type(entries).__name__}, expected a list"
        )
    for entry in entries:
        # yt-dlp emits null for an entry it could not extract at all.
        if not isinstance(entry, dict):
            continue
        if _payload_type(entry) in _PLAYLIST_TYPES or _text(
            entry, "ie_key", "extractor_key"
        ) in _LISTING_IE_KEYS:
            raise YtdlpError(_CHANNEL_REFUSAL)
        ref = ref_from_entry(entry, channel_fallback=channel)
        if ref is not None:
            yield ref


def resolve(url: str, *, runner: JsonRunner | None = None) -> list[VideoRef]:
    """A video or playlist URL becomes the run's work list (D8).

    The caller does not say which kind of URL it is; `_type` in the payload does.

    `runner` is a test seam — the signature IMPLEMENTATION.md specifies is
    `resolve(url)`, and that call still works unchanged.
    """
    return refs_from_payload(ytdlp_json(url, flat=True, runner=runner))
