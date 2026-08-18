"""One download per video, and a temp directory that cannot outlive the failure.

Two things this module exists to guarantee, both of which are silent when broken:

**One fetch.** The transcript needs audio and the frame stage needs pixels. Both
come out of a single yt-dlp download capped at `max_video_height`; the audio is
extracted from that file locally with ffmpeg. A second, audio-only download
would double the network cost and can land on a different rendition of the same
video, so the two stages would no longer be looking at the same material.

**One teardown.** `fetched_media` is a context manager rather than a
`fetch`/`delete` pair so "removed on the success path *and* the failure path" is
a language guarantee instead of a rule someone has to remember at four `return`
statements. Teardown removes the directory it created, by handle -- never by
recomputing a path from the ref. Cleanup handed the wrong path deletes bundle
contents, and it does so only on the failure path, which is the path least
likely to be exercised by hand.

`Media` lives here rather than in `types.py` because it owns a directory on disk
and must not outlive it.

The temp directory spans two milestones: it opens before transcription and
closes after the frame stage has sampled it (the orchestrator holds it across
both). It contains only downloaded and derived media. Nothing already written
into the bundle -- `transcript.md`, `frames/` -- is ever inside it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from yt2k.types import VideoRef

__all__ = [
    "AUDIO_NAME",
    "VIDEO_STEM",
    "CommandRunner",
    "Media",
    "MediaError",
    "MediaToolNotFound",
    "audio_command",
    "download_command",
    "extract_audio",
    "fetched_media",
    "probe_command",
    "probe_height",
    "run_command",
    "ytdlp_argv",
]


class MediaError(RuntimeError):
    """A download, probe or extraction that did not produce what was asked for.

    Per-video and recoverable in SPEC's taxonomy: the orchestrator marks the
    video `partial` at `media` and moves on to the next one.
    """


class MediaToolNotFound(MediaError):
    """`yt-dlp`, `ffmpeg` or `ffprobe` could not be run at all.

    A subclass of `MediaError` so a per-video handler still catches it, and a
    distinct type so the orchestrator can tell "this video is broken" from "this
    machine is missing a prerequisite and every remaining video will fail the
    same way".
    """


#: The stem every downloaded file gets, so the finished file is found by name
#: rather than by guessing which of yt-dlp's intermediates is the real one.
#: The extension is left to yt-dlp: forcing a container makes it remux, and a
#: vp9+opus stream muxed into mp4 is a lossy re-encode for no gain here.
VIDEO_STEM = "video"

#: 16 kHz mono, which is what whisper.cpp wants and what `tests/fixtures/media.py`
#: generates. Named so `transcribe`'s tests and this module agree.
AUDIO_NAME = "audio.wav"


class CommandRunner(Protocol):
    """How this module reaches a subprocess.

    A parameter rather than a hard call to `subprocess.run` because M4's
    load-bearing assertion -- *exactly one* download per video -- is an
    assertion about invocations, and counting them is the only way to make it.
    Production passes nothing and gets `run_command`.
    """

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]: ...


def run_command(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run `argv`, capturing both streams. Never raises on a non-zero exit.

    Exit status is the caller's to interpret: a failed ffprobe and a failed
    download want different messages, and both want the tool's own stderr in
    them rather than a bare `CalledProcessError`.
    """
    try:
        return subprocess.run(list(argv), capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise MediaToolNotFound(f"{argv[0]} is not installed or not on PATH") from exc
    except OSError as exc:  # not executable, wrong architecture, ...
        raise MediaToolNotFound(f"cannot run {argv[0]}: {exc}") from exc


def ytdlp_argv() -> list[str]:
    """How to invoke yt-dlp: the console script if it is on PATH, else the module.

    yt-dlp is a Python dependency of this project (pyproject), so
    `python -m yt_dlp` is always available even when the console script is not
    on PATH -- which is the case whenever the tool is invoked outside its own
    virtualenv's `bin`.
    """
    script = shutil.which("yt-dlp")
    return [script] if script else [sys.executable, "-m", "yt_dlp"]


@dataclass(frozen=True)
class Media:
    """A downloaded video and the directory it is about to be deleted with."""

    video: Path  # inside tmp_dir
    tmp_dir: Path  # per-video, outside the library root
    height: int  # what was actually obtained, not what was asked for


def _is_data_403(result: subprocess.CompletedProcess[str]) -> bool:
    """A media-data 403 -- the failure the android-client retry can fix.

    Deliberately narrow: a 403 on the *page* (private video, geo block) fails
    metadata resolution long before this stage, so a 403 here is the
    data-download variant. Anything else re-raises unchanged; retrying a
    different failure with a different client would only blur the error.
    """
    return "HTTP Error 403" in (result.stderr or "")


def download_command(
    ref: VideoRef, *, max_height: int, dest: Path, player_client: str | None = None
) -> list[str]:
    """The one download. Exposed so a test can assert on the arguments.

    The selector has no unbounded fallback on purpose. `bv*+ba/b` with a
    trailing `/b` would silently hand back a 2160p rendition when nothing
    matched the cap -- and the cap exists to bound disk and decode time, so
    quietly exceeding it is worse than failing. YouTube offers 360p for
    everything, so the only videos this refuses are ones where the cap was set
    below anything that exists, which is a configuration error worth hearing
    about.
    """
    selector = f"bv*[height<={max_height}]+ba/b[height<={max_height}]"
    client_args = (
        ["--extractor-args", f"youtube:player_client={player_client}"]
        if player_client
        else []
    )
    return [
        *ytdlp_argv(),
        *client_args,
        # A watch URL that carries `&list=` downloads the whole playlist without
        # this. The resolve stage decides what the work list is; this one fetches
        # exactly the video it was handed.
        "--no-playlist",
        "--no-progress",
        "-f",
        selector,
        "-o",
        str(dest / f"{VIDEO_STEM}.%(ext)s"),
        ref.url,
    ]


def probe_command(video: Path) -> list[str]:
    return [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height",
        "-of",
        "json",
        str(video),
    ]


def audio_command(video: Path, dest: Path) -> list[str]:
    """ffmpeg over the already-downloaded file. 16 kHz mono PCM, as whisper wants."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(dest),
    ]


def _fail(what: str, result: subprocess.CompletedProcess[str]) -> MediaError:
    detail = (result.stderr or result.stdout or "").strip()
    tail = "\n".join(detail.splitlines()[-8:])
    return MediaError(f"{what} failed (exit {result.returncode}){': ' + tail if tail else ''}")


def _downloaded_file(dest: Path) -> Path:
    """The merged output, not one of yt-dlp's per-format intermediates.

    Intermediates are named `video.f299.mp4` and have a stem of `video.f299`, so
    an exact stem match distinguishes them from the finished `video.mp4` without
    needing to know which format ids were chosen.
    """
    candidates = sorted(p for p in dest.glob(f"{VIDEO_STEM}.*") if p.stem == VIDEO_STEM)
    if not candidates:
        listing = ", ".join(sorted(p.name for p in dest.iterdir())) or "nothing"
        raise MediaError(
            f"yt-dlp reported success but wrote no {VIDEO_STEM}.* file; {dest} holds {listing}"
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise MediaError(f"expected one downloaded file in {dest}, found {names}")
    return candidates[0]


def probe_height(video: Path, *, runner: CommandRunner = run_command) -> int:
    """The height of the file on disk.

    Read off the pixels rather than off the format yt-dlp was asked for, because
    provenance has to say what was *used*. A video whose best rendition is 720p
    records 720 under a 1080 cap, and the difference is invisible if the number
    comes from the request.
    """
    result = runner(probe_command(video))
    if result.returncode != 0:
        raise _fail(f"ffprobe on {video.name}", result)
    try:
        streams = json.loads(result.stdout)["streams"]
        height = int(streams[0]["height"])
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise MediaError(f"ffprobe reported no video stream height for {video}") from exc
    if height <= 0:
        raise MediaError(f"ffprobe reported a height of {height} for {video}")
    return height


@contextmanager
def fetched_media(
    ref: VideoRef,
    *,
    max_height: int,
    tmp_root: Path,
    runner: CommandRunner = run_command,
) -> Iterator[Media]:
    """Download `ref` into a fresh temp directory; remove it on the way out.

    The directory is created before the download starts and removed in a
    `finally`, so an exception anywhere -- in the download, in transcription, in
    frame sampling, in the orchestrator between the two -- still tears it down.
    Nothing outside the directory this call created is touched.
    """
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"yt2k-{ref.video_id}-", dir=tmp_root))
    try:
        result = runner(download_command(ref, max_height=max_height, dest=tmp_dir))
        if result.returncode != 0 and _is_data_403(result):
            # YouTube intermittently 403s media-data downloads on the default
            # web player client while metadata still resolves (SABR-only
            # streaming experiment, yt-dlp issue #12482, observed live
            # 2026-08-18). The android client keeps working -- but only alone:
            # mixing clients poisons format selection with the 403-ing web
            # formats. The android formats can cap lower (360p was the sole
            # survivor on the day this was written); `Media.height` records
            # what was actually obtained, so provenance stays honest.
            print(
                f"note: {ref.video_id}: data download 403'd on the default "
                "client; retrying with player_client=android",
                file=sys.stderr,
            )
            result = runner(
                download_command(
                    ref, max_height=max_height, dest=tmp_dir, player_client="android"
                )
            )
        if result.returncode != 0:
            raise _fail(f"yt-dlp on {ref.url}", result)
        video = _downloaded_file(tmp_dir)
        yield Media(video=video, tmp_dir=tmp_dir, height=probe_height(video, runner=runner))
    finally:
        # By handle. Recomputing this path from `ref` is how cleanup ends up
        # pointed at a bundle directory. `ignore_errors` so a teardown problem
        # cannot replace the exception that is already on its way out -- the
        # directory is under `tmp_root`, where a leak is recoverable and a
        # masked failure is not.
        shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_audio(media: Media, *, runner: CommandRunner = run_command) -> Path:
    """16 kHz mono WAV beside the video, in the same temp directory.

    Local extraction from the file already on disk. Asking yt-dlp for
    `-x --audio-format wav` instead would be a second download.
    """
    if not media.video.exists():
        raise MediaError(f"no downloaded video at {media.video}")
    destination = media.tmp_dir / AUDIO_NAME
    result = runner(audio_command(media.video, destination))
    if result.returncode != 0:
        raise _fail(f"ffmpeg audio extraction from {media.video.name}", result)
    if not destination.exists() or destination.stat().st_size == 0:
        raise MediaError(f"ffmpeg reported success but wrote no audio to {destination}")
    return destination
