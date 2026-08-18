"""Frame sampling, dHash deduplication and the per-video spend bound (M5).

Three pure-ish steps, in the order the pipeline runs them:

    paths  = sample(video, cfg.sample_interval_seconds, tmp_dir)
    kept   = dedup(paths, cfg.dhash_threshold)
    kept   = enforce_budget(kept, cfg.max_kept_frames, threshold=cfg.dhash_threshold)

`enforce_budget` comes last and **before the describe stage starts**, because
every frame that survives it is a paid vision call (D25). Nothing in this module
imports `llm`; the stage that spends money is M6's and it must not be reachable
from here.

Two things in here are easy to get subtly wrong, so they are stated plainly:

**`dedup` compares each candidate against the last *kept* frame, never against
its immediate predecessor.** Against the predecessor, a slow transition -- a
crossfade, a slide that scrolls, a screencast where code appears a line at a
time -- moves less than the threshold on every single step, so every frame after
the first is dropped and the change is never captured at all, however different
the end state is from the start. Against the last kept frame the drift
accumulates and one frame is kept at the point the picture has actually changed.
`tests/fixtures/media.drift_frames` is built to tell the two apart: under the
correct policy it keeps four frames, under the wrong one exactly one. A test
over identical frames passes under both policies and proves nothing.

**The budget raises rather than truncates.** Describing the first 300 of 800
kept frames produces a bundle that looks complete and is not, which is the
failure class this project exists to avoid. The orchestrator turns
`FrameBudgetExceeded` into `partial` at `Stage.FRAMES` -- `frames`, not
`sample`; SPEC's `failed_stage: sample` was an error and there is no such stage.

The algorithm is **dHash** and the knob is `dhash_threshold` (D27): Hamming
distances are not comparable across hash families, so provenance names the one
that was used. The default threshold (8) and sample interval (2s) are
uncalibrated starting points, which is why both are configurable and why nothing
here hard-codes either.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import ClassVar

import imagehash
from PIL import Image

from yt2k.types import Frame, Stage

__all__ = [
    "HASH_SIZE",
    "FrameBudgetExceeded",
    "FrameSamplingError",
    "dedup",
    "dhash",
    "enforce_budget",
    "frame_filename",
    "sample",
]

#: dHash grid size. 8 gives the 64-bit hash `Config._BOUNDS` caps
#: `dhash_threshold` against. Changing it changes what every recorded threshold
#: means, so it is a constant here rather than a knob: a knob would need a
#: provenance field of its own to be honest.
HASH_SIZE = 8

FFMPEG = "ffmpeg"


class FrameSamplingError(RuntimeError):
    """ffmpeg could not be run, or ran and failed.

    Not in IMPLEMENTATION.md's M5 block, which names only `FrameBudgetExceeded`;
    a subprocess that exits non-zero still has to surface as something, and a
    bare `CalledProcessError` loses the stderr the user needs. The orchestrator
    records it at `Stage.FRAMES` like any other failure of this stage.
    """


class FrameBudgetExceeded(Exception):
    """More frames survived dedup than `max_kept_frames` allows (D25).

    Carries the numbers as attributes as well as in the message, so the
    orchestrator can record a structured error without re-parsing prose.

    Retrying is free and will fail again identically until someone raises
    `dhash_threshold` or the cap. That is correct: it is a decision to make, not
    a condition to retry into.
    """

    #: The stage this is recorded under. `Stage.FRAMES`; there is no
    #: `Stage.SAMPLE`, whatever SPEC's frame-budget paragraph used to say.
    stage: ClassVar[Stage] = Stage.FRAMES

    def __init__(self, kept_count: int, limit: int, threshold: int | None = None):
        self.kept_count = kept_count
        self.limit = limit
        self.threshold = threshold
        at_threshold = f" at dhash_threshold={threshold}" if threshold is not None else ""
        super().__init__(
            f"dedup kept {kept_count} frames{at_threshold}, above "
            f"max_kept_frames={limit}. Raise dhash_threshold to keep fewer, raise "
            f"max_kept_frames to allow more, or skip this video -- retrying "
            f"unchanged fails identically."
        )


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #


def dhash(path: Path) -> imagehash.ImageHash:
    """The dHash of one frame file.

    Public because `dedup` is not the only thing that wants it: sweeping
    thresholds over an already-sampled directory is the calibration experiment
    DECISIONS.md leaves open, and it needs exactly this plus a subtraction.
    """
    with Image.open(path) as image:
        return imagehash.dhash(image, HASH_SIZE)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


def frame_filename(timestamp: float) -> str:
    """SPEC's `t<HHMMSS>.jpg`.

    The name encodes the timestamp so a frame traces back to a point in the
    video by inspection -- in `frames/`, in a `notes.md` caption, and in
    `descriptions.json` -- without a lookup table anyone can get out of step.
    """
    total = int(round(timestamp))
    return f"t{total // 3600:02d}{total // 60 % 60:02d}{total % 60:02d}.jpg"


def _probe_duration(video: Path) -> float | None:
    """`video`'s duration in seconds, or `None` if it cannot be established.

    Best effort on purpose: a missing or uncooperative ffprobe must not fail a
    stage that ffmpeg itself handled fine. It exists only to sanity-check the
    timestamps `sample` derives.
    """
    binary = shutil.which("ffprobe")
    if binary is None:
        return None
    result = subprocess.run(
        [
            binary, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float((result.stdout or "").strip())
    except ValueError:
        return None


def sample(video: Path, interval: float, dest: Path) -> list[Frame]:
    """Write one frame every `interval` seconds of `video` into `dest`.

    Returns them in timestamp order, named `t<HHMMSS>.jpg`. `dest` is created if
    it does not exist and nothing else in it is touched.

    ffmpeg is invoked once for the whole video: the `fps` filter is what makes
    that a single decode pass instead of one seek-and-decode per frame.
    Frames land in a staging directory first and are renamed into place, so a
    failed run leaves no half-numbered `%06d.jpg` files behind for the next one
    to mistake for its own output.

    `interval` is seconds and must be at least 1 -- the filename convention has
    one-second resolution, and a shorter interval would produce two frames
    claiming the same name and silently losing one.
    """
    if interval < 1:
        raise ValueError(
            f"interval must be at least 1 second, got {interval}: `t<HHMMSS>` "
            "filenames cannot distinguish two frames inside the same second"
        )
    binary = shutil.which(FFMPEG)
    if binary is None:
        raise FrameSamplingError(f"{FFMPEG} is not on PATH; frame sampling needs it")

    dest.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".sampling-", dir=dest))
    try:
        result = subprocess.run(
            [
                binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(video),
                "-vf", f"fps=1/{interval:g}",
                "-q:v", "2",
                str(staging / "%06d.jpg"),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or "").strip().splitlines()
            raise FrameSamplingError(
                f"{FFMPEG} failed on {video} (exit {result.returncode}): "
                + (detail[-1] if detail else "no stderr")
            )

        frames: list[Frame] = []
        seen: set[str] = set()
        duration = _probe_duration(video)
        for index, produced in enumerate(sorted(staging.iterdir())):
            timestamp = index * interval
            name = frame_filename(timestamp)
            if name in seen:  # pragma: no cover -- interval >= 1 rules it out
                raise FrameSamplingError(
                    f"two frames would both be called {name}; interval={interval} "
                    "is too short for the `t<HHMMSS>` filename convention"
                )
            seen.add(name)
            target = dest / name
            produced.replace(target)
            frames.append(Frame(timestamp=timestamp, path=target))

        if duration is not None and frames:
            last = frames[-1].timestamp
            if last > duration + interval:
                raise FrameSamplingError(
                    f"frame timestamps ran past the end of {video}: last frame "
                    f"at {last:.0f}s in a {duration:.0f}s video. Timestamps are "
                    f"derived as index * interval, so this means the fps filter "
                    f"produced more frames than the duration allows -- variable "
                    f"frame rate, or a non-zero container start time. Every "
                    f"timestamp after the first extra frame is wrong by a "
                    f"growing offset, which would silently misalign each "
                    f"frame's transcript window and its caption in notes.md."
                )
        return frames
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Dedup
# --------------------------------------------------------------------------- #


def dedup(frames: list[Frame], threshold: int) -> list[Frame]:
    """Keep the frames that differ from the last kept one by `threshold` or more.

    D3, and the module docstring's first warning: the reference hash advances
    only when a frame is *kept*. That single line is the difference between
    catching a slow transition and dropping it entirely.

    `threshold` is a Hamming distance over a 64-bit dHash. 0 keeps everything
    (every distance is >= 0); 65 or more would keep exactly one frame per video,
    which is why `config.py` caps it at 64.

    The input list is not modified and the returned frames are the same objects,
    in the same order.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")

    kept: list[Frame] = []
    reference: imagehash.ImageHash | None = None
    for frame in frames:
        digest = dhash(frame.path)
        if reference is None or int(digest - reference) >= threshold:
            kept.append(frame)
            # Only on a keep. Advancing this every iteration is the
            # compare-with-predecessor bug.
            reference = digest
    return kept


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #


def enforce_budget(
    kept: list[Frame], limit: int, *, threshold: int | None = None
) -> list[Frame]:
    """Return `kept` unchanged, or raise if it is over `limit` (D25).

    Call this before the describe stage starts. It never truncates: a bundle
    describing the first 300 of 800 frames is complete-looking and wrong, and
    the point of failing here is that the user finds out before the money is
    spent rather than after.

    `threshold` is optional and only enriches the error message.
    IMPLEMENTATION.md asks for a message naming "the count, the threshold and
    the cap" but gives `enforce_budget` a signature with no threshold in it;
    this keyword closes that gap without changing the normative positional
    signature.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if len(kept) > limit:
        raise FrameBudgetExceeded(len(kept), limit, threshold)
    return kept
