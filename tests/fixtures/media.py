"""Generated media fixtures. Nothing third-party is committed to this repo.

IMPLEMENTATION.md's testing section is explicit about why: generated fixtures
let a test assert an *exact* expected output, which real footage never does. The
dedup builders below take that further -- they construct frames whose pairwise
dHash distances are known by construction, so `test_frames.py` can assert a kept
count rather than eyeball a directory.

Every builder writes into a directory you supply (a `tmp_path`) and returns the
paths it wrote. They are ordinary functions, not pytest fixtures, so a test that
needs a twelfth frame or a different drift step can just call one.

**The drift builder validates itself.** `drift_frames` measures what it produced
and raises if the sequence does not actually have the property the test is going
to rely on. A drift fixture that quietly fails to drift would make M5's most
important test pass under the dedup policy it exists to reject.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw, ImageFont

from yt2k.types import Frame

__all__ = [
    "DEFAULT_INTERVAL",
    "FRAME_SIZE",
    "FixtureUnavailable",
    "abrupt_change_frames",
    "as_frames",
    "distances",
    "drift_frames",
    "have_say",
    "identical_frames",
    "slide_frame",
    "spoken_wav",
    "synthetic_video",
    "tone_wav",
]

HASH_SIZE = 8
#: An exact multiple of the (HASH_SIZE + 1) x HASH_SIZE grid dHash reduces to,
#: so the downscale lands on block centres and the constructed distances survive
#: the round trip through JPEG.
FRAME_SIZE = (360, 320)

#: Seconds between sampled frames -- SPEC's default `sample_interval_seconds`.
DEFAULT_INTERVAL = 2.0


class FixtureUnavailable(RuntimeError):
    """A fixture needs a tool this machine does not have. Skip, do not fail."""


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #


def _frame_name(index: int, interval: float) -> str:
    """SPEC's `t<HHMMSS>.jpg`, so fixtures look like real bundle contents."""
    total = int(round(index * interval))
    return f"t{total // 3600:02d}{total // 60 % 60:02d}{total % 60:02d}.jpg"


def _image_from_bits(bits: list[list[bool]]) -> Image.Image:
    """Render a frame whose dHash is exactly `bits`.

    dHash reduces an image to (HASH_SIZE + 1) x HASH_SIZE luminance samples and
    emits one bit per horizontally adjacent pair. Building the image *from* that
    grid inverts the reduction, which is what makes the distances below exact
    rather than approximate: flipping one entry of `bits` moves the hash by
    exactly one bit.
    """
    grid = Image.new("L", (HASH_SIZE + 1, HASH_SIZE))
    for row_index, row in enumerate(bits):
        value = 128
        values = [value]
        for bit in row:
            value += 14 if bit else -14
            values.append(value)
        lift = max(0, 8 - min(values))
        for column, level in enumerate(values):
            grid.putpixel((column, row_index), max(0, min(255, level + lift)))
    return grid.resize(FRAME_SIZE, Image.NEAREST).convert("RGB")


def _checkerboard_bits() -> list[list[bool]]:
    return [[(r + c) % 2 == 0 for c in range(HASH_SIZE)] for r in range(HASH_SIZE)]


def _flip_first(bits: list[list[bool]], count: int) -> list[list[bool]]:
    out = [row[:] for row in bits]
    remaining = count
    for r in range(HASH_SIZE):
        for c in range(HASH_SIZE):
            if remaining <= 0:
                return out
            out[r][c] = not out[r][c]
            remaining -= 1
    return out


def _write(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95, subsampling=0)
    return path


def distances(paths: list[Path]) -> list[int]:
    """dHash Hamming distance between each frame and the one before it."""
    hashes = [imagehash.dhash(Image.open(p), HASH_SIZE) for p in paths]
    return [int(hashes[i + 1] - hashes[i]) for i in range(len(hashes) - 1)]


def identical_frames(
    dest: Path, count: int = 5, *, interval: float = DEFAULT_INTERVAL
) -> list[Path]:
    """`count` byte-identical frames. Dedup must keep exactly one."""
    image = _image_from_bits(_checkerboard_bits())
    return [
        _write(image, dest / _frame_name(i, interval)) for i in range(count)
    ]


def drift_frames(
    dest: Path,
    count: int = 8,
    *,
    step_bits: int = 4,
    threshold: int = 8,
    interval: float = DEFAULT_INTERVAL,
) -> list[Path]:
    """A slow, cumulative change: the crossfade / scrolling-code case.

    Each frame differs from the one before it by `step_bits` -- *less* than
    `threshold` -- while the last differs from the first by
    `step_bits * (count - 1)`, far more. This is the sequence that separates the
    two dedup policies: compared against its predecessor every frame is dropped
    and the change is never captured at all; compared against the last *kept*
    frame the drift accumulates and a frame is kept each time it crosses the
    threshold.

    With the defaults, comparing against the last kept frame keeps frames 0, 2,
    4 and 6 -- distances of exactly 8 each. Raises if the built sequence does
    not have that property.
    """
    if step_bits >= threshold:
        raise ValueError(
            f"step_bits={step_bits} must be below threshold={threshold}, or the "
            "sequence is not a drift"
        )
    base = _checkerboard_bits()
    paths = [
        _write(
            _image_from_bits(_flip_first(base, step_bits * i)),
            dest / _frame_name(i, interval),
        )
        for i in range(count)
    ]

    measured = distances(paths)
    if any(d != step_bits for d in measured):
        raise AssertionError(
            f"drift fixture is not a drift: consecutive distances {measured}, "
            f"expected every one to be {step_bits}"
        )
    hashes = [imagehash.dhash(Image.open(p), HASH_SIZE) for p in paths]
    span = int(hashes[-1] - hashes[0])
    if span < 3 * threshold:
        raise AssertionError(
            f"drift fixture spans only {span} bits; needs >= {3 * threshold} for "
            "the accumulated-drift assertion to mean anything"
        )
    return paths


def abrupt_change_frames(
    dest: Path,
    *,
    leading: int = 4,
    trailing: int = 3,
    interval: float = DEFAULT_INTERVAL,
) -> list[Path]:
    """`leading` identical frames, then a hard cut to a different `trailing` run.

    Dedup must keep exactly two: the first of each run.
    """
    base = _checkerboard_bits()
    before = _image_from_bits(base)
    after = _image_from_bits(_flip_first(base, 32))
    paths: list[Path] = []
    for i in range(leading):
        paths.append(_write(before, dest / _frame_name(i, interval)))
    for i in range(leading, leading + trailing):
        paths.append(_write(after, dest / _frame_name(i, interval)))
    return paths


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:  # pragma: no cover -- unreadable system font
                continue
    return ImageFont.load_default(size=size)


#: The text `slide_frame` draws. Tests that assert on OCR compare against this.
SLIDE_LINES = ("Retry policy", "backoff = 2 ** attempt", "max_attempts = 5")


def slide_frame(
    dest: Path,
    *,
    lines: tuple[str, ...] = SLIDE_LINES,
    name: str = "slide.jpg",
    size: tuple[int, int] = (1280, 720),
) -> Path:
    """A drawn "slide" with legible text.

    The one fixture meant to be *read* rather than hashed: a vision call over it
    should return `SLIDE_LINES` in `on_screen_text`, which makes it the fixture
    for an `-m api` smoke test of prompt 1.
    """
    image = Image.new("RGB", size, (250, 249, 245))
    draw = ImageDraw.Draw(image)
    title_font = _font(int(size[1] * 0.11))
    body_font = _font(int(size[1] * 0.07))
    y = int(size[1] * 0.18)
    for index, line in enumerate(lines):
        font = title_font if index == 0 else body_font
        draw.text((int(size[0] * 0.08), y), line, fill=(20, 20, 24), font=font)
        y += int(font.size * 1.6) if hasattr(font, "size") else int(size[1] * 0.12)
    return _write(image, dest / name)


def as_frames(paths: list[Path], *, interval: float = DEFAULT_INTERVAL) -> list[Frame]:
    """Pair generated frame files with the timestamps their names encode."""
    return [Frame(timestamp=i * interval, path=p) for i, p in enumerate(paths)]


# --------------------------------------------------------------------------- #
# Audio and video
# --------------------------------------------------------------------------- #


def tone_wav(
    dest: Path,
    *,
    seconds: float = 2.0,
    frequency: float = 440.0,
    sample_rate: int = 16_000,
    name: str = "tone.wav",
) -> Path:
    """A 16 kHz mono WAV, written with the stdlib -- no external tool needed.

    16 kHz mono is what `extract_audio` produces and what whisper.cpp wants, so
    this is a valid input to `transcribe` even though there is no speech in it.
    Use it wherever the test is about plumbing rather than about words.
    """
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    frames = int(seconds * sample_rate)
    payload = b"".join(
        struct.pack(
            "<h", int(20_000 * math.sin(2 * math.pi * frequency * n / sample_rate))
        )
        for n in range(frames)
    )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)
    return path


def have_say() -> bool:
    return shutil.which("say") is not None and shutil.which("ffmpeg") is not None


#: A word no transcriber will get right by luck. M4's "the vocabulary prompt
#: demonstrably changes the output" test needs exactly this: a proper noun that
#: is wrong without the prompt and right with it.
UNUSUAL_PROPER_NOUN = "Zygotron"

#: Neutral filler, repeated to build a run of speech ahead of the target
#: sentence. Deliberately free of the proper noun and of any term in the
#: vocabulary prompt: this material exists to *decode*, pushing the prompt
#: out of whisper's rolling history, not to be recognised.
FILLER_SENTENCE = (
    "The service reads the queue, applies the policy, and writes the result "
    "back to storage before the next batch begins. "
)


def spoken_wav(
    dest: Path,
    *,
    text: str = f"The {UNUSUAL_PROPER_NOUN} scheduler retries with exponential backoff.",
    name: str = "speech.wav",
    seconds_of_silence_before: float = 0.0,
    seconds_of_speech_before: float = 0.0,
    sample_rate: int = 16_000,
) -> Path:
    """Real synthesized speech, 16 kHz mono, via macOS `say` plus ffmpeg.

    This is the fixture M4's load-bearing tests need -- "does the vocabulary
    prompt actually bias decoding?" cannot be answered with a sine wave.

    `seconds_of_speech_before` prepends real filler speech, which is how you
    build the clip for the *other* M4 assertion. It must be speech, not
    silence: whisper's initial prompt is evicted from the rolling text
    history by **decoded tokens**, not by elapsed time. Silence decodes to
    approximately nothing, so `prompt_past` never fills, nothing is trimmed,
    and a test built on padding would pass with `--carry-initial-prompt`
    removed -- worse than no test, since it is the only one that proves the
    flag was set.

    `seconds_of_silence_before` pads the front with actual silence. It is kept
    for clips that need a quiet lead-in; it does **not** exercise eviction.

    Raises `FixtureUnavailable` off macOS or without ffmpeg -- skip, do not fail.
    """
    if not have_say():
        raise FixtureUnavailable("needs macOS `say` and ffmpeg")
    dest.mkdir(parents=True, exist_ok=True)
    raw = dest / f"{name}.aiff"
    path = dest / name
    body = text
    if seconds_of_speech_before > 0:
        # `say` runs near 175 wpm; ~2.9 words a second is a safe underestimate,
        # and overshooting the target costs only synthesis time.
        words = int(seconds_of_speech_before * 2.9)
        repeats = max(1, -(-words // len(FILLER_SENTENCE.split())))
        body = (FILLER_SENTENCE * repeats) + text
    subprocess.run(["say", "-o", str(raw), body], check=True, capture_output=True)
    filters = []
    if seconds_of_silence_before > 0:
        filters = ["-af", f"adelay={int(seconds_of_silence_before * 1000)}:all=1"]
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw),
            *filters,
            "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    raw.unlink()
    return path


def synthetic_video(
    dest: Path,
    *,
    seconds: float = 6.0,
    fps: int = 10,
    height: int = 180,
    name: str = "video.mp4",
) -> Path:
    """A short H.264 video with an audio track, built by ffmpeg from lavfi.

    IMPLEMENTATION.md's testing section asks for this by name: `fetched_media`
    faked behind a protocol that yields a temp directory containing a short
    generated video. That is what makes M4's and M8's cleanup assertions -- the
    ones that only fire on the failure path -- runnable on every commit instead
    of by hand.

    Raises `FixtureUnavailable` without ffmpeg.
    """
    if shutil.which("ffmpeg") is None:
        raise FixtureUnavailable("needs ffmpeg")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    width = height * 16 // 9
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate={fps}:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path
