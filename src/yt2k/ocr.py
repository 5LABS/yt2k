"""On-screen text via Apple's Vision framework. Local, free, deterministic.

`on_screen_text` exists so slide and code text is searchable **exactly** (D17).
A language model cannot promise that -- it samples tokens, it does not read
pixels, and PROMPTS.md had to tell it to "omit rather than guess" precisely
because of that. Vision has no such problem: it returns what is there, the same
way every time.

Measured on this project's own frames (1920x1080, M4 Max):

    t000214.jpg     586 ms   67 regions   1590 chars
    20-frame sample 256 ms/frame average, 18 of 20 had text

The model was producing ~1661 characters for that same frame as part of a 25-45
second call. Vision does the same volume in a quarter of a second, for nothing.
Across 194 frames that is ~50 seconds of local compute instead of hours of paid
generation.

## What this does *not* do

Vision reads text without understanding it. On a real frame it returns the
useful (`_archive-vault`) alongside fragments and UI chrome (`<%`, `>-`, `85`).
It cannot tell you the code on screen is a retry loop, and it will happily
transcribe a menu bar.

So this supplies the *literal strings* and the model keeps the *meaning*: it
still writes `description` and `frame_type`, and it is handed this text as
context so the description is better informed than it would be from pixels
alone. Neither replaces the other.

## Degrading

Vision is macOS-only and needs `pyobjc`. `extract` returns `None` -- never
raises -- when either is missing, so a Linux checkout or an install without the
optional extra keeps working with the text field simply empty. `available()`
says which you are getting, so a caller can record it rather than guess.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = ["OcrResult", "available", "extract", "unavailable_reason"]

#: Vision's own enum. 0 is `.accurate`, 1 is `.fast`. Accurate is ~250ms on a
#: 1080p frame, which is far below the threshold where speed would matter here,
#: so there is no reason to trade quality for it.
_LEVEL_ACCURATE = 0


@dataclass(frozen=True)
class OcrResult:
    """What Vision found, and how long it took.

    `regions` is the raw line count before joining -- a useful signal on its
    own, because a frame with 67 regions is a slide and a frame with 1 is a
    lower-third caption.
    """

    text: str
    regions: int
    seconds: float

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@lru_cache(maxsize=1)
def _vision() -> tuple[object, object] | None:
    """The two frameworks, imported once, or `None` if unavailable."""
    try:
        import Quartz  # noqa: PLC0415 -- optional, macOS-only
        import Vision  # noqa: PLC0415
    except ImportError:
        return None
    return Vision, Quartz


@lru_cache(maxsize=1)
def unavailable_reason() -> str | None:
    """Why OCR is off, or `None` when it is on.

    Worth a sentence rather than a bool: "no text in any frame" and "the OCR
    backend never loaded" look identical in the output, and only one of them is
    a problem.
    """
    import sys  # noqa: PLC0415

    if sys.platform != "darwin":
        return f"Apple Vision is macOS-only; this is {sys.platform}"
    if _vision() is None:
        return (
            "pyobjc is not installed. Install the optional extra: "
            "`uv sync --extra ocr`"
        )
    return None


def available() -> bool:
    """Whether `extract` will actually do anything."""
    return unavailable_reason() is None


def extract(image: Path, *, language_correction: bool = True) -> OcrResult | None:
    """Every text region Vision finds in `image`, joined by newlines.

    Returns `None` when OCR is unavailable -- see `unavailable_reason`. Never
    raises for a frame it cannot read: a frame that defeats OCR is a frame with
    no text, which is an ordinary outcome, not an error worth failing a stage
    over.

    `language_correction` lets Vision use a language model to fix likely
    misreads. On by default, but it is the wrong choice for frames that are
    mostly code or identifiers, where "correcting" `usr` to `user` is a
    corruption of the exact text this function exists to preserve.
    """
    frameworks = _vision()
    if frameworks is None:
        return None
    vision, quartz = frameworks

    from Foundation import NSURL  # noqa: PLC0415

    url = NSURL.fileURLWithPath_(str(image))
    source = quartz.CGImageSourceCreateWithURL(url, None)
    if source is None:
        return OcrResult(text="", regions=0, seconds=0.0)
    cg_image = quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    if cg_image is None:
        return OcrResult(text="", regions=0, seconds=0.0)

    request = vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(_LEVEL_ACCURATE)
    request.setUsesLanguageCorrection_(language_correction)

    handler = vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
    started = time.monotonic()
    ok, _error = handler.performRequests_error_([request], None)
    seconds = time.monotonic() - started
    if not ok:
        return OcrResult(text="", regions=0, seconds=seconds)

    observations = request.results() or []
    lines: list[str] = []
    for observation in observations:
        candidates = observation.topCandidates_(1)
        if candidates:
            lines.append(str(candidates[0].string()))
    return OcrResult(text="\n".join(lines), regions=len(lines), seconds=seconds)
