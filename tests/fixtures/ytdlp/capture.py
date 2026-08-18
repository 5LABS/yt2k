#!/usr/bin/env python3
"""Re-capture the saved `yt-dlp -J` payloads. Requires network.

    uv run python tests/fixtures/ytdlp/capture.py

The tests never run this -- they read the committed JSON. It exists so the
fixtures can be refreshed when yt-dlp's output shape changes, which it does
between releases, and so nobody has to guess how they were made.

Payloads are pruned: `formats`, `thumbnails`, `heatmap` and friends are hundreds
of kilobytes of data no module in this project reads, and a fixture nobody can
open in an editor is a fixture nobody checks. Everything the pipeline parses is
kept verbatim -- including `subtitles` and `automatic_captions`, which M3 picks
a track out of. `PRUNED_KEYS` is the whole of the difference from raw output.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

# Keys dropped from every object in the payload, at any depth.
PRUNED_KEYS = frozenset(
    {
        "formats",
        "requested_formats",
        "requested_downloads",
        "thumbnails",
        "heatmap",
        "automatic_captions_by_lang",
        "_format_sort_fields",
        "http_headers",
    }
)

# `automatic_captions` arrives with ~157 languages, nearly all of them YouTube's
# machine translations of the same track, and accounts for ~490 KB of a 550 KB
# payload. The *shape* is what M3 parses, not the language census, so keep a
# representative handful -- always including the audio language, so the
# prefer-a-matching-track rule has something to prefer. The signed `url` values
# expire within hours of capture and are not usable as live URLs by anything.
KEEP_CAPTION_LANGS = frozenset({"en", "en-orig", "de", "es", "fr", "ja"})

CAPTURES: list[tuple[str, str, list[str]]] = [
    # (output filename, URL, extra yt-dlp flags)
    (
        "video_with_chapters.json",
        "https://www.youtube.com/watch?v=8aGhZQkoFbQ",
        [],
    ),
    (
        "video_no_chapters.json",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        [],
    ),
    (
        "playlist_flat.json",
        "https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi",
        ["--flat-playlist", "--playlist-end", "5"],
    ),
]


def prune(value: object) -> object:
    if isinstance(value, dict):
        return {k: prune(v) for k, v in value.items() if k not in PRUNED_KEYS}
    if isinstance(value, list):
        return [prune(v) for v in value]
    return value


def thin_captions(payload: dict) -> dict:
    auto = payload.get("automatic_captions")
    if not isinstance(auto, dict):
        return payload
    keep = set(KEEP_CAPTION_LANGS)
    language = payload.get("language")
    if isinstance(language, str):
        keep.add(language)
        keep.add(language.split("-")[0])
    payload["automatic_captions"] = {k: v for k, v in auto.items() if k in keep}
    return payload


def main() -> int:
    for name, url, flags in CAPTURES:
        print(f"capturing {name} <- {url}", file=sys.stderr)
        raw = subprocess.run(
            ["yt-dlp", "-J", "--no-warnings", *flags, url],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        payload = thin_captions(prune(json.loads(raw)))
        (HERE / name).write_text(
            json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
