# Test fixtures

Two kinds of thing live here, and they are treated differently.

## Generated — `media.py`

Frames, audio and video are **built at test time** into a `tmp_path`. Nothing
binary is committed. Beyond keeping third-party content out of the repo, this is
what lets a test assert an exact expected output: `drift_frames` constructs a
sequence whose pairwise dHash distances are known by construction, so
`test_frames.py` can assert a kept *count* instead of eyeballing a directory.

`drift_frames` validates what it built and raises if the sequence is not
actually a drift. That matters — a drift fixture that quietly fails to drift
would let M5's most important test pass under the dedup policy it exists to
reject.

Builders that need an external tool (`spoken_wav` needs macOS `say`,
`synthetic_video` needs `ffmpeg`) raise `FixtureUnavailable`. The `conftest.py`
fixtures wrapping them call `pytest.skip`; do the same if you call them
directly. Do not let a missing tool turn into a failure that reads like a bug in
the code under test.

## Captured — `ytdlp/*.json`

The one thing that genuinely needed the network once. Three payloads:

| File | What it is | Why |
|---|---|---|
| `video_with_chapters.json` | `yt-dlp -J` on a talk with 11 chapters, 19 manual subtitle tracks, `language: en-US` | M2's chaptered path; M3's "prefer a track matching the audio language" has real mismatched tracks to reject |
| `video_no_chapters.json` | `yt-dlp -J` on a video with `chapters: null` | M2 must yield an empty list, never None — and this is the common case, since yt-dlp reports no chapters for most videos |
| `playlist_flat.json` | `yt-dlp -J --flat-playlist --playlist-end 5` | M2's playlist path, `_type: "playlist"` with an `entries` array |

**These are real captures, not hand-authored.** Re-capture them with:

```
uv run python tests/fixtures/ytdlp/capture.py
```

Two documented departures from raw `yt-dlp -J` output, both in `capture.py`:

- `formats`, `thumbnails`, `heatmap` and similar are dropped. No module in this
  project reads them, and they are hundreds of kilobytes of noise.
- `automatic_captions` is thinned to a handful of languages including the audio
  language. YouTube returns ~157, nearly all machine translations of the same
  track, which was 490 KB of a 550 KB payload. The *shape* is what M3 parses.

The signed `url` values inside the caption entries expire within hours of
capture. Nothing should ever fetch them; if a test needs caption *text*, write
it inline.

**The playlist payload is the flat form.** A non-flat `-J` on a playlist fetches
full metadata for every entry — minutes of network and megabytes of JSON for
something `resolve()` only needs an id, title and channel out of. If `resolve()`
ends up calling `-J` without `--flat-playlist`, this fixture is the wrong shape
and should be re-captured rather than worked around.
