"""Tests for the fixtures themselves.

W1-e's dedup tests assert a kept *count* against `drift_frames`, and W1-b parses
`ytdlp/*.json` directly. A fixture that quietly stopped having the property it
was built for would not fail those tests — it would make them pass for the wrong
reason. So the fixtures get their own checks, here, before anyone builds on them.

(`tests/fixtures/` is W0-owned. This file is the only test module outside the
three the W0 brief names; it exists so that nothing downstream inherits an
unverified fixture.)
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import imagehash
import pytest
from fixtures import media
from PIL import Image as PILImage

# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #


def _hashes(paths: list[Path]) -> list[imagehash.ImageHash]:
    return [imagehash.dhash(PILImage.open(p), media.HASH_SIZE) for p in paths]


def test_identical_frames_are_identical(identical_frames: list[Path]):
    assert len(identical_frames) == 5
    assert media.distances(identical_frames) == [0, 0, 0, 0]


def test_frames_are_named_the_way_spec_names_them(identical_frames: list[Path]):
    # `t<HHMMSS>.jpg`, at the default two-second sample interval.
    assert [p.name for p in identical_frames] == [
        "t000000.jpg",
        "t000002.jpg",
        "t000004.jpg",
        "t000006.jpg",
        "t000008.jpg",
    ]


def test_drift_frames_drift_by_less_than_the_threshold(drift_frames: list[Path]):
    assert media.distances(drift_frames) == [4] * 7
    assert all(d < 8 for d in media.distances(drift_frames))


def test_drift_frames_end_up_far_from_where_they_started(drift_frames: list[Path]):
    hashes = _hashes(drift_frames)
    assert int(hashes[-1] - hashes[0]) == 28


def test_drift_accumulates_against_the_last_kept_frame(drift_frames: list[Path]):
    """The property that separates the two dedup policies.

    Not a test of `dedup` — that module does not exist yet. This walks the same
    rule by hand over the fixture, so that when W1-e asserts "keeps four
    frames", the fixture is already known to support that answer. Under
    compare-with-predecessor the same sequence keeps exactly one.
    """
    hashes = _hashes(drift_frames)
    threshold = 8

    kept_against_last_kept = [0]
    for index in range(1, len(hashes)):
        if int(hashes[index] - hashes[kept_against_last_kept[-1]]) >= threshold:
            kept_against_last_kept.append(index)

    kept_against_predecessor = [0]
    for index in range(1, len(hashes)):
        if int(hashes[index] - hashes[index - 1]) >= threshold:
            kept_against_predecessor.append(index)

    assert kept_against_last_kept == [0, 2, 4, 6]
    assert kept_against_predecessor == [0]


def test_abrupt_change_frames_have_exactly_one_cut(abrupt_change_frames: list[Path]):
    distances = media.distances(abrupt_change_frames)
    assert distances[:3] == [0, 0, 0]
    assert distances[3] >= 8 * 3
    assert distances[4:] == [0, 0]


def test_a_drift_builder_that_cannot_drift_refuses_to_build(frames_dir: Path):
    with pytest.raises(ValueError, match="must be below threshold"):
        media.drift_frames(frames_dir, 4, step_bits=8, threshold=8)


def test_as_frames_pairs_paths_with_timestamps(identical_frames: list[Path]):
    frames = media.as_frames(identical_frames)
    assert [f.timestamp for f in frames] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert frames[2].path == identical_frames[2]


def test_the_slide_frame_is_a_real_jpeg_of_the_right_size(slide_image: Path):
    with PILImage.open(slide_image) as image:
        assert image.format == "JPEG"
        assert image.size == (1280, 720)


# --------------------------------------------------------------------------- #
# Audio and video
# --------------------------------------------------------------------------- #


def test_the_tone_is_16k_mono_16_bit(tone_audio: Path):
    # The exact shape `extract_audio` must produce and whisper.cpp expects.
    with wave.open(str(tone_audio), "rb") as handle:
        assert handle.getframerate() == 16_000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getnframes() == 32_000


def test_the_spoken_clip_is_real_speech_at_16k_mono(spoken_audio: Path):
    with wave.open(str(spoken_audio), "rb") as handle:
        assert handle.getframerate() == 16_000
        assert handle.getnchannels() == 1
        seconds = handle.getnframes() / handle.getframerate()
    assert 1.0 < seconds < 15.0


def test_the_spoken_clip_can_be_padded_to_push_a_word_past_the_prompt_window(
    tmp_path: Path,
):
    # M4's second load-bearing assertion needs the proper noun spoken *after*
    # the ~80 second mark, where an un-carried initial prompt has been evicted.
    try:
        path = media.spoken_wav(
            tmp_path, seconds_of_silence_before=90.0, name="late.wav"
        )
    except media.FixtureUnavailable as exc:
        pytest.skip(str(exc))
    with wave.open(str(path), "rb") as handle:
        assert handle.getnframes() / handle.getframerate() > 90.0


def test_the_synthetic_video_has_a_video_and_an_audio_stream(sample_video: Path):
    if shutil.which("ffprobe") is None:
        pytest.skip("needs ffprobe")
    streams = subprocess.run(
        [
            "ffprobe", "-hide_banner", "-loglevel", "error",
            "-show_entries", "stream=codec_type,height",
            "-of", "csv=p=0", str(sample_video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "video" in streams and "audio" in streams
    assert "180" in streams


# --------------------------------------------------------------------------- #
# Captured yt-dlp payloads
# --------------------------------------------------------------------------- #


def test_the_chaptered_payload_has_chapters_with_start_and_end(ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")
    assert payload["_type"] == "video"
    chapters = payload["chapters"]
    assert len(chapters) >= 2
    for chapter in chapters:
        assert {"start_time", "end_time", "title"} <= set(chapter)
    assert chapters[0]["start_time"] == 0


def test_the_chapterless_payload_reports_no_chapters(ytdlp_payload):
    # yt-dlp reports `chapters: null`, not `[]`. `fetch_meta` must turn that
    # into an empty list -- never None -- and this is the common case.
    payload = ytdlp_payload("video_no_chapters")
    assert payload.get("chapters") is None


@pytest.mark.parametrize("name", ["video_with_chapters", "video_no_chapters"])
def test_both_video_payloads_carry_what_video_meta_needs(ytdlp_payload, name: str):
    payload = ytdlp_payload(name)
    for key in (
        "id",
        "title",
        "channel",
        "upload_date",
        "duration",
        "webpage_url",
        "language",
    ):
        assert payload.get(key) is not None, f"{name} is missing {key}"
    assert len(payload["upload_date"]) == 8  # YYYYMMDD


def test_the_chaptered_payload_offers_a_language_mismatch_to_reject(ytdlp_payload):
    # M3 must prefer a caption track matching the audio over one that does not.
    # That test needs a payload where both exist.
    payload = ytdlp_payload("video_with_chapters")
    audio_language = payload["language"].split("-")[0]
    tracks = set(payload["subtitles"])
    assert audio_language in {t.split("-")[0] for t in tracks}
    assert tracks - {t for t in tracks if t.split("-")[0] == audio_language}


def test_the_playlist_payload_is_a_flat_entry_list(ytdlp_payload):
    payload = ytdlp_payload("playlist_flat")
    assert payload["_type"] == "playlist"
    entries = payload["entries"]
    assert len(entries) == 5
    for entry in entries:
        assert entry["id"]
        assert entry["title"]
        assert entry["url"].startswith("https://")


def test_the_pruned_keys_really_are_gone(ytdlp_payload):
    # Documented in tests/fixtures/README.md. Asserted here so a re-capture that
    # forgets to prune shows up as a failing test rather than a 550 KB diff.
    payload = ytdlp_payload("video_no_chapters")
    assert "formats" not in payload
    assert "thumbnails" not in payload
    assert len(payload["automatic_captions"]) <= 10
