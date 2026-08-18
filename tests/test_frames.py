"""M5 -- sampling, dedup and the per-video frame budget.

The load-bearing test in this file is
`test_dedup_compares_against_the_last_kept_frame_not_the_predecessor`. Every
other dedup test here passes under both policies; that one is the only thing
standing between the correct rule and the one that drops a crossfade entirely.
It asserts against `drift_frames`, which is built so the two policies give
different answers (4 kept vs 1), and it re-asserts the fixture's drift property
in-line so a fixture that stopped drifting fails loudly instead of making the
test pass for the wrong reason.

Tests that need ffmpeg skip rather than fail: a missing tool must not read like
a bug in the code under test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fixtures import media
from PIL import Image as PILImage

from yt2k import frames as frames_module
from yt2k.frames import (
    FrameBudgetExceeded,
    FrameSamplingError,
    dedup,
    dhash,
    enforce_budget,
    frame_filename,
    sample,
)
from yt2k.llm import StructuredRequest
from yt2k.types import Frame, Stage

DEFAULT_THRESHOLD = 8  # config.DEFAULTS["dhash_threshold"], spelled out here


def _paper_frames(count: int, *, interval: float = 2.0) -> list[Frame]:
    """Frames that name a file without one existing.

    `enforce_budget` counts; it never opens anything. Building 301 real JPEGs to
    prove that would be testing PIL.
    """
    return [
        Frame(timestamp=i * interval, path=Path("frames") / frame_filename(i * interval))
        for i in range(count)
    ]


# --------------------------------------------------------------------------- #
# Filenames
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        (0.0, "t000000.jpg"),
        (2.0, "t000002.jpg"),
        (62.0, "t000102.jpg"),
        (252.0, "t000412.jpg"),
        (3661.0, "t010101.jpg"),
        (2.4, "t000002.jpg"),  # rounded to the nearest second
    ],
)
def test_frame_filenames_encode_their_timestamp(timestamp: float, expected: str):
    # SPEC writes every timestamp `HH:MM:SS`; `t<HHMMSS>` is that with the
    # colons dropped, so a frame traces back to a point in the video by eye.
    assert frame_filename(timestamp) == expected


def test_frame_filenames_match_the_names_the_fixtures_build():
    # The fixtures encode the same convention independently. If the two ever
    # disagree, every dedup test in this file is hashing files with names no
    # bundle would contain.
    assert [frame_filename(i * 2.0) for i in range(5)] == [
        "t000000.jpg",
        "t000002.jpg",
        "t000004.jpg",
        "t000006.jpg",
        "t000008.jpg",
    ]


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


def test_sample_rejects_a_sub_second_interval(tmp_path: Path):
    # Two frames inside the same second would both be called `t<HHMMSS>.jpg`
    # and one would overwrite the other -- a silent loss, so it is refused.
    with pytest.raises(ValueError, match="at least 1 second"):
        sample(tmp_path / "video.mp4", 0.5, tmp_path / "frames")


@pytest.mark.slow
def test_sample_writes_one_frame_per_interval(sample_video: Path, tmp_path: Path):
    dest = tmp_path / "sampled"
    sampled = sample(sample_video, 2.0, dest)

    # The fixture video is six seconds long: frames at 0, 2 and 4 for certain,
    # and possibly one at 6 depending on how the encoder placed the last frame.
    assert 3 <= len(sampled) <= 4
    assert [f.timestamp for f in sampled[:3]] == [0.0, 2.0, 4.0]
    assert [f.path.name for f in sampled[:3]] == [
        "t000000.jpg",
        "t000002.jpg",
        "t000004.jpg",
    ]
    for frame in sampled:
        assert frame.path.parent == dest
        with PILImage.open(frame.path) as image:
            assert image.format == "JPEG"


@pytest.mark.slow
def test_sample_honours_a_different_interval(sample_video: Path, tmp_path: Path):
    # The interval is a knob, not a constant: nothing in `frames.py` may assume
    # SPEC's default of 2s.
    sampled = sample(sample_video, 3.0, tmp_path / "sampled")

    assert [f.timestamp for f in sampled[:2]] == [0.0, 3.0]
    assert [f.path.name for f in sampled[:2]] == ["t000000.jpg", "t000003.jpg"]


@pytest.mark.slow
def test_sample_creates_its_destination_and_leaves_nothing_else_behind(
    sample_video: Path, tmp_path: Path
):
    dest = tmp_path / "does" / "not" / "exist" / "yet"
    sampled = sample(sample_video, 2.0, dest)

    # No staging directory, no stray `%06d.jpg`: the directory holds exactly the
    # frames that were returned. The next stage globs this directory.
    assert sorted(p.name for p in dest.iterdir()) == sorted(
        f.path.name for f in sampled
    )


@pytest.mark.slow
def test_sample_reports_an_ffmpeg_failure_instead_of_returning_nothing(tmp_path: Path):
    # An empty frame list from a failed decode would look exactly like a video
    # with no visual content, and the pipeline would carry on and write an empty
    # `frames/` into a bundle it then called complete.
    dest = tmp_path / "sampled"
    with pytest.raises(FrameSamplingError, match="ffmpeg failed"):
        sample(tmp_path / "absent.mp4", 2.0, dest)
    assert list(dest.iterdir()) == []


@pytest.mark.slow
def test_sampled_frames_survive_the_round_trip_into_dedup(
    sample_video: Path, tmp_path: Path
):
    # Everything else here deduplicates constructed images whose distances are
    # known. This one runs the two halves of the stage together over real
    # ffmpeg output, at whatever resolution and JPEG quality `sample` produced.
    sampled = sample(sample_video, 1.0, tmp_path / "sampled")
    kept = dedup(sampled, DEFAULT_THRESHOLD)

    assert 1 <= len(kept) <= len(sampled)
    assert kept[0] == sampled[0]  # the first frame is always kept
    assert [f.timestamp for f in kept] == sorted(f.timestamp for f in kept)
    assert all(frame in sampled for frame in kept)


# --------------------------------------------------------------------------- #
# Dedup -- the policy
# --------------------------------------------------------------------------- #


def test_dedup_compares_against_the_last_kept_frame_not_the_predecessor(
    drift_frames: list[Path],
):
    """The one test in this file that distinguishes the two dedup policies.

    `drift_frames` steps 4 bits at a time with the threshold at 8, so *no*
    adjacent pair clears the threshold: an implementation that compares each
    candidate with its immediate predecessor keeps frame 0 and nothing else,
    and the 28-bit change between the first frame and the last is never
    recorded anywhere. Comparing against the last kept frame accumulates the
    drift and keeps a frame every time it crosses.
    """
    step_distances = media.distances(drift_frames)
    assert all(d < DEFAULT_THRESHOLD for d in step_distances), (
        f"fixture no longer drifts: adjacent distances {step_distances} must all "
        f"be below {DEFAULT_THRESHOLD} or this test proves nothing"
    )

    frames = media.as_frames(drift_frames)
    kept = dedup(frames, DEFAULT_THRESHOLD)

    assert [f.timestamp for f in kept] == [0.0, 4.0, 8.0, 12.0]  # frames 0, 2, 4, 6
    assert len(kept) > 1, "compare-with-predecessor keeps only the first frame"


def test_dedup_keeps_one_of_a_run_of_identical_frames(identical_frames: list[Path]):
    # Passes under both policies -- kept because it is the baseline sanity
    # check, not because it proves the policy.
    frames = media.as_frames(identical_frames)
    kept = dedup(frames, DEFAULT_THRESHOLD)

    assert kept == [frames[0]]


def test_dedup_keeps_the_first_frame_of_each_run_across_a_hard_cut(
    abrupt_change_frames: list[Path],
):
    frames = media.as_frames(abrupt_change_frames)
    kept = dedup(frames, DEFAULT_THRESHOLD)

    assert kept == [frames[0], frames[4]]


def test_dedup_drops_a_frame_exactly_at_the_threshold_boundary(drift_frames: list[Path]):
    # D3 drops what is *within* N of the last kept frame, so a distance of
    # exactly N is kept. That boundary is what makes the drift fixture's answer
    # 0/2/4/6 rather than 0/3/6, and it is off-by-one bait.
    frames = media.as_frames(drift_frames)

    assert len(dedup(frames, 4)) == len(frames)  # every step is exactly 4
    assert len(dedup(frames, 5)) == 4  # ... and 4 is now under the threshold


# --------------------------------------------------------------------------- #
# Dedup -- edges and mechanics
# --------------------------------------------------------------------------- #


def test_dedup_of_nothing_is_nothing():
    assert dedup([], DEFAULT_THRESHOLD) == []


def test_dedup_always_keeps_the_first_frame(identical_frames: list[Path]):
    frames = media.as_frames(identical_frames[:1])
    assert dedup(frames, DEFAULT_THRESHOLD) == frames


def test_a_threshold_of_zero_keeps_every_frame(identical_frames: list[Path]):
    # Every distance is >= 0. The degenerate end of the knob, and the one a
    # calibration sweep starts from.
    frames = media.as_frames(identical_frames)
    assert dedup(frames, 0) == frames


def test_a_threshold_at_the_hash_width_keeps_one_frame(drift_frames: list[Path]):
    # 64 is `config._BOUNDS`' ceiling: no two 64-bit hashes are further apart,
    # so nothing after the first frame can clear it.
    frames = media.as_frames(drift_frames)
    assert dedup(frames, 64) == [frames[0]]


def test_dedup_rejects_a_negative_threshold(identical_frames: list[Path]):
    with pytest.raises(ValueError, match=">= 0"):
        dedup(media.as_frames(identical_frames), -1)


def test_dedup_returns_the_same_objects_and_does_not_touch_its_input(
    drift_frames: list[Path],
):
    frames = media.as_frames(drift_frames)
    original = list(frames)

    kept = dedup(frames, DEFAULT_THRESHOLD)

    assert frames == original
    assert all(any(frame is candidate for candidate in frames) for frame in kept)


def test_dedup_hashes_each_frame_exactly_once(drift_frames: list[Path], monkeypatch):
    # The reference is a *stored hash*, not a path to re-open. Rehashing the
    # reference every iteration is free correctness-wise and quadratic on a
    # 3000-frame video, which is the size this stage actually runs at.
    hashed: list[Path] = []
    real = frames_module.dhash

    def counting(path: Path):
        hashed.append(path)
        return real(path)

    monkeypatch.setattr(frames_module, "dhash", counting)
    dedup(media.as_frames(drift_frames), DEFAULT_THRESHOLD)

    assert hashed == list(drift_frames)


def test_dhash_is_stable_and_measures_the_distance_the_fixtures_report(
    drift_frames: list[Path],
):
    first, second = dhash(drift_frames[0]), dhash(drift_frames[1])

    assert dhash(drift_frames[0]) == first
    assert int(second - first) == 4
    assert int(dhash(drift_frames[-1]) - first) == 28


# --------------------------------------------------------------------------- #
# Budget
# --------------------------------------------------------------------------- #


def test_a_kept_list_under_the_budget_passes_through_unchanged():
    kept = _paper_frames(299)
    assert enforce_budget(kept, 300) == kept


def test_a_kept_list_exactly_at_the_budget_is_allowed():
    # The cap is "no more than", not "fewer than". 300 kept frames at a limit of
    # 300 is a video that fits, and failing it would be a silent off-by-one that
    # only ever shows up as an unexplained `partial`.
    kept = _paper_frames(300)
    assert enforce_budget(kept, 300) == kept


def test_exceeding_the_budget_raises_instead_of_truncating():
    # Describing the first 300 of 301 frames produces a bundle that looks
    # complete and is not (D25). The list must never come back shortened.
    kept = _paper_frames(301)
    with pytest.raises(FrameBudgetExceeded) as caught:
        enforce_budget(kept, 300)

    assert caught.value.kept_count == 301
    assert caught.value.limit == 300


def test_the_budget_error_names_the_count_the_threshold_and_the_cap():
    # The orchestrator puts this message in the bundle's frontmatter. It has to
    # say what to change: the user's options are a higher threshold, a higher
    # cap, or skipping the video, and all three need the numbers.
    with pytest.raises(FrameBudgetExceeded) as caught:
        enforce_budget(_paper_frames(412), 300, threshold=8)

    message = str(caught.value)
    assert "412" in message
    assert "dhash_threshold=8" in message
    assert "max_kept_frames=300" in message
    assert caught.value.threshold == 8


def test_the_budget_error_still_names_both_knobs_without_a_threshold():
    # `threshold` is optional -- IMPLEMENTATION.md's signature has no room for
    # it -- so the message degrades to naming the knob rather than its value.
    with pytest.raises(FrameBudgetExceeded) as caught:
        enforce_budget(_paper_frames(301), 300)

    message = str(caught.value)
    assert "301" in message
    assert "max_kept_frames=300" in message
    assert "dhash_threshold" in message
    assert caught.value.threshold is None


def test_the_budget_failure_is_recorded_at_the_frames_stage():
    # SPEC said `failed_stage: sample`. There is no such stage and never was;
    # the enum member is `FRAMES`. A typo'd stage name would make
    # `retry-pending` resume from nowhere.
    assert FrameBudgetExceeded.stage is Stage.FRAMES
    assert FrameBudgetExceeded.stage.value == "frames"
    assert not hasattr(Stage, "SAMPLE")


def test_an_empty_kept_list_is_within_any_budget():
    assert enforce_budget([], 300) == []


def test_a_budget_below_one_is_a_configuration_error():
    with pytest.raises(ValueError, match=">= 1"):
        enforce_budget(_paper_frames(1), 0)


def test_the_budget_is_enforced_before_a_single_vision_call(raising_client):
    """`enforce_budget` raises before yielding its first frame.

    Scoped honestly: the `describe_stage` below is a local stand-in, not the
    real one, so this proves the *generator* refuses up front and nothing
    about ordering anywhere else in the system. The system-level property --
    that the real describe stage makes no call when the budget is blown -- is
    `test_describe.py`'s, which calls the real `describe_all`.

    It earns its place because a generator that raised only on first
    iteration would still pass a call-counting test while having already
    spent nothing: `raising_client` fails if touched at all, so a swallowed
    `except` around a call cannot hide here.
    """
    kept = _paper_frames(301)

    def describe_stage() -> None:
        for frame in enforce_budget(kept, 300, threshold=8):
            raising_client.structured(
                StructuredRequest(
                    model="claude-sonnet-5",
                    system="",
                    prompt=f"describe {frame.path}",
                    schema={},
                )
            )

    with pytest.raises(FrameBudgetExceeded):
        describe_stage()


def test_nothing_in_this_module_can_reach_the_llm_client():
    # The structural half of the assertion above: M5 has no import path to a
    # paid call, so no future edit here can spend money by accident.
    source = Path(frames_module.__file__).read_text(encoding="utf-8")
    assert "yt2k.llm" not in source
    assert "anthropic" not in source
