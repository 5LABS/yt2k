"""Tests for the shared types.

Most of these assert on a *decision* rather than on behaviour: that
`BundleStatus` has no third member, that the semantic/recorded split matches
SPEC exactly, that `RunReport` derives its counts. Those are the properties five
other modules are about to build on, and each of them fails silently if it
regresses.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from yt2k.types import (
    BundleStatus,
    Chapter,
    Frame,
    FrameType,
    IngestResult,
    PendingEntry,
    Provenance,
    RunReport,
    Segment,
    Stage,
    Transcript,
    VideoMeta,
    VideoRef,
)

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


def test_stage_values_are_the_names_failed_stage_stores():
    assert [s.value for s in Stage] == [
        "resolve",
        "metadata",
        "captions",
        "media",
        "transcribe",
        "frames",
        "describe",
        "notes",
        "finalize",
    ]


def test_stage_is_a_str_enum_so_it_serialises_as_its_name():
    assert Stage.DESCRIBE == "describe"
    assert f"{Stage.DESCRIBE}" == "describe"


def test_bundle_status_has_no_member_for_absent():
    # The deliberate omission. `read_status` returns `BundleStatus | None`, so a
    # missing bundle cannot be confused with a recorded state. A third member
    # here would let `status: absent` be written into a frontmatter file.
    assert {s.value for s in BundleStatus} == {"complete", "partial"}


def test_frame_type_matches_the_enum_in_the_frame_prompt_schema():
    assert [t.value for t in FrameType] == [
        "slide",
        "code",
        "diagram",
        "ui",
        "talking_head",
        "other",
    ]


# --------------------------------------------------------------------------- #
# Frozen-ness
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "instance,field_name,value",
    [
        (VideoRef("a", "b", "c", "d"), "video_id", "z"),
        (Chapter(0, 10, "Intro"), "start", 5),
        (Segment(0.0, 1.0, "hi"), "text", "bye"),
        (Frame(1.0, Path("f.jpg")), "timestamp", 2.0),
    ],
)
def test_shared_types_are_frozen(instance, field_name, value):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field_name, value)


def test_video_meta_carries_an_empty_chapter_list_not_none(video_ref: VideoRef):
    meta = VideoMeta(
        ref=video_ref,
        upload_date=date(2026, 1, 1),
        duration_seconds=10,
        language="en",
        chapters=[],
    )
    assert meta.chapters == []


# --------------------------------------------------------------------------- #
# Provenance: the D21 split
# --------------------------------------------------------------------------- #


def test_semantic_and_recorded_partition_every_provenance_field():
    names = Provenance.field_names()
    assert names >= Provenance.SEMANTIC_FIELDS
    assert names >= Provenance.RECORDED_FIELDS
    assert not (Provenance.SEMANTIC_FIELDS & Provenance.RECORDED_FIELDS)
    # Every field is classified. A new provenance field that is neither
    # semantic nor recorded would silently never mark anything stale.
    assert names == Provenance.SEMANTIC_FIELDS | Provenance.RECORDED_FIELDS


def test_the_split_is_the_one_spec_documents():
    assert {
        "whisper_model",
        "vocabulary_token_budget",
        "description_model",
        "notes_model",
        "interpret_frames",
        "description_effort",
        "notes_effort",
        "dhash_threshold",
        "sample_interval_seconds",
        "max_kept_frames",
        "max_video_height",
        "transcript_window_seconds",
        "prompt_versions",
    } == Provenance.SEMANTIC_FIELDS
    # SPEC's deliberate judgment calls, both of them the surprising direction.
    assert "whisper_binary_version" in Provenance.RECORDED_FIELDS
    assert "frame_concurrency" in Provenance.RECORDED_FIELDS
    assert "tool_version" in Provenance.RECORDED_FIELDS


def test_identical_provenance_is_not_stale(provenance: Provenance):
    assert provenance.semantic_differences(provenance) == frozenset()


@pytest.mark.parametrize("field_name", sorted(Provenance.RECORDED_FIELDS))
def test_recorded_only_fields_never_mark_a_bundle_stale(
    provenance: Provenance, field_name: str
):
    current = getattr(provenance, field_name)
    changed = dataclasses.replace(
        provenance,
        **{field_name: current + 1 if isinstance(current, int) else current + "-x"},
    )
    assert provenance.semantic_differences(changed) == frozenset()


@pytest.mark.parametrize(
    "field_name", sorted(Provenance.SEMANTIC_FIELDS - {"prompt_versions"})
)
def test_every_semantic_field_marks_a_bundle_stale(
    provenance: Provenance, field_name: str
):
    current = getattr(provenance, field_name)
    changed = dataclasses.replace(
        provenance,
        **{field_name: current + 1 if isinstance(current, int) else current + "-x"},
    )
    assert provenance.semantic_differences(changed) == {field_name}


def test_a_changed_prompt_version_marks_a_bundle_stale(provenance: Provenance):
    changed = dataclasses.replace(
        provenance, prompt_versions={**provenance.prompt_versions, "frame": "frame/2"}
    )
    assert provenance.semantic_differences(changed) == {"prompt_versions.frame"}


def test_an_added_or_removed_prompt_version_marks_a_bundle_stale(
    provenance: Provenance,
):
    # "every entry in prompt_versions" (D21) has to mean entries that appear and
    # entries that vanish, not just entries whose value changed. A new prompt in
    # the pipeline changes the output as surely as a rewritten one does.
    added = dataclasses.replace(
        provenance,
        prompt_versions={**provenance.prompt_versions, "segmentation": "segmentation/1"},
    )
    assert provenance.semantic_differences(added) == {"prompt_versions.segmentation"}

    without_tldr = dict(provenance.prompt_versions)
    del without_tldr["tldr"]
    removed = dataclasses.replace(provenance, prompt_versions=without_tldr)
    assert provenance.semantic_differences(removed) == {"prompt_versions.tldr"}


# --------------------------------------------------------------------------- #
# Provenance: the YAML shape
# --------------------------------------------------------------------------- #


def test_yaml_keys_are_exactly_the_ones_spec_writes(provenance: Provenance):
    # SPEC's frontmatter block, transcribed. Two of these differ from the Python
    # field names, which is the whole reason `YAML_NAMES` exists -- and the
    # reason a bundle written with the Python names would be unreadable by
    # anything following the spec.
    assert set(provenance.to_yaml_dict()) == {
        "tool_version",
        "whisper_model",
        "whisper_binary_version",
        "vocabulary_token_budget",
        "description_model",
        "notes_model",
        "interpret_frames",
        "description_effort",
        "notes_effort",
        "dhash_threshold",
        "sample_interval_seconds",
        "transcript_window_seconds",
        "media_max_height",
        "max_kept_frames",
        "max_concurrent_calls",
        "prompt_versions",
    }


def test_provenance_round_trips_through_its_yaml_shape(provenance: Provenance):
    assert Provenance.from_yaml_dict(provenance.to_yaml_dict()) == provenance


def test_the_two_renamed_fields_carry_their_values_across(provenance: Provenance):
    rendered = provenance.to_yaml_dict()
    assert rendered["media_max_height"] == provenance.max_video_height
    assert rendered["max_concurrent_calls"] == provenance.frame_concurrency


def test_from_yaml_dict_names_the_missing_key(provenance: Provenance):
    rendered = provenance.to_yaml_dict()
    del rendered["dhash_threshold"]
    with pytest.raises(ValueError, match="dhash_threshold"):
        Provenance.from_yaml_dict(rendered)


def test_to_yaml_dict_copies_prompt_versions(provenance: Provenance):
    rendered = provenance.to_yaml_dict()
    rendered["prompt_versions"]["frame"] = "mutated"
    assert provenance.prompt_versions["frame"] != "mutated"


# --------------------------------------------------------------------------- #
# RunReport
# --------------------------------------------------------------------------- #


def _result(video_id: str, *, status, skipped=False, failed_stage=None) -> IngestResult:
    return IngestResult(
        ref=VideoRef(video_id, f"https://x/{video_id}", "T", "C"),
        bundle=Path(f"/lib/c/{video_id}"),
        status=status,
        failed_stage=failed_stage,
        error=None if failed_stage is None else "boom",
        skipped=skipped,
    )


@pytest.fixture
def run_report() -> RunReport:
    return RunReport(
        results=[
            _result("ok1", status=BundleStatus.COMPLETE),
            _result("ok2", status=BundleStatus.COMPLETE),
            _result("skip", status=None, skipped=True),
            _result("part", status=BundleStatus.PARTIAL, failed_stage=Stage.DESCRIBE),
            # Died before any bundle status was written: not skipped, no status.
            _result("early", status=None),
        ],
        started_at=datetime(2026, 8, 17, 14, 0, tzinfo=UTC),
        finished_at=datetime(2026, 8, 17, 14, 30, tzinfo=UTC),
    )


def test_run_report_derives_its_counts(run_report: RunReport):
    assert run_report.total == 5
    assert [r.ref.video_id for r in run_report.succeeded] == ["ok1", "ok2"]
    assert [r.ref.video_id for r in run_report.skipped] == ["skip"]
    assert [r.ref.video_id for r in run_report.failed] == ["part", "early"]
    assert [r.ref.video_id for r in run_report.partial] == ["part"]


def test_every_result_is_counted_exactly_once(run_report: RunReport):
    # The property that makes these safe to print in a summary line. A video
    # that fell through every bucket would simply not be reported.
    assert (
        len(run_report.succeeded) + len(run_report.failed) + len(run_report.skipped)
        == run_report.total
    )


def test_run_report_stores_no_counts():
    # "Counts are derived from `results`, never stored." Two places to update is
    # one place to forget.
    stored = {f.name for f in dataclasses.fields(RunReport)}
    assert stored == {"results", "started_at", "finished_at"}


def test_run_report_duration(run_report: RunReport):
    assert run_report.duration == timedelta(minutes=30)


# --------------------------------------------------------------------------- #
# The rest
# --------------------------------------------------------------------------- #


def test_a_freshly_queued_pending_entry_has_no_failure(video_ref: VideoRef):
    # The shape `open_queue` writes, and -- because the queue is written
    # up-front -- also the shape a hard kill leaves behind.
    entry = PendingEntry(
        ref=video_ref,
        bundle_path=Path("some-channel/some-video"),
        failed_stage=None,
        error=None,
        attempts=0,
        last_attempt_at=None,
    )
    assert entry.failed_stage is None
    assert entry.attempts == 0


def test_ingest_result_status_is_none_when_skipped():
    result = _result("x", status=None, skipped=True)
    assert result.skipped and result.status is None


def test_frontmatter_nests_video_meta_rather_than_copying_it(frontmatter, video_meta):
    # One source of truth for title/video_id/url/channel. Flattening happens on
    # write, in bundle.py.
    assert frontmatter.meta is video_meta
    assert frontmatter.meta.ref.video_id == video_meta.ref.video_id


def test_transcript_holds_ordered_segments(transcript: Transcript):
    starts = [s.start for s in transcript.segments]
    assert starts == sorted(starts)
