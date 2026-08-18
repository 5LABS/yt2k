"""M1: `.state/index.json` and `.state/pending.json`.

Both files are derived, so every test here is really one of two questions: does
losing this file cost anything more than a directory scan, and can a crash at the
wrong moment cost work that was already paid for?
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_bundle import make_bundle

from yt2k.bundle import TRANSCRIPT_NAME, bundle_path, render_frontmatter
from yt2k.state import (
    clear_entry,
    index_path,
    load_pending,
    open_queue,
    pending_path,
    rebuild_index,
    record_bundle,
    record_failure,
    resolve_bundle,
)
from yt2k.types import BundleStatus, Frontmatter, PendingEntry, Stage, VideoRef

VIDEO_IDS = ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc", "ddddddddddd", "eeeeeeeeeee"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def ref_for(index: int) -> VideoRef:
    video_id = VIDEO_IDS[index]
    return VideoRef(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=f"Episode {index + 1}",
        channel="Some Channel",
    )


def work_list(root: Path, count: int = 5) -> list[tuple[VideoRef, Path]]:
    """A resolved run's work list, exactly as the orchestrator would build it."""
    work = []
    for index in range(count):
        reference = ref_for(index)
        work.append(
            (
                reference,
                bundle_path(root, reference.channel, reference.title, reference.video_id),
            )
        )
    return work


def complete_bundle(root: Path, frontmatter: Frontmatter, reference: VideoRef) -> Path:
    meta = replace(frontmatter.meta, ref=reference)
    return make_bundle(root, replace(frontmatter, meta=meta))


def queued_ids(root: Path) -> list[str]:
    return [entry.ref.video_id for entry in load_pending(root)]


def raw_pending(root: Path) -> dict:
    return json.loads(pending_path(root).read_text())


# --------------------------------------------------------------------------- #
# index.json
# --------------------------------------------------------------------------- #


class TestIndex:
    def test_record_then_resolve(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        record_bundle(library_root, VIDEO_IDS[0], bundle)
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == bundle

    def test_paths_are_stored_relative_to_the_library_root(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """SPEC's shape, and the property that lets a library be moved."""
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        record_bundle(library_root, VIDEO_IDS[0], bundle)
        stored = json.loads(index_path(library_root).read_text())
        assert stored == {VIDEO_IDS[0]: bundle.relative_to(library_root).as_posix()}
        assert not stored[VIDEO_IDS[0]].startswith("/")

    def test_unknown_video(self, library_root: Path) -> None:
        assert resolve_bundle(library_root, "nope") is None

    def test_missing_index_falls_back_to_a_scan(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        assert not index_path(library_root).exists()
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == bundle

    @pytest.mark.parametrize(
        "corruption",
        ['{"aaaaaaaaaaa": "some-cha', "", "[]", "null", "not json at all", '{"a": 3}'],
    )
    def test_a_corrupt_index_does_not_raise_and_still_answers(
        self, library_root: Path, frontmatter: Frontmatter, corruption: str
    ) -> None:
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        index_path(library_root).parent.mkdir(parents=True, exist_ok=True)
        index_path(library_root).write_text(corruption)
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == bundle
        assert resolve_bundle(library_root, "absent-video") is None

    def test_an_entry_pointing_at_a_vanished_directory(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        record_bundle(library_root, VIDEO_IDS[0], library_root / "gone" / "away")
        assert resolve_bundle(library_root, VIDEO_IDS[0]) is None

    def test_an_entry_pointing_at_the_wrong_video(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A stale entry must not make one video answer for another. Both are
        complete, so only the recorded `video_id` can tell them apart."""
        first = complete_bundle(library_root, frontmatter, ref_for(0))
        second = complete_bundle(library_root, frontmatter, ref_for(1))
        record_bundle(library_root, VIDEO_IDS[0], second)
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == first
        assert resolve_bundle(library_root, VIDEO_IDS[1]) == second

    def test_a_moved_bundle_is_found_by_the_scan(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        record_bundle(library_root, VIDEO_IDS[0], bundle)
        moved = library_root / "renamed-channel" / bundle.name
        moved.parent.mkdir()
        bundle.rename(moved)
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == moved

    def test_rebuild_from_frontmatter(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        expected = {
            VIDEO_IDS[index]: complete_bundle(library_root, frontmatter, ref_for(index))
            for index in range(3)
        }
        assert rebuild_index(library_root) == expected
        assert json.loads(index_path(library_root).read_text()) == {
            video_id: path.relative_to(library_root).as_posix()
            for video_id, path in expected.items()
        }

    def test_rebuild_excludes_partials(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A partial in the index is a video the guard would skip (D14)."""
        done = complete_bundle(library_root, frontmatter, ref_for(0))
        partial_meta = replace(frontmatter.meta, ref=ref_for(1))
        make_bundle(
            library_root,
            replace(
                frontmatter,
                meta=partial_meta,
                status=BundleStatus.PARTIAL,
                failed_stage=Stage.DESCRIBE,
            ),
        )
        assert rebuild_index(library_root) == {VIDEO_IDS[0]: done}

    def test_one_unreadable_bundle_does_not_abort_the_rebuild(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        good = complete_bundle(library_root, frontmatter, ref_for(0))
        broken = library_root / "some-channel" / "broken-bbbbbbbbbbb"
        broken.mkdir(parents=True)
        (broken / TRANSCRIPT_NAME).write_text("---\nstatus: complete\n---\ntruncated\n")
        alsobroken = library_root / "some-channel" / "worse-ccccccccccc"
        alsobroken.mkdir(parents=True)
        (alsobroken / TRANSCRIPT_NAME).write_bytes(b"\xff\xfe not text")
        assert rebuild_index(library_root) == {VIDEO_IDS[0]: good}

    def test_the_scan_ignores_dot_directories(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """`.state/` is not a bundle, and neither is anything else hidden."""
        hidden_root = library_root / ".backup"
        hidden_root.mkdir()
        complete_bundle(hidden_root, frontmatter, ref_for(0))
        assert rebuild_index(library_root) == {}

    def test_rebuild_on_an_empty_library(self, library_root: Path) -> None:
        assert rebuild_index(library_root) == {}
        assert json.loads(index_path(library_root).read_text()) == {}

    def test_rebuild_on_a_library_that_does_not_exist(self, tmp_path: Path) -> None:
        assert rebuild_index(tmp_path / "absent") == {}

    def test_recording_heals_rather_than_replaces_a_corrupt_index(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Rewriting a corrupt index with one entry would cost every other bundle
        its entry, and the only symptom is a slow re-ingest much later."""
        first = complete_bundle(library_root, frontmatter, ref_for(0))
        second = complete_bundle(library_root, frontmatter, ref_for(1))
        index_path(library_root).parent.mkdir(parents=True, exist_ok=True)
        index_path(library_root).write_text("{ truncated")
        record_bundle(library_root, VIDEO_IDS[1], second)
        stored = json.loads(index_path(library_root).read_text())
        assert set(stored) == {VIDEO_IDS[0], VIDEO_IDS[1]}
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == first

    def test_recording_keeps_existing_entries(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        first = complete_bundle(library_root, frontmatter, ref_for(0))
        second = complete_bundle(library_root, frontmatter, ref_for(1))
        record_bundle(library_root, VIDEO_IDS[0], first)
        record_bundle(library_root, VIDEO_IDS[1], second)
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == first
        assert resolve_bundle(library_root, VIDEO_IDS[1]) == second

    def test_a_malformed_row_sends_the_lookup_to_the_scan(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A damaged file is not half-trusted: the rows that parse are not used
        to answer "not processed" for the video whose row was the broken one."""
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        index_path(library_root).parent.mkdir(parents=True, exist_ok=True)
        index_path(library_root).write_text(
            json.dumps(
                {
                    VIDEO_IDS[0]: bundle.relative_to(library_root).as_posix(),
                    VIDEO_IDS[1]: None,
                    "": "empty-key",
                }
            )
        )
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == bundle


# --------------------------------------------------------------------------- #
# pending.json — the work queue
# --------------------------------------------------------------------------- #


class TestQueue:
    def test_open_queue_writes_every_video_up_front(self, library_root: Path) -> None:
        work = work_list(library_root)
        open_queue(library_root, work)
        entries = load_pending(library_root)
        assert [entry.ref.video_id for entry in entries] == VIDEO_IDS
        for entry, (reference, bundle) in zip(entries, work, strict=True):
            assert entry.ref == reference
            assert entry.bundle_path == bundle
            assert entry.failed_stage is None
            assert entry.error is None
            assert entry.attempts == 0
            assert entry.last_attempt_at is None

    def test_crash_during_video_two_leaves_four_resumable_entries(
        self, library_root: Path
    ) -> None:
        """The assertion that fails if entries are written lazily. Video two died
        with no exception and no recorded failure — a SIGKILL, a dead battery —
        so nothing but the up-front write knows it was ever started."""
        open_queue(library_root, work_list(library_root))
        clear_entry(library_root, VIDEO_IDS[0])  # video one completed
        # ... and here the process is killed, halfway through video two.

        entries = load_pending(library_root)
        assert [entry.ref.video_id for entry in entries] == VIDEO_IDS[1:]
        interrupted = entries[0]
        assert interrupted.failed_stage is None
        assert interrupted.error is None
        assert interrupted.attempts == 0
        assert interrupted.ref == ref_for(1)
        assert interrupted.bundle_path == work_list(library_root)[1][1]

    def test_the_queue_is_on_disk_before_any_video_is_cleared(
        self, library_root: Path
    ) -> None:
        open_queue(library_root, work_list(library_root))
        assert len(raw_pending(library_root)["entries"]) == 5

    def test_entries_are_removed_only_on_completion(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root))
        for index in (0, 2, 4):
            clear_entry(library_root, VIDEO_IDS[index])
        assert queued_ids(library_root) == [VIDEO_IDS[1], VIDEO_IDS[3]]

    def test_clear_entry_is_a_no_op_for_an_unknown_video(
        self, library_root: Path
    ) -> None:
        open_queue(library_root, work_list(library_root, 2))
        clear_entry(library_root, "never-queued")
        assert queued_ids(library_root) == VIDEO_IDS[:2]

    def test_clear_entry_without_a_queue_does_nothing(self, library_root: Path) -> None:
        clear_entry(library_root, VIDEO_IDS[0])
        assert not pending_path(library_root).exists()

    def test_open_queue_preserves_a_recorded_failure(self, library_root: Path) -> None:
        """Re-running a playlist must not reset what is known about a video that
        already failed, and must not drop work left over from another run."""
        open_queue(library_root, work_list(library_root, 2))
        record_failure(
            library_root, ref_for(1), library_root / "b", Stage.DESCRIBE, "429"
        )
        open_queue(library_root, work_list(library_root, 5))

        entries = {entry.ref.video_id: entry for entry in load_pending(library_root)}
        assert set(entries) == set(VIDEO_IDS)
        assert entries[VIDEO_IDS[1]].failed_stage is Stage.DESCRIBE
        assert entries[VIDEO_IDS[1]].attempts == 1
        assert entries[VIDEO_IDS[1]].error == "429"
        assert entries[VIDEO_IDS[4]].attempts == 0

    def test_open_queue_does_not_duplicate_entries(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root, 3))
        open_queue(library_root, work_list(library_root, 3))
        assert queued_ids(library_root) == VIDEO_IDS[:3]

    def test_record_failure(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root, 2))
        before = datetime.now(UTC)
        record_failure(
            library_root,
            ref_for(0),
            library_root / "chan" / "vid",
            Stage.NOTES,
            "429 rate_limit_error",
        )
        entry = load_pending(library_root)[0]
        assert entry.failed_stage is Stage.NOTES
        assert entry.error == "429 rate_limit_error"
        assert entry.attempts == 1
        assert entry.last_attempt_at is not None
        assert entry.last_attempt_at.tzinfo is not None
        assert entry.last_attempt_at >= before.replace(microsecond=0)

    def test_record_failure_counts_attempts(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root, 1))
        for _ in range(2):
            record_failure(
                library_root, ref_for(0), library_root / "b", Stage.TRANSCRIBE, "boom"
            )
        assert load_pending(library_root)[0].attempts == 2

    def test_record_failure_for_an_unqueued_video_still_records(
        self, library_root: Path
    ) -> None:
        record_failure(library_root, ref_for(0), library_root / "b", Stage.MEDIA, "boom")
        entry = load_pending(library_root)[0]
        assert entry.ref == ref_for(0)
        assert entry.attempts == 1

    def test_record_failure_touches_only_its_own_entry(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root, 3))
        record_failure(library_root, ref_for(1), library_root / "b", Stage.FRAMES, "x")
        entries = load_pending(library_root)
        assert [entry.ref.video_id for entry in entries] == VIDEO_IDS[:3]
        assert [entry.attempts for entry in entries] == [0, 1, 0]


class TestQueueSerialisation:
    def test_round_trip(self, library_root: Path) -> None:
        entry = PendingEntry(
            ref=ref_for(0),
            bundle_path=library_root / "some-channel" / "episode-1-aaaaaaaaaaa",
            failed_stage=Stage.DESCRIBE,
            error="429 rate_limit_error",
            attempts=2,
            last_attempt_at=datetime(2026, 8, 17, 14, 22, 5, tzinfo=UTC),
        )
        open_queue(library_root, [(entry.ref, entry.bundle_path)])
        record_failure(
            library_root, entry.ref, entry.bundle_path, Stage.DESCRIBE, entry.error
        )
        record_failure(
            library_root, entry.ref, entry.bundle_path, Stage.DESCRIBE, entry.error
        )
        loaded = load_pending(library_root)[0]
        assert replace(loaded, last_attempt_at=entry.last_attempt_at) == entry

    def test_the_ref_survives_a_reload(self, library_root: Path) -> None:
        """`retry-pending` needs a whole `VideoRef`. SPEC's example row carries
        only `video_id` and `url`; title and channel are written too, because
        without them the entry cannot be turned back into work."""
        open_queue(library_root, work_list(library_root, 1))
        assert load_pending(library_root)[0].ref == ref_for(0)
        row = raw_pending(library_root)["entries"][0]
        assert row["title"] == "Episode 1"
        assert row["channel"] == "Some Channel"

    def test_specs_row_shape(self, library_root: Path) -> None:
        open_queue(library_root, work_list(library_root, 1))
        row = raw_pending(library_root)["entries"][0]
        assert set(row) == {
            "video_id",
            "url",
            "title",
            "channel",
            "bundle_path",
            "failed_stage",
            "error",
            "attempts",
            "last_attempt_at",
        }
        assert row["failed_stage"] is None
        assert row["last_attempt_at"] is None
        assert not row["bundle_path"].startswith("/")

    def test_bundle_paths_are_relative_on_disk_and_absolute_in_memory(
        self, library_root: Path
    ) -> None:
        work = work_list(library_root, 1)
        open_queue(library_root, work)
        row = raw_pending(library_root)["entries"][0]
        assert row["bundle_path"] == work[0][1].relative_to(library_root).as_posix()
        assert load_pending(library_root)[0].bundle_path == work[0][1]

    def test_a_row_written_to_specs_letter_still_loads(self, library_root: Path) -> None:
        pending_path(library_root).parent.mkdir(parents=True, exist_ok=True)
        pending_path(library_root).write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "video_id": "dQw4w9WgXcQ",
                            "url": "https://...",
                            "bundle_path": "some-channel/some-video/",
                            "failed_stage": "describe",
                            "error": "429 rate_limit_error",
                            "attempts": 2,
                            "last_attempt_at": "2026-08-17T14:22:05Z",
                        }
                    ]
                }
            )
        )
        entry = load_pending(library_root)[0]
        assert entry.ref.video_id == "dQw4w9WgXcQ"
        assert entry.ref.title == ""
        assert entry.failed_stage is Stage.DESCRIBE
        assert entry.bundle_path == library_root / "some-channel" / "some-video"
        assert entry.last_attempt_at == datetime(2026, 8, 17, 14, 22, 5, tzinfo=UTC)

    def test_missing_queue_is_empty(self, library_root: Path) -> None:
        assert load_pending(library_root) == []

    @pytest.mark.parametrize(
        "corruption", ["", "{ truncated", "[]", "null", '{"entries": {}}']
    )
    def test_an_unreadable_queue_does_not_raise(
        self, library_root: Path, corruption: str
    ) -> None:
        pending_path(library_root).parent.mkdir(parents=True, exist_ok=True)
        pending_path(library_root).write_text(corruption)
        assert load_pending(library_root) == []

    def test_one_malformed_row_does_not_discard_the_queue(
        self, library_root: Path
    ) -> None:
        open_queue(library_root, work_list(library_root, 2))
        raw = raw_pending(library_root)
        raw["entries"].insert(0, {"url": "https://...", "no": "video_id"})
        raw["entries"].append({"video_id": "x", "url": "u", "bundle_path": "b",
                               "failed_stage": "no-such-stage"})
        pending_path(library_root).write_text(json.dumps(raw))
        assert queued_ids(library_root) == VIDEO_IDS[:2]


# --------------------------------------------------------------------------- #
# Crash safety
# --------------------------------------------------------------------------- #


class TestAtomicity:
    @pytest.fixture
    def failing_replace(self, monkeypatch):
        def refuse(source, destination):
            raise OSError("simulated crash during rename")

        return lambda: monkeypatch.setattr(os, "replace", refuse)

    def test_a_crash_mid_write_leaves_the_queue_intact(
        self, library_root: Path, failing_replace, monkeypatch
    ) -> None:
        open_queue(library_root, work_list(library_root))
        clear_entry(library_root, VIDEO_IDS[0])
        before = pending_path(library_root).read_text()

        failing_replace()
        with pytest.raises(OSError, match="simulated"):
            clear_entry(library_root, VIDEO_IDS[1])
        monkeypatch.undo()

        assert pending_path(library_root).read_text() == before
        assert queued_ids(library_root) == VIDEO_IDS[1:]

    def test_a_crash_mid_write_leaves_the_index_intact(
        self, library_root: Path, frontmatter: Frontmatter, failing_replace, monkeypatch
    ) -> None:
        first = complete_bundle(library_root, frontmatter, ref_for(0))
        record_bundle(library_root, VIDEO_IDS[0], first)
        before = index_path(library_root).read_text()

        failing_replace()
        with pytest.raises(OSError, match="simulated"):
            record_bundle(library_root, VIDEO_IDS[1], library_root / "b")
        monkeypatch.undo()

        assert index_path(library_root).read_text() == before
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == first

    def test_the_state_files_are_only_ever_written_by_rename(
        self, library_root: Path, monkeypatch
    ) -> None:
        """Temp file plus rename, not truncate-and-write. The difference only
        shows up as a corrupt resume record after a power cut, which is the one
        moment the resume record has to be right."""
        renames: list[tuple[str, str]] = []
        real_replace = os.replace

        def record(source, destination):
            renames.append((str(source), str(destination)))
            real_replace(source, destination)

        monkeypatch.setattr(os, "replace", record)
        open_queue(library_root, work_list(library_root, 1))
        record_bundle(library_root, VIDEO_IDS[0], library_root / "b")
        monkeypatch.undo()

        destinations = {destination for _, destination in renames}
        assert str(pending_path(library_root)) in destinations
        assert str(index_path(library_root)) in destinations
        assert all(source != destination for source, destination in renames)

    def test_no_temporary_files_are_left_in_the_state_directory(
        self, library_root: Path
    ) -> None:
        open_queue(library_root, work_list(library_root, 2))
        record_bundle(library_root, VIDEO_IDS[0], library_root / "b")
        clear_entry(library_root, VIDEO_IDS[0])
        assert sorted(path.name for path in (library_root / ".state").iterdir()) == [
            "index.json",
            "pending.json",
        ]

    def test_a_leftover_temporary_file_is_ignored(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """What a kill between the temp write and the rename really leaves."""
        open_queue(library_root, work_list(library_root, 2))
        bundle = complete_bundle(library_root, frontmatter, ref_for(0))
        record_bundle(library_root, VIDEO_IDS[0], bundle)
        (library_root / ".state" / ".pending.json.abc123.tmp").write_text("{ garbage")
        (library_root / ".state" / ".index.json.abc123.tmp").write_text("{ garbage")

        assert queued_ids(library_root) == VIDEO_IDS[:2]
        assert resolve_bundle(library_root, VIDEO_IDS[0]) == bundle


def test_a_full_run_lifecycle(library_root: Path, frontmatter: Frontmatter) -> None:
    """Queue five, finish two, fail one, crash on the fourth. What survives is
    exactly the three videos that are not done, and the two that are are in the
    index and out of the queue."""
    work = work_list(library_root)
    open_queue(library_root, work)

    for index in (0, 1):
        bundle = complete_bundle(library_root, frontmatter, ref_for(index))
        record_bundle(library_root, VIDEO_IDS[index], bundle)
        clear_entry(library_root, VIDEO_IDS[index])

    record_failure(library_root, ref_for(2), work[2][1], Stage.DESCRIBE, "429")
    # video four starts, and the machine dies.

    remaining = load_pending(library_root)
    assert [entry.ref.video_id for entry in remaining] == VIDEO_IDS[2:]
    assert remaining[0].failed_stage is Stage.DESCRIBE
    assert [entry.failed_stage for entry in remaining[1:]] == [None, None]
    assert set(rebuild_index(library_root)) == set(VIDEO_IDS[:2])
    assert resolve_bundle(library_root, VIDEO_IDS[2]) is None


def test_render_frontmatter_is_what_the_scan_reads(
    library_root: Path, frontmatter: Frontmatter
) -> None:
    """A bundle assembled in one write — block plus body, the way the transcribe
    stage will do it — is indexed by the scan just the same."""
    bundle = library_root / "hand-written" / "bundle-aaaaaaaaaaa"
    bundle.mkdir(parents=True)
    meta = replace(frontmatter.meta, ref=ref_for(0))
    (bundle / TRANSCRIPT_NAME).write_text(
        render_frontmatter(replace(frontmatter, meta=meta)) + "**[00:00:00]** Hi.\n",
        encoding="utf-8",
    )
    assert rebuild_index(library_root) == {VIDEO_IDS[0]: bundle}
