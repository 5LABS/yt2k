"""M9/M10: the command line.

Thin by design, so these tests are about the two promises the *interface* makes
rather than about rendering:

`--dry-run` spends nothing
    the flag people reach for precisely when they are unsure what a command will
    cost. `cli` swaps in a client that raises if touched, and these assert that
    nothing reaches for it — a promise nobody can check by reading output.

`retry-pending` resumes rather than skipping
    `open_queue` writes every video up front, so `failed_stage: None` is the
    common shape of a pending entry. An implementation that skipped those would
    look correct on a first run and quietly abandon every crashed video after.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yt2k import state
from yt2k.bundle import (
    DESCRIPTIONS_NAME,
    FRAMES_DIRNAME,
    NOTES_NAME,
    TRANSCRIPT_NAME,
    bundle_path,
    write_frontmatter,
)
from yt2k.cli import app
from yt2k.llm import RaisingClient
from yt2k.types import Frontmatter, RunReport, Stage

runner = CliRunner()


def _now() -> datetime:
    return datetime.now(UTC)


def make_bundle(root: Path, frontmatter: Frontmatter) -> Path:
    """A complete bundle on disk at its canonical path."""
    reference = frontmatter.meta.ref
    bundle = bundle_path(root, reference.channel, reference.title, reference.video_id)
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / TRANSCRIPT_NAME).write_text("**[00:00:00]** Hallo.\n", encoding="utf-8")
    (bundle / NOTES_NAME).write_text("## TL;DR\n\nA summary.\n", encoding="utf-8")
    frames = bundle / FRAMES_DIRNAME
    frames.mkdir(exist_ok=True)
    (frames / DESCRIPTIONS_NAME).write_text('{"frames": []}\n', encoding="utf-8")
    write_frontmatter(bundle, frontmatter)
    state.record_bundle(root, reference.video_id, bundle)
    return bundle


@pytest.fixture
def stale_bundle(library_root: Path, frontmatter: Frontmatter) -> Path:
    """A bundle built with a dHash threshold nothing else uses."""
    provenance = replace(frontmatter.provenance, dhash_threshold=99)
    return make_bundle(library_root, replace(frontmatter, provenance=provenance))


class TestHelp:
    def test_lists_every_command(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for command in ("ingest", "status", "retry-pending", "refresh-stale"):
            assert command in result.stdout


class TestDryRunSpendsNothing:
    """The assertion the flag exists for."""

    def test_refresh_stale_makes_no_call(
        self, library_root: Path, stale_bundle: Path, monkeypatch
    ) -> None:
        def explode(*args: object, **kwargs: object) -> None:
            raise AssertionError("a dry run reprocessed a bundle")

        monkeypatch.setattr("yt2k.cli.ingest_video", explode)
        result = runner.invoke(
            app, ["refresh-stale", "--out", str(library_root), "--dry-run"]
        )
        assert result.exit_code == 0
        assert "dry run" in result.stdout

    def test_refresh_stale_still_reports_what_it_would_do(
        self, library_root: Path, stale_bundle: Path, monkeypatch
    ) -> None:
        """Silent is not the same as free: a dry run must still be useful."""
        monkeypatch.setattr(
            "yt2k.cli.ingest_video",
            lambda *a, **k: pytest.fail("a dry run reprocessed a bundle"),
        )
        result = runner.invoke(
            app, ["refresh-stale", "--out", str(library_root), "--dry-run"]
        )
        assert stale_bundle.name in result.stdout
        assert "dhash_threshold" in result.stdout

    def test_ingest_hands_down_a_client_that_cannot_spend(
        self, library_root: Path, monkeypatch
    ) -> None:
        """`pipeline.ingest` is still called -- it is what reports what *would*
        happen. The promise is that whatever it is handed cannot make a paid
        call, so the assertion is on the client, not on the call.
        """
        captured: dict[str, object] = {}

        def capture(url, cfg, runtime=None):
            captured["runtime"] = runtime
            captured["dry_run"] = cfg.dry_run
            return RunReport(results=[], started_at=_now(), finished_at=_now())

        monkeypatch.setattr("yt2k.cli.ingest_url", capture)
        result = runner.invoke(
            app,
            ["ingest", "https://example/video", "--out", str(library_root), "--dry-run"],
        )
        assert result.exit_code == 0
        assert captured["dry_run"] is True
        assert isinstance(captured["runtime"].client, RaisingClient)


class TestStatus:
    def test_an_empty_library_is_reported_as_clean(self, library_root: Path) -> None:
        result = runner.invoke(app, ["status", "--out", str(library_root)])
        assert result.exit_code == 0
        assert "Nothing pending" in result.stdout
        assert "No stale bundles" in result.stdout

    def test_a_stale_bundle_is_named_with_what_differs(
        self, library_root: Path, stale_bundle: Path
    ) -> None:
        result = runner.invoke(app, ["status", "--out", str(library_root)])
        assert "dhash_threshold" in result.stdout

    def test_pending_work_is_listed(
        self, library_root: Path, video_ref, tmp_path: Path
    ) -> None:
        state.open_queue(library_root, [(video_ref, tmp_path / "bundle")])
        result = runner.invoke(app, ["status", "--out", str(library_root)])
        assert video_ref.title in result.stdout
        assert "queued" in result.stdout


class TestRetryPending:
    def test_nothing_pending_is_not_an_error(self, library_root: Path) -> None:
        result = runner.invoke(app, ["retry-pending", "--out", str(library_root)])
        assert result.exit_code == 0
        assert "Nothing pending" in result.stdout

    def test_an_entry_with_no_failed_stage_is_retried_not_skipped(
        self, library_root: Path, video_ref, tmp_path: Path, monkeypatch
    ) -> None:
        """The crash case, and the common shape of a pending entry (D26).

        `open_queue` writes every video up front, so an entry that records no
        failure is a video the run never got back to -- not one to skip for want
        of a stage to resume at.
        """
        state.open_queue(library_root, [(video_ref, tmp_path / "bundle")])
        assert state.load_pending(library_root)[0].failed_stage is None

        attempted: list[str] = []

        def record(ref, cfg, **kwargs):
            attempted.append(ref.video_id)
            from yt2k.types import IngestResult

            return IngestResult(
                ref=ref,
                bundle=tmp_path / "bundle",
                status=None,
                failed_stage=None,
                error=None,
                skipped=False,
            )

        monkeypatch.setattr("yt2k.cli.ingest_video", record)
        result = runner.invoke(app, ["retry-pending", "--out", str(library_root)])
        assert attempted == [video_ref.video_id], "the crashed video was skipped"
        assert result.exit_code == 0

    def test_a_failure_exits_non_zero(
        self, library_root: Path, video_ref, tmp_path: Path, monkeypatch
    ) -> None:
        from yt2k.types import BundleStatus, IngestResult

        state.open_queue(library_root, [(video_ref, tmp_path / "bundle")])
        monkeypatch.setattr(
            "yt2k.cli.ingest_video",
            lambda ref, cfg, **k: IngestResult(
                ref=ref,
                bundle=tmp_path / "bundle",
                status=BundleStatus.PARTIAL,
                failed_stage=Stage.DESCRIBE,
                error="vision is down",
                skipped=False,
            ),
        )
        result = runner.invoke(app, ["retry-pending", "--out", str(library_root)])
        assert result.exit_code == 1


class TestConfigErrors:
    def test_a_bad_setting_exits_two_rather_than_traceback(
        self, library_root: Path, tmp_path: Path, monkeypatch
    ) -> None:
        bad = tmp_path / "config.toml"
        bad.write_text("dhash_threshold = 'not a number'\n", encoding="utf-8")
        monkeypatch.setenv("YT2K_CONFIG", str(bad))
        result = runner.invoke(app, ["status", "--out", str(library_root)])
        assert result.exit_code == 2


class TestVaultSync:
    def test_no_vault_configured_exits_two(self, library_root: Path) -> None:
        result = runner.invoke(app, ["vault-sync", "--out", str(library_root)])
        assert result.exit_code == 2
        assert "no vault" in (result.stdout + str(result.stderr)).lower()

    def test_backfills_and_is_idempotent(
        self, library_root: Path, frontmatter: Frontmatter, tmp_path: Path
    ) -> None:
        """Notes are regenerated freely (they are views); the log is not.

        Two runs: same note, exactly one `ingest-raw` entry. A duplicate log
        entry is noise forever, because nothing may ever rewrite the log.
        """
        from yt2k.vault import LOG_NAME, note_path

        make_bundle(library_root, frontmatter)
        vault = tmp_path / "vault"

        for _ in range(2):
            result = runner.invoke(
                app, ["vault-sync", "--out", str(library_root), "--vault", str(vault)]
            )
            assert result.exit_code == 0, result.stdout

        assert note_path(vault, frontmatter).is_file()
        text = (vault / LOG_NAME).read_text(encoding="utf-8")
        assert text.count("ingest-raw |") == 1
        assert "Wiki pass pending" in text
