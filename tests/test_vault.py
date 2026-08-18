"""vault.py: the Obsidian view of a bundle, and the vault log.

Two properties carry the module's weight, and both fail silently if broken:

* **links, never embeds** -- the vault has `local-images-plus` installed, and a
  single image embed pointing at a bundle can drag two hundred frames across
  the vault boundary. Nothing errors; the vault just quietly triples in size.
* **the log is append-only and duplicate-free** -- `vault-sync` re-runs are
  routine, and a duplicated `ingest-raw` entry is noise forever, because
  nothing may ever rewrite the log.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from yt2k.bundle import (
    DESCRIPTIONS_NAME,
    FRAMES_DIRNAME,
    NOTES_NAME,
    TRANSCRIPT_NAME,
    bundle_path,
    write_frontmatter,
)
from yt2k.notes import FRAMES_HEADING, format_hhmmss
from yt2k.types import Frontmatter
from yt2k.vault import (
    LOG_NAME,
    VAULT_SUBDIR,
    VaultError,
    append_log,
    has_ingest_entry,
    note_path,
    render,
    write_note,
)

NOTES_BODY = (
    "## TL;DR\n\nA dense summary.\n\n"
    "## [00:00:41] Why The Claude OS\n\nSection prose with a claim.\n\n"
    f"{FRAMES_HEADING}\n\n"
    "picking list row one\n\n### [00:03:34](frames/t000334.jpg)\n\nrow two\n"
)


def make_bundle(root: Path, frontmatter: Frontmatter, *, frames: int = 2) -> Path:
    reference = frontmatter.meta.ref
    bundle = bundle_path(root, reference.channel, reference.title, reference.video_id)
    frames_dir = bundle / FRAMES_DIRNAME
    frames_dir.mkdir(parents=True, exist_ok=True)
    (bundle / TRANSCRIPT_NAME).write_text("**[00:00:00]** Hallo.\n", encoding="utf-8")
    entries = []
    for index in range(frames):
        name = f"t00{index:04d}.jpg"
        (frames_dir / name).write_bytes(b"\xff\xd8\xffjpeg")
        entries.append(
            {
                "timestamp": format_hhmmss(index * 2),
                "filename": name,
                "frame_type": "slide",
                "description": "",
                "on_screen_text": f"text {index}" if index % 2 == 0 else "",
            }
        )
    (frames_dir / DESCRIPTIONS_NAME).write_text(
        json.dumps({"frames": entries}), encoding="utf-8"
    )
    (bundle / NOTES_NAME).write_text(NOTES_BODY, encoding="utf-8")
    write_frontmatter(bundle, frontmatter)
    return bundle


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    return tmp_path / "vault"


class TestNotePath:
    def test_mirrors_the_library_shape_and_ends_with_the_id(
        self, vault: Path, frontmatter: Frontmatter
    ) -> None:
        path = note_path(vault, frontmatter)
        assert path.suffix == ".md"
        assert path.stem.endswith(frontmatter.meta.ref.video_id)
        assert str(path.relative_to(vault)).startswith(VAULT_SUBDIR)


class TestRender:
    def test_strips_the_picking_list_and_keeps_the_synthesis(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        text = render(bundle, frontmatter)
        assert "Why The Claude OS" in text
        assert "picking list row one" not in text
        # The note's own Frames section is the pointer, not the picking list.
        assert f"[{bundle.name}/frames]" in text

    def test_carries_provenance_and_the_generated_marker(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        text = render(bundle, frontmatter)
        assert "generated: yt2k" in text
        assert f"notes_model: {frontmatter.provenance.notes_model}" in text
        assert "[!info] Generated" in text
        assert "not something I verified" in text

    def test_frames_are_links_not_embeds_by_default(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """The local-images-plus property. An embed here is a silent 20 MB."""
        bundle = make_bundle(library_root, frontmatter, frames=4)
        text = render(bundle, frontmatter)
        pointer = text.split(FRAMES_HEADING)[-1]
        assert "](" in pointer, "the pointer section lost its links"
        assert "![" not in pointer, "a frame is embedded; local-images-plus will localise it"

    def test_embed_frames_is_an_explicit_opt_in(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, frames=4)
        text = render(bundle, frontmatter, embed_frames=True)
        assert "![" in text.split(FRAMES_HEADING)[-1]

    def test_a_bundle_without_notes_is_refused(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        (bundle / NOTES_NAME).unlink()
        with pytest.raises(VaultError, match=NOTES_NAME):
            render(bundle, frontmatter)


class TestWriteNote:
    def test_writes_where_note_path_says(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        note = write_note(bundle, vault)
        assert note.path == note_path(vault, frontmatter)
        assert note.path.is_file()
        assert note.frames == frontmatter.frame_count

    def test_overwrites_without_asking(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """The note is generated and lives in raw/: a stale note beside a
        rebuilt bundle is the worse failure."""
        bundle = make_bundle(library_root, frontmatter)
        first = write_note(bundle, vault)
        first.path.write_text("hand edits that will be lost", encoding="utf-8")
        second = write_note(bundle, vault)
        assert second.path == first.path
        assert "hand edits" not in second.path.read_text(encoding="utf-8")

    def test_a_bundle_without_frontmatter_is_refused(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        (bundle / TRANSCRIPT_NAME).unlink()
        (bundle / NOTES_NAME).unlink()
        with pytest.raises(VaultError, match="frontmatter"):
            write_note(bundle, vault)


class TestLog:
    def test_creates_the_file_with_a_header(self, vault: Path) -> None:
        append_log(vault, "ingest-raw", "A Video", "body.", day=date(2026, 8, 18))
        text = (vault / LOG_NAME).read_text(encoding="utf-8")
        assert text.startswith("# Log")
        assert "## [2026-08-18] ingest-raw | A Video" in text

    def test_appends_without_touching_existing_entries(self, vault: Path) -> None:
        append_log(vault, "ingest-raw", "First", "one (id-AAA).", day=date(2026, 8, 17))
        before = (vault / LOG_NAME).read_text(encoding="utf-8")
        append_log(vault, "ingest-raw", "Second", "two (id-BBB).", day=date(2026, 8, 18))
        after = (vault / LOG_NAME).read_text(encoding="utf-8")
        assert after.startswith(before.rstrip("\n"))
        assert after.index("First") < after.index("Second")

    def test_has_ingest_entry_is_scoped_to_ingest_raw_entries(self, vault: Path) -> None:
        """An ingest-wiki entry mentioning the id must not count -- that is
        exactly the state 'raw done, wiki pending' that the queue rests on."""
        append_log(
            vault, "ingest-wiki", "Other", "wiki pass touching vid-XYZ.", day=date(2026, 8, 18)
        )
        assert has_ingest_entry(vault, "vid-XYZ") is False
        append_log(vault, "ingest-raw", "Other", "yt2k ingested vid-XYZ.", day=date(2026, 8, 18))
        assert has_ingest_entry(vault, "vid-XYZ") is True

    def test_no_log_file_means_no_entry(self, vault: Path) -> None:
        assert has_ingest_entry(vault, "anything") is False


class TestPipelineEmission:
    """The 3c invariant: a view failure must never un-complete a bundle."""

    def test_emission_is_a_noop_without_a_vault(
        self, library_root: Path, frontmatter: Frontmatter, config_factory, tmp_path: Path
    ) -> None:
        from yt2k import pipeline

        bundle = make_bundle(library_root, frontmatter)
        cfg = config_factory()  # vault_root is None by default
        assert cfg.vault_root is None
        pipeline._emit_vault_note(cfg, frontmatter.meta.ref, bundle, pipeline.Runtime())
        assert not list(tmp_path.rglob("log.md")), "a note was emitted with no vault set"

    def test_emission_writes_note_and_pending_log_entry(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter, config_factory
    ) -> None:
        from yt2k import pipeline

        bundle = make_bundle(library_root, frontmatter)
        cfg = config_factory(vault_root=vault)
        pipeline._emit_vault_note(cfg, frontmatter.meta.ref, bundle, pipeline.Runtime())

        assert note_path(vault, frontmatter).is_file()
        assert has_ingest_entry(vault, frontmatter.meta.ref.video_id)
        text = (vault / LOG_NAME).read_text(encoding="utf-8")
        assert "Wiki pass pending" in text

    def test_emission_is_idempotent_on_the_log(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter, config_factory
    ) -> None:
        """refresh-stale re-runs this path; the log must not grow duplicates."""
        from yt2k import pipeline

        bundle = make_bundle(library_root, frontmatter)
        cfg = config_factory(vault_root=vault)
        for _ in range(3):
            pipeline._emit_vault_note(cfg, frontmatter.meta.ref, bundle, pipeline.Runtime())
        text = (vault / LOG_NAME).read_text(encoding="utf-8")
        assert text.count("ingest-raw |") == 1

    def test_a_vault_failure_leaves_the_bundle_complete(
        self,
        library_root: Path,
        vault: Path,
        frontmatter: Frontmatter,
        config_factory,
        capsys,
    ) -> None:
        from yt2k import pipeline
        from yt2k.bundle import is_complete, mark_complete

        bundle = make_bundle(library_root, frontmatter)
        mark_complete(bundle)
        assert is_complete(bundle)

        cfg = config_factory(vault_root=vault / "unwritable")
        # Make the vault target unwritable by putting a *file* where the
        # directory should go.
        (vault / "unwritable").parent.mkdir(parents=True, exist_ok=True)
        (vault / "unwritable").write_text("not a directory", encoding="utf-8")

        pipeline._emit_vault_note(
            cfg, frontmatter.meta.ref, bundle, pipeline.Runtime()
        )

        assert is_complete(bundle), "a view failure un-completed the bundle"
        assert "vault-sync" in capsys.readouterr().err


def test_out_of_vault_links_are_file_uris(
    library_root: Path, vault: Path, frontmatter: Frontmatter
) -> None:
    """Obsidian resolves `[x](/abs/path)` from the *vault root* -- clicking such
    a link creates an empty stub note instead of opening the bundle (found as a
    stray `tmp/.../frames.md` in the real vault). `file://` opens externally,
    which is the intent."""
    bundle = make_bundle(library_root, frontmatter, frames=2)
    text = render(bundle, frontmatter)
    for line in text.splitlines():
        if "](/" in line:
            raise AssertionError(f"vault-root-relative link to outside the vault: {line!r}")
    assert "](file:///" in text


class TestBodyFrames:
    """The model-curated frames the chapters embed must render in the vault."""

    BODY = (
        "## TL;DR\n\nSummary.\n\n"
        "## [00:00:41] A Chapter\n\nProse.\n\n"
        "![frame](frames/t000000.jpg)\n**Frame at 00:00:00** — caption\n\n"
        f"{FRAMES_HEADING}\n\npicking list\n"
    )

    def test_referenced_frames_are_copied_and_refs_rewritten(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, frames=4)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault)

        assets = note.path.parent / f"{note.path.stem}-frames"
        assert (assets / "t000000.jpg").is_file(), "the embedded frame was not copied"
        text = note.path.read_text(encoding="utf-8")
        assert f"![frame]({note.path.stem}-frames/t000000.jpg)" in text
        assert "](frames/t000000.jpg)" not in text, "a dangling bundle-relative ref survived"

    def test_only_the_cited_frames_come_in_at_frame_limit_zero(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """The boundary property: the pile never crosses on its own."""
        bundle = make_bundle(library_root, frontmatter, frames=4)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault, frame_limit=0)
        assets = note.path.parent / f"{note.path.stem}-frames"
        copied = sorted(f.name for f in assets.iterdir())
        assert copied == ["t000000.jpg"], f"more than the cited frame came in: {copied}"

    def test_the_sample_comes_in_on_top_of_the_cited_frames(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """`frame_limit` frames of picking list, so the note is not all intro.

        `make_bundle` gives on-screen text to even-numbered frames only, so of
        t000000..t000003 the sample can draw on t000002 alone -- t000000 is
        already cited by the body and must not be paid for twice.
        """
        bundle = make_bundle(library_root, frontmatter, frames=4)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault)
        assets = note.path.parent / f"{note.path.stem}-frames"
        copied = sorted(f.name for f in assets.iterdir())
        assert copied == ["t000000.jpg", "t000002.jpg"], copied

        pointer = note.path.read_text(encoding="utf-8").split(FRAMES_HEADING)[-1]
        assert f"]({note.path.stem}-frames/t000002.jpg)" in pointer
        # The section's own header links out to the bundle; the sampled frames
        # themselves must resolve inside the vault.
        outward = [
            line for line in pointer.splitlines() if ".jpg" in line and "file://" in line
        ]
        assert not outward, f"a sampled frame still points at the bundle: {outward}"

    def test_the_copy_is_bounded_by_frame_limit(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """What stops a two-hundred-frame bundle from landing in the vault."""
        bundle = make_bundle(library_root, frontmatter, frames=40)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault, frame_limit=5)
        assets = note.path.parent / f"{note.path.stem}-frames"
        copied = sorted(f.name for f in assets.iterdir())
        assert len(copied) <= 6, f"frame_limit did not bound the copy: {copied}"
        assert "t000000.jpg" in copied, "the body's own citation was dropped"

    def test_the_sample_is_spread_not_taken_off_the_front(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """A prefix would illustrate a 24-minute video with its opening minute."""
        bundle = make_bundle(library_root, frontmatter, frames=40)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault, frame_limit=4)
        assets = note.path.parent / f"{note.path.stem}-frames"
        copied = sorted(f.name for f in assets.iterdir())
        # Even-numbered frames carry text, so t000038 is the last candidate; no
        # prefix of the candidate list could ever reach it.
        assert "t000038.jpg" in copied, f"the sample never reached the end: {copied}"

    def test_assets_are_rebuilt_not_accreted(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """A stale frame beside a fresh note silently illustrates the wrong claim."""
        bundle = make_bundle(library_root, frontmatter, frames=4)
        (bundle / NOTES_NAME).write_text(self.BODY, encoding="utf-8")
        note = write_note(bundle, vault)
        assets = note.path.parent / f"{note.path.stem}-frames"
        (assets / "stale-leftover.jpg").write_bytes(b"old")

        write_note(bundle, vault)
        assert not (assets / "stale-leftover.jpg").exists()

    def test_nothing_to_copy_creates_no_assets_dir(
        self, library_root: Path, vault: Path, frontmatter: Frontmatter
    ) -> None:
        """No citations and no sample means no empty directory left behind."""
        bundle = make_bundle(library_root, frontmatter)
        note = write_note(bundle, vault, frame_limit=0)
        assert not (note.path.parent / f"{note.path.stem}-frames").exists()
