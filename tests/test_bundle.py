"""M1: the guard, the frontmatter contract, and staleness.

Almost every assertion here is about a *silent* failure. A broken guard does not
crash — it quietly skips exactly the videos that failed, and the only symptom is
a hole in a library nobody is checking by hand. So the tests are weighted toward
the malformed, the contradictory and the renamed rather than the happy path.
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from yt2k import state
from yt2k.bundle import (
    DESCRIPTIONS_NAME,
    FRAMES_DIRNAME,
    NOTES_NAME,
    TRANSCRIPT_NAME,
    BundleError,
    bundle_path,
    is_complete,
    is_processed,
    is_stale,
    mark_complete,
    mark_partial,
    missing_artifacts,
    parse_frontmatter,
    read_frontmatter,
    read_status,
    render_frontmatter,
    slugify,
    stale_differences,
    write_frontmatter,
)
from yt2k.types import BundleStatus, Chapter, Frontmatter, Provenance, Stage, VideoRef

TRANSCRIPT_BODY = "**[00:00:00]** Wir schauen uns jetzt die Architektur an.\n"
NOTES_BODY = "## TL;DR\n\nA dense summary.\n"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_bundle(
    root: Path,
    frontmatter: Frontmatter,
    *,
    with_notes: bool = True,
    with_descriptions: bool = False,
) -> Path:
    """A bundle on disk at its canonical path, with every required artifact.

    `with_descriptions` writes `frames/descriptions.json` in the shape
    `describe.write_descriptions` produces. It defaults *off* so that tests
    asserting exact directory contents are unaffected; pass it where
    `mark_complete` is exercised, which is the only caller that requires it.
    """
    reference = frontmatter.meta.ref
    bundle = bundle_path(root, reference.channel, reference.title, reference.video_id)
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / TRANSCRIPT_NAME).write_text(TRANSCRIPT_BODY, encoding="utf-8")
    if with_notes:
        (bundle / NOTES_NAME).write_text(NOTES_BODY, encoding="utf-8")
    if with_descriptions:
        frames_dir = bundle / FRAMES_DIRNAME
        frames_dir.mkdir(exist_ok=True)
        (frames_dir / DESCRIPTIONS_NAME).write_text('{"frames": []}\n', encoding="utf-8")
    write_frontmatter(bundle, frontmatter)
    return bundle


def yaml_block(document: Path) -> dict:
    """The frontmatter of a document, as raw YAML sees it."""
    text = document.read_text(encoding="utf-8")
    _, _, rest = text.partition("---\n")
    block, _, _ = rest.partition("\n---\n")
    return yaml.safe_load(block)


def tree(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


# --------------------------------------------------------------------------- #
# Paths, slugs and collisions
# --------------------------------------------------------------------------- #


class TestBundlePath:
    def test_shape(self, library_root: Path) -> None:
        path = bundle_path(
            library_root, "Some Channel", "Building a retry policy", "dQw4w9WgXcQ"
        )
        assert path == library_root / "some-channel" / "building-a-retry-policy-dQw4w9WgXcQ"

    def test_is_a_pure_function_of_its_arguments(self, library_root: Path) -> None:
        first = bundle_path(library_root, "Chan", "Title", "id0")
        (library_root / "somewhere" / "else").mkdir(parents=True)
        assert bundle_path(library_root, "Chan", "Title", "id0") == first

    def test_video_id_is_preserved_verbatim(self, library_root: Path) -> None:
        """YouTube ids are case-sensitive; lowercasing them merges two videos."""
        upper = bundle_path(library_root, "Chan", "Title", "AbCdEfGhIjK")
        lower = bundle_path(library_root, "Chan", "Title", "abcdefghijk")
        assert upper.name.endswith("-AbCdEfGhIjK")
        assert upper != lower

    def test_collision_two_videos_one_channel_one_title(self, library_root: Path) -> None:
        """The id suffix is what keeps two identically-titled videos apart."""
        first = bundle_path(library_root, "Some Channel", "Weekly update", "aaaaaaaaaaa")
        second = bundle_path(library_root, "Some Channel", "Weekly update", "bbbbbbbbbbb")
        assert first != second
        assert first.parent == second.parent
        for path in (first, second):
            path.mkdir(parents=True)
        assert len(list(first.parent.iterdir())) == 2

    @pytest.mark.parametrize(
        ("channel", "title", "video_id"),
        [
            ("../../etc", "../..", "../../evil"),
            ("/absolute", "/also/absolute", "a/b"),
            (".", "..", "."),
            ("", "", ""),
        ],
    )
    def test_never_escapes_the_library_root(
        self, library_root: Path, channel: str, title: str, video_id: str
    ) -> None:
        path = bundle_path(library_root, channel, title, video_id)
        assert path.relative_to(library_root).parts  # raises if it escaped
        assert ".." not in path.parts
        path.mkdir(parents=True)
        assert path.resolve().is_relative_to(library_root.resolve())

    def test_non_latin_titles_are_kept_rather_than_emptied(self, library_root: Path) -> None:
        path = bundle_path(library_root, "日本語チャンネル", "第一回 導入", "dQw4w9WgXcQ")
        assert path.parent.name == "日本語チャンネル"
        assert path.name == "第一回-導入-dQw4w9WgXcQ"

    def test_slug_length_is_bounded(self, library_root: Path) -> None:
        path = bundle_path(library_root, "c", "word " * 200, "dQw4w9WgXcQ")
        assert len(path.name.encode()) < 255

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Hello, World!", "hello-world"),
            ("  spaced   out  ", "spaced-out"),
            ("Müller & Söhne", "müller-söhne"),
            ("---", "untitled"),
            ("", "untitled"),
        ],
    )
    def test_slugify(self, text: str, expected: str) -> None:
        assert slugify(text) == expected


# --------------------------------------------------------------------------- #
# Frontmatter round-trip and wire shape
# --------------------------------------------------------------------------- #


class TestFrontmatterIO:
    def test_round_trips(self, library_root: Path, frontmatter: Frontmatter) -> None:
        bundle = make_bundle(library_root, frontmatter)
        assert read_frontmatter(bundle) == frontmatter

    def test_written_to_both_documents(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        assert parse_frontmatter((bundle / NOTES_NAME).read_text()) == frontmatter
        assert parse_frontmatter((bundle / TRANSCRIPT_NAME).read_text()) == frontmatter

    def test_bodies_are_preserved_across_rewrites(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        write_frontmatter(bundle, replace(frontmatter, frame_count=99))
        write_frontmatter(bundle, replace(frontmatter, frame_count=7))
        assert (bundle / TRANSCRIPT_NAME).read_text().endswith(TRANSCRIPT_BODY)
        assert (bundle / NOTES_NAME).read_text().endswith(NOTES_BODY)
        assert read_frontmatter(bundle).frame_count == 7

    def test_notes_is_never_created_by_a_frontmatter_write(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A bundle that has not synthesized notes must not look like it has."""
        bundle = make_bundle(library_root, frontmatter, with_notes=False)
        assert not (bundle / NOTES_NAME).exists()
        assert (bundle / TRANSCRIPT_NAME).exists()

    def test_transcript_is_created_when_absent(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = library_root / "fresh"
        write_frontmatter(bundle, replace(frontmatter, status=BundleStatus.PARTIAL))
        assert read_status(bundle) is BundleStatus.PARTIAL

    def test_uses_specs_yaml_key_names_not_the_python_field_names(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """The two renamed provenance keys. Python names produce bundles no
        spec-following reader can parse, and nothing else would notice."""
        bundle = make_bundle(library_root, frontmatter)
        provenance_block = yaml_block(bundle / TRANSCRIPT_NAME)["provenance"]
        assert "media_max_height" in provenance_block
        assert "max_concurrent_calls" in provenance_block
        assert "max_video_height" not in provenance_block
        assert "frame_concurrency" not in provenance_block
        assert set(provenance_block) == {
            Provenance.YAML_NAMES.get(name, name) for name in Provenance.field_names()
        }

    def test_top_level_keys_are_specs(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        assert set(yaml_block(bundle / TRANSCRIPT_NAME)) == {
            "title",
            "video_id",
            "url",
            "channel",
            "upload_date",
            "duration_seconds",
            "language",
            "chapters",
            "frame_count",
            "processed_at",
            "status",
            "failed_stage",
            "provenance",
        }

    def test_enums_are_written_as_their_values(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(
            library_root,
            replace(
                frontmatter, status=BundleStatus.PARTIAL, failed_stage=Stage.DESCRIBE
            ),
        )
        block = yaml_block(bundle / TRANSCRIPT_NAME)
        assert block["status"] == "partial"
        assert block["failed_stage"] == "describe"

    def test_timestamps_use_specs_shape(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        text = (bundle / TRANSCRIPT_NAME).read_text()
        assert "processed_at: 2026-08-17T14:22:05Z" in text
        assert "upload_date: 2026-03-14" in text

    def test_processed_at_survives_a_non_utc_writer(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Written in one timezone, read in another: same instant either way."""
        from datetime import timedelta, timezone

        tokyo = timezone(timedelta(hours=9))
        moment = datetime(2026, 8, 17, 23, 22, 5, tzinfo=tokyo)
        bundle = make_bundle(library_root, replace(frontmatter, processed_at=moment))
        assert read_frontmatter(bundle).processed_at == moment

    def test_unicode_is_not_escaped(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        reference = replace(frontmatter.meta.ref, title="Überblick über Röntgenstrahlen")
        meta = replace(frontmatter.meta, ref=reference)
        bundle = make_bundle(library_root, replace(frontmatter, meta=meta))
        assert "Überblick" in (bundle / TRANSCRIPT_NAME).read_text()
        assert read_frontmatter(bundle).meta.ref.title == reference.title

    def test_chapterless_video_round_trips(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        meta = replace(frontmatter.meta, chapters=[])
        bundle = make_bundle(library_root, replace(frontmatter, meta=meta))
        assert read_frontmatter(bundle).meta.chapters == []

    def test_a_block_written_to_specs_letter_still_parses(
        self, provenance: Provenance
    ) -> None:
        """SPEC's chapter entries carry no `end`; this module writes one. A file
        from a reader that followed SPEC exactly must still load, with the ends
        derived from the following start and the duration."""
        keys = "\n".join(
            f"  {key}: {value!r}" if isinstance(value, str) else f"  {key}: {value}"
            for key, value in provenance.to_yaml_dict().items()
            if key != "prompt_versions"
        )
        document = f"""---
title: "A talk"
video_id: "dQw4w9WgXcQ"
url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
channel: "Some Channel"
upload_date: 2026-03-14
duration_seconds: 2714
language: de
chapters:
  - {{ start: 0,    title: "Intro" }}
  - {{ start: 184,  title: "Architecture" }}
frame_count: 47
processed_at: 2026-08-17T14:22:05Z
status: complete
failed_stage: null
provenance:
{keys}
  prompt_versions:
    frame: "frame/1"
    chapter: "chapter/1"
    tldr: "tldr/1"
---

**[00:00:00]** Hallo.
"""
        parsed = parse_frontmatter(document)
        assert parsed is not None
        assert parsed.meta.chapters == [
            Chapter(start=0, end=184, title="Intro"),
            Chapter(start=184, end=2714, title="Architecture"),
        ]
        assert parsed.status is BundleStatus.COMPLETE
        assert parsed.processed_at == datetime(2026, 8, 17, 14, 22, 5, tzinfo=UTC)

    def test_render_frontmatter_is_a_complete_block(
        self, frontmatter: Frontmatter
    ) -> None:
        rendered = render_frontmatter(frontmatter)
        assert rendered.startswith("---\n")
        assert rendered.endswith("\n---\n")
        assert parse_frontmatter(rendered + "body\n") == frontmatter

    def test_refuses_to_write_a_complete_bundle_that_also_failed(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        with pytest.raises(ValueError, match="cannot be both"):
            write_frontmatter(
                library_root / "b", replace(frontmatter, failed_stage=Stage.NOTES)
            )


# --------------------------------------------------------------------------- #
# The guard: what counts as complete
# --------------------------------------------------------------------------- #


class TestIsComplete:
    def test_complete_bundle(self, library_root: Path, frontmatter: Frontmatter) -> None:
        bundle = make_bundle(library_root, frontmatter)
        assert read_status(bundle) is BundleStatus.COMPLETE
        assert is_complete(bundle) is True

    def test_partial_is_not_complete(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """The single most important assertion in the codebase (D14). If this
        breaks, re-runs silently skip exactly the videos that failed."""
        bundle = make_bundle(
            library_root,
            replace(frontmatter, status=BundleStatus.PARTIAL, failed_stage=Stage.DESCRIBE),
        )
        assert read_status(bundle) is BundleStatus.PARTIAL
        assert is_complete(bundle) is False

    def test_partial_with_no_recorded_stage_is_not_complete(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """What a hard kill leaves behind: started, nothing recorded."""
        bundle = make_bundle(library_root, replace(frontmatter, status=BundleStatus.PARTIAL))
        assert is_complete(bundle) is False

    def test_absent_bundle(self, library_root: Path) -> None:
        assert read_status(library_root / "nothing" / "here") is None
        assert is_complete(library_root / "nothing" / "here") is False

    def test_empty_directory(self, library_root: Path) -> None:
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_no_frontmatter_at_all(self, library_root: Path) -> None:
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        (bundle / TRANSCRIPT_NAME).write_text("**[00:00:00]** Just a body.\n")
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_truncated_frontmatter(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A block with no closing delimiter — a run killed during the write of a
        file that was not written atomically. Everything it does say is ignored."""
        bundle = make_bundle(library_root, frontmatter)
        full = (bundle / TRANSCRIPT_NAME).read_text()
        cut = full[: full.index("status: complete") + len("status: complete")]
        assert "---" not in cut[4:]  # the closing delimiter really is gone
        (bundle / TRANSCRIPT_NAME).write_text(cut)
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_truncated_provenance(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Closing delimiter intact, provenance cut short. Valid YAML, missing a
        key — `Provenance.from_yaml_dict` raises and the bundle reads as
        incomplete rather than aborting whatever was scanning it."""
        bundle = make_bundle(library_root, frontmatter)
        full = (bundle / TRANSCRIPT_NAME).read_text()
        cut = full[: full.index("  dhash_threshold")] + "---\n"
        (bundle / TRANSCRIPT_NAME).write_text(cut)
        assert yaml.safe_load(cut.split("---\n")[1]) is not None  # still valid YAML
        assert is_complete(bundle) is False

    def test_unparseable_yaml(self, library_root: Path, frontmatter: Frontmatter) -> None:
        bundle = make_bundle(library_root, frontmatter)
        (bundle / TRANSCRIPT_NAME).write_text("---\n\tstatus: [complete\n---\nbody\n")
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_yaml_scalar_instead_of_a_mapping(self, library_root: Path) -> None:
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        (bundle / TRANSCRIPT_NAME).write_text("---\njust a string\n---\nbody\n")
        assert is_complete(bundle) is False

    def test_unknown_status_value(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A status written by a future version reads as incomplete, not as
        whatever this version would like it to mean."""
        bundle = make_bundle(library_root, frontmatter)
        text = (bundle / TRANSCRIPT_NAME).read_text()
        (bundle / TRANSCRIPT_NAME).write_text(text.replace("status: complete", "status: done"))
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_unknown_failed_stage_value(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        text = (bundle / TRANSCRIPT_NAME).read_text()
        (bundle / TRANSCRIPT_NAME).write_text(
            text.replace("failed_stage: null", "failed_stage: sample")
        )
        assert is_complete(bundle) is False

    def test_complete_but_also_failed_is_not_complete(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Contradictory hand-edited frontmatter resolves toward redoing work."""
        bundle = make_bundle(library_root, frontmatter)
        text = (bundle / TRANSCRIPT_NAME).read_text()
        (bundle / TRANSCRIPT_NAME).write_text(
            text.replace("failed_stage: null", "failed_stage: notes")
        )
        assert read_status(bundle) is BundleStatus.COMPLETE
        assert is_complete(bundle) is False

    def test_transcript_outvotes_notes(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """`transcript.md` is authoritative: a stale `notes.md` claiming complete
        must not make a partial bundle skippable."""
        bundle = make_bundle(library_root, frontmatter)
        partial = replace(
            frontmatter, status=BundleStatus.PARTIAL, failed_stage=Stage.NOTES
        )
        (bundle / TRANSCRIPT_NAME).write_text(
            render_frontmatter(partial) + TRANSCRIPT_BODY, encoding="utf-8"
        )
        assert is_complete(bundle) is False

    def test_notes_alone_is_not_a_complete_bundle(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        (bundle / TRANSCRIPT_NAME).unlink()
        assert read_status(bundle) is None
        assert is_complete(bundle) is False

    def test_transcript_is_a_directory(self, library_root: Path) -> None:
        bundle = library_root / "chan" / "vid"
        (bundle / TRANSCRIPT_NAME).mkdir(parents=True)
        assert is_complete(bundle) is False

    def test_undecodable_bytes(self, library_root: Path) -> None:
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        (bundle / TRANSCRIPT_NAME).write_bytes(b"---\n\xff\xfe not utf-8\n---\n")
        assert is_complete(bundle) is False


# --------------------------------------------------------------------------- #
# mark_partial / mark_complete
# --------------------------------------------------------------------------- #


class TestMarking:
    def test_mark_partial_then_complete(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, with_descriptions=True)
        mark_partial(bundle, Stage.DESCRIBE)
        assert is_complete(bundle) is False
        assert read_frontmatter(bundle).failed_stage is Stage.DESCRIBE
        mark_complete(bundle)
        assert is_complete(bundle) is True
        assert read_frontmatter(bundle).failed_stage is None

    def test_marking_updates_every_document(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        mark_partial(bundle, Stage.NOTES)
        for name in (TRANSCRIPT_NAME, NOTES_NAME):
            block = parse_frontmatter((bundle / name).read_text())
            assert block.status is BundleStatus.PARTIAL
            assert block.failed_stage is Stage.NOTES

    def test_marking_changes_nothing_else(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        mark_partial(bundle, Stage.FRAMES)
        after = read_frontmatter(bundle)
        assert replace(after, status=frontmatter.status, failed_stage=None) == frontmatter
        assert (bundle / TRANSCRIPT_NAME).read_text().endswith(TRANSCRIPT_BODY)

    def test_marking_a_bundle_with_no_frontmatter_is_loud(
        self, library_root: Path
    ) -> None:
        """Silently doing nothing would leave the caller believing a bundle was
        marked. There is no status to update before `write_frontmatter` runs."""
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        with pytest.raises(BundleError):
            mark_partial(bundle, Stage.MEDIA)
        with pytest.raises(BundleError):
            mark_complete(bundle)

    def test_marking_an_unreadable_bundle_is_loud(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        (bundle / TRANSCRIPT_NAME).write_text("---\nstatus: complete\n---\n")
        with pytest.raises(BundleError):
            mark_complete(bundle)


# --------------------------------------------------------------------------- #
# Staleness (D21)
# --------------------------------------------------------------------------- #


def _mutate(provenance: Provenance, field: str) -> Provenance:
    value = getattr(provenance, field)
    if isinstance(value, int):
        return replace(provenance, **{field: value + 1})
    return replace(provenance, **{field: f"{value}-changed"})


SEMANTIC_SCALARS = sorted(Provenance.SEMANTIC_FIELDS - {"prompt_versions"})


class TestStaleness:
    def test_same_provenance_is_not_stale(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        assert is_stale(bundle, provenance) is False
        assert stale_differences(bundle, provenance) == frozenset()

    @pytest.mark.parametrize("field", SEMANTIC_SCALARS)
    def test_every_semantic_field_fires(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance, field: str
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        current = _mutate(provenance, field)
        assert is_stale(bundle, current) is True
        assert stale_differences(bundle, current) == frozenset({field})

    @pytest.mark.parametrize("field", sorted(Provenance.RECORDED_FIELDS))
    def test_no_recorded_field_fires(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance, field: str
    ) -> None:
        """`tool_version`, `whisper_binary_version` and `frame_concurrency`. If
        one of these staled the library, every patch release would reprocess
        everything and the staleness report would become noise."""
        bundle = make_bundle(library_root, frontmatter)
        assert is_stale(bundle, _mutate(provenance, field)) is False

    def test_processed_at_does_not_fire(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance
    ) -> None:
        bundle = make_bundle(
            library_root,
            replace(frontmatter, processed_at=datetime(2020, 1, 1, tzinfo=UTC)),
        )
        assert is_stale(bundle, provenance) is False

    def test_recorded_and_semantic_fields_together_cover_provenance(self) -> None:
        """Guards the parametrization above: a field added to `Provenance` in
        neither class would silently be tested by nothing."""
        assert (
            Provenance.field_names()
            == Provenance.SEMANTIC_FIELDS | Provenance.RECORDED_FIELDS
        )

    @pytest.mark.parametrize("prompt", ["frame", "chapter", "tldr"])
    def test_a_changed_prompt_version_fires(
        self,
        library_root: Path,
        frontmatter: Frontmatter,
        provenance: Provenance,
        prompt: str,
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        versions = dict(provenance.prompt_versions) | {prompt: f"{prompt}/2"}
        current = replace(provenance, prompt_versions=versions)
        assert is_stale(bundle, current) is True
        assert stale_differences(bundle, current) == frozenset({f"prompt_versions.{prompt}"})

    def test_an_added_prompt_version_fires(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        current = replace(
            provenance, prompt_versions=dict(provenance.prompt_versions) | {"segment": "seg/1"}
        )
        assert stale_differences(bundle, current) == frozenset({"prompt_versions.segment"})

    def test_a_removed_prompt_version_fires(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        versions = dict(provenance.prompt_versions)
        del versions["tldr"]
        current = replace(provenance, prompt_versions=versions)
        assert stale_differences(bundle, current) == frozenset({"prompt_versions.tldr"})

    def test_a_partial_bundle_can_be_stale(
        self, library_root: Path, frontmatter: Frontmatter, provenance: Provenance
    ) -> None:
        bundle = make_bundle(
            library_root,
            replace(frontmatter, status=BundleStatus.PARTIAL, failed_stage=Stage.NOTES),
        )
        assert is_stale(bundle, _mutate(provenance, "notes_model")) is True

    def test_an_unreadable_bundle_is_not_stale(
        self, library_root: Path, provenance: Provenance
    ) -> None:
        """It is already not complete. Reporting it as stale as well would invite
        `refresh-stale` to spend money on a directory it cannot read."""
        bundle = library_root / "chan" / "vid"
        bundle.mkdir(parents=True)
        (bundle / TRANSCRIPT_NAME).write_text("not a bundle\n")
        assert is_stale(bundle, provenance) is False
        assert is_stale(library_root / "absent", provenance) is False


# --------------------------------------------------------------------------- #
# The D8 guard, end to end
# --------------------------------------------------------------------------- #


class TestIsProcessed:
    def test_complete_and_recorded(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        state.record_bundle(library_root, frontmatter.meta.ref.video_id, bundle)
        assert is_processed(library_root, frontmatter.meta.ref.video_id) is True

    def test_unknown_video(self, library_root: Path) -> None:
        assert is_processed(library_root, "nothing-here") is False

    def test_partial_is_never_processed(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Even with an index entry pointing straight at it — the entry should
        not be there, and if it is, the status still decides."""
        partial = replace(
            frontmatter, status=BundleStatus.PARTIAL, failed_stage=Stage.DESCRIBE
        )
        bundle = make_bundle(library_root, partial)
        state.record_bundle(library_root, partial.meta.ref.video_id, bundle)
        assert is_processed(library_root, partial.meta.ref.video_id) is False

    def test_slug_drift(self, library_root: Path, frontmatter: Frontmatter) -> None:
        """Rename the channel and edit the title. The path changes; the id does
        not. A path-keyed guard passes every other test here and fails this one
        by re-ingesting the whole playlist into a second set of bundles."""
        original = make_bundle(library_root, frontmatter)
        video_id = frontmatter.meta.ref.video_id
        state.record_bundle(library_root, video_id, original)

        renamed = bundle_path(
            library_root, "A Completely New Channel Name", "A retitled talk", video_id
        )
        assert renamed != original

        before = tree(library_root)
        assert is_processed(library_root, video_id) is True
        assert state.resolve_bundle(library_root, video_id) == original
        assert not renamed.exists()
        assert tree(library_root) == before  # the guard is a read, not a write

    def test_survives_a_deleted_index(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        state.record_bundle(library_root, frontmatter.meta.ref.video_id, bundle)
        state.index_path(library_root).unlink()
        assert is_processed(library_root, frontmatter.meta.ref.video_id) is True

    def test_a_stale_index_entry_does_not_report_processed(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """The bundle is gone; the entry is not. Answering True here would drop
        the video from the work list and leave nothing on disk."""
        bundle = make_bundle(library_root, frontmatter)
        video_id = frontmatter.meta.ref.video_id
        state.record_bundle(library_root, video_id, bundle)
        for path in sorted(bundle.rglob("*"), reverse=True):
            path.unlink()
        bundle.rmdir()
        assert is_processed(library_root, video_id) is False


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #


class TestAtomicity:
    def test_a_failed_rename_leaves_the_previous_bundle_intact(
        self, library_root: Path, frontmatter: Frontmatter, monkeypatch
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        original = (bundle / TRANSCRIPT_NAME).read_text()

        def refuse(source, destination):
            raise OSError("simulated crash during rename")

        monkeypatch.setattr(os, "replace", refuse)
        with pytest.raises(OSError, match="simulated"):
            mark_partial(bundle, Stage.DESCRIBE)
        monkeypatch.undo()

        assert (bundle / TRANSCRIPT_NAME).read_text() == original
        assert is_complete(bundle) is True

    def test_the_destination_is_only_ever_written_by_rename(
        self, library_root: Path, frontmatter: Frontmatter, monkeypatch
    ) -> None:
        renames: list[tuple[str, str]] = []
        real_replace = os.replace

        def record(source, destination):
            renames.append((str(source), str(destination)))
            real_replace(source, destination)

        monkeypatch.setattr(os, "replace", record)
        bundle = make_bundle(library_root, frontmatter)
        monkeypatch.undo()

        destinations = {destination for _, destination in renames}
        assert str(bundle / TRANSCRIPT_NAME) in destinations
        assert all(source != destination for source, destination in renames)

    def test_no_temporary_file_is_left_behind(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        mark_partial(bundle, Stage.NOTES)
        assert sorted(path.name for path in bundle.iterdir()) == [
            NOTES_NAME,
            TRANSCRIPT_NAME,
        ]

    def test_a_failed_write_leaves_no_temporary_file(
        self, library_root: Path, frontmatter: Frontmatter, monkeypatch
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)

        def refuse(source, destination):
            raise OSError("simulated crash during rename")

        monkeypatch.setattr(os, "replace", refuse)
        with pytest.raises(OSError):
            mark_partial(bundle, Stage.DESCRIBE)
        monkeypatch.undo()
        assert sorted(path.name for path in bundle.iterdir()) == [
            NOTES_NAME,
            TRANSCRIPT_NAME,
        ]


def test_a_second_video_with_the_same_title_gets_its_own_bundle(
    library_root: Path, frontmatter: Frontmatter
) -> None:
    """The collision case end to end: two bundles, two index entries, and the
    guard answers for each independently."""
    first = make_bundle(library_root, frontmatter)
    other_ref = VideoRef(
        video_id="9bZkp7q19f0",
        url="https://www.youtube.com/watch?v=9bZkp7q19f0",
        title=frontmatter.meta.ref.title,
        channel=frontmatter.meta.ref.channel,
    )
    second_fm = replace(frontmatter, meta=replace(frontmatter.meta, ref=other_ref))
    second = make_bundle(library_root, second_fm)

    assert first != second
    assert first.parent == second.parent
    state.record_bundle(library_root, frontmatter.meta.ref.video_id, first)
    state.record_bundle(library_root, other_ref.video_id, second)

    assert is_processed(library_root, frontmatter.meta.ref.video_id) is True
    assert is_processed(library_root, other_ref.video_id) is True
    assert state.resolve_bundle(library_root, frontmatter.meta.ref.video_id) == first
    assert state.resolve_bundle(library_root, other_ref.video_id) == second

    # And each answers on its own terms: one going partial does not take the
    # other with it, even though they share a channel and a title.
    mark_partial(second, Stage.NOTES)
    assert is_processed(library_root, frontmatter.meta.ref.video_id) is True
    assert is_processed(library_root, other_ref.video_id) is False


# --------------------------------------------------------------------------- #
# Finding 3: mark_complete enforces the required artifacts
# --------------------------------------------------------------------------- #


class TestCompletenessRequiresArtifacts:
    """`mark_complete` is the one write where being wrong is unrecoverable.

    A bundle stamped `complete` is never looked at again: the guard skips it,
    `retry-pending` ignores it, and the missing notes surface only as a hole in
    the library. These exist because the alternative — trusting `pipeline.py` to
    call things in the right order — puts SPEC's strongest invariant in a
    different module written by a different author.
    """

    def test_missing_notes_is_refused(self, library_root: Path, frontmatter: Frontmatter) -> None:
        bundle = make_bundle(
            library_root, frontmatter, with_notes=False, with_descriptions=True
        )
        with pytest.raises(BundleError, match=NOTES_NAME):
            mark_complete(bundle)

    def test_missing_descriptions_is_refused(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter)
        with pytest.raises(BundleError, match=DESCRIPTIONS_NAME):
            mark_complete(bundle)

    def test_unparseable_descriptions_is_refused(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A truncated write leaves a file that exists and is worthless."""
        bundle = make_bundle(library_root, frontmatter, with_descriptions=True)
        (bundle / FRAMES_DIRNAME / DESCRIPTIONS_NAME).write_text('{"frames": [', encoding="utf-8")
        with pytest.raises(BundleError, match=DESCRIPTIONS_NAME):
            mark_complete(bundle)

    def test_empty_descriptions_is_refused(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, with_descriptions=True)
        (bundle / FRAMES_DIRNAME / DESCRIPTIONS_NAME).write_text("", encoding="utf-8")
        with pytest.raises(BundleError, match=DESCRIPTIONS_NAME):
            mark_complete(bundle)

    def test_refusal_leaves_the_previous_status_untouched(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """A refused mark must not half-apply."""
        bundle = make_bundle(library_root, frontmatter, with_notes=False)
        mark_partial(bundle, Stage.NOTES)
        with pytest.raises(BundleError):
            mark_complete(bundle)
        after = read_frontmatter(bundle)
        assert after.status is BundleStatus.PARTIAL
        assert after.failed_stage is Stage.NOTES
        assert is_complete(bundle) is False

    def test_mark_partial_needs_no_artifacts(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        """Partial is the honest state for a bundle that is missing things."""
        bundle = make_bundle(library_root, frontmatter, with_notes=False)
        mark_partial(bundle, Stage.DESCRIBE)
        assert read_frontmatter(bundle).failed_stage is Stage.DESCRIBE

    def test_missing_artifacts_names_every_absentee(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, with_notes=False)
        missing = missing_artifacts(bundle)
        assert NOTES_NAME in missing
        assert any(name.endswith(DESCRIPTIONS_NAME) for name in missing)
        assert TRANSCRIPT_NAME not in missing

    def test_a_complete_bundle_reports_nothing_missing(
        self, library_root: Path, frontmatter: Frontmatter
    ) -> None:
        bundle = make_bundle(library_root, frontmatter, with_descriptions=True)
        assert missing_artifacts(bundle) == []
        mark_partial(bundle, Stage.NOTES)
        mark_complete(bundle)
        assert is_complete(bundle) is True
        assert read_frontmatter(bundle).failed_stage is None
