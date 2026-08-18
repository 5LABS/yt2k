"""Emit one Obsidian note per video, into a vault, from a finished bundle.

The bundle is the artifact; this is the *view* of it that belongs in a vault.
They are deliberately not the same thing.

## What goes in, and what stays out

In: the frontmatter, the TL;DR, and the chapter sections -- the synthesis, which
is small, hand-readable, and the reason anyone opens the note.

Out: `frames/` (~20 MB a video), `transcript.md`, and `descriptions.json`. Those
stay in the library at `~/knowledge/youtube/`. They are bulk, they are
regenerable from the URL, and a vault that carries them syncs gigabytes to every
device to hold material that gets skimmed once. The note links to them instead.

That split is the same generated-vs-authored line the vault's own `CLAUDE.md`
draws: this note lands in `raw/`, is owned by this generator, and may be deleted
and rebuilt at any time.

## Which frames cross the boundary, and how they are referenced

`![[image]]` embeds pull the file into Obsidian's view, and with the
`local-images-plus` plugin installed they can pull it into the *vault* -- one
citation dragging two hundred frames across the boundary this module exists to
maintain. The rule that follows is not "never embed", it is **embed only what
already lives in the vault**: an embed pointing at a vault-local copy is inert,
because there is nothing left for the plugin to localise.

So two populations of frame come across, both copied into `<note>-frames/`:

- the *model-curated* few the synthesis body cites inline, and
- a *sample* of the picking list, `frame_limit` frames spread evenly across the
  video's running time.

Anything not copied is referenced as an ordinary `file://` link to the bundle,
never as an embed. `frame_limit` -- not the embed syntax -- is the knob that
bounds how much the vault grows: the old default of 12 took the first twelve
frames chronologically, which on a 24-minute video meant the note illustrated
its opening minutes and nothing else.

`embed_frames=True` additionally forces embeds for frames that were *not*
copied in. It is off by default, and off is the right answer for any vault with
`local-images-plus` installed.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from yt2k.bundle import (
    DOCUMENT_NAMES,
    FRAMES_DIRNAME,
    NOTES_NAME,
    TRANSCRIPT_NAME,
    read_frontmatter,
    slugify,
)
from yt2k.describe import DESCRIPTIONS_NAME, read_descriptions
from yt2k.notes import FRAMES_HEADING, format_hhmmss
from yt2k.types import Frontmatter

__all__ = [
    "DEFAULT_FRAME_LIMIT",
    "VaultError",
    "VaultNote",
    "append_log",
    "has_ingest_entry",
    "note_path",
    "render",
    "tail_frames",
    "write_note",
]

LOG_NAME = "log.md"

#: Written once when `append_log` creates the file. Matches the vault
#: schema's log format (CLAUDE.md): append-only, one `##` entry per event.
_LOG_HEADER = (
    "# Log\n\n"
    "Append-only. `## [YYYY-MM-DD] <op> | <title>` — ops: `ingest-raw`,\n"
    "`ingest-wiki`, `query`, `lint`. A source with `ingest-raw` and no matching\n"
    "`ingest-wiki` is pending.\n"
)


#: Where video notes land inside the vault. Under `raw/` because this module
#: generates them: the vault's CLAUDE.md makes `raw/` read-only to humans and
#: agents alike, which is exactly the contract a regenerable file wants.
VAULT_SUBDIR = "raw/youtube"

#: How many picking-list frames the note samples, on top of the ones the
#: synthesis body cites. Every sampled frame is copied into the vault, so this
#: is the number that decides how large the vault gets: roughly 40-200 KB a
#: frame depending on the source resolution.
DEFAULT_FRAME_LIMIT = 50


def _file_uri(path: Path) -> str:
    """A `file://` URI for a path outside the vault.

    A plain absolute path in a markdown link does not do what it looks like it
    does in Obsidian: a leading `/` resolves from the *vault root*, so clicking
    `[Frames](/Users/...)` creates an empty stub note at that vault-relative
    path instead of opening the bundle. Found the hard way -- a stray
    `tmp/yt2k-real/.../frames.md` appeared in the vault the first time someone
    clicked one. `file://` URIs open in the system handler, which is the
    intent.
    """
    return path.as_uri()


class VaultError(Exception):
    """The bundle cannot be turned into a note."""


@dataclass(frozen=True)
class VaultNote:
    path: Path
    frames: int
    bytes_written: int


def note_path(vault: Path, frontmatter: Frontmatter) -> Path:
    """`<vault>/raw/youtube/<channel>/<title>-<id>.md`.

    Mirrors the library's own channel/video shape so the two stay legible side
    by side, and ends in the video id for the same reason `bundle_path` does:
    two videos on one channel can share a title, and the id is what makes the
    path a function of the video rather than of what else exists.
    """
    reference = frontmatter.meta.ref
    channel = slugify(reference.channel, fallback="unknown-channel")
    title = slugify(reference.title, fallback="untitled")
    return vault / VAULT_SUBDIR / channel / f"{title}-{reference.video_id}.md"


#: A body reference to a bundle frame: `](frames/t000412.jpg)` -- the shape
#: the notes stage writes when the chapter model embeds a frame it judged
#: relevant. These are the *model-curated* frames, a different population from
#: the full picking list.
_BODY_FRAME_REF = re.compile(r"\]\(frames/([^)/]+)\)")


def body_frame_names(body: str) -> list[str]:
    """The frame filenames the synthesis body actually references, in order."""
    seen: list[str] = []
    for name in _BODY_FRAME_REF.findall(body):
        if name not in seen:
            seen.append(name)
    return seen


def _evenly_spaced(items: list, limit: int) -> list:
    """At most `limit` items, spread across `items` rather than taken off the front.

    Taking a prefix of a chronological list samples the first `limit` seconds of
    the video, which is how a 24-minute talk ended up illustrated entirely by its
    intro. Spacing keeps both endpoints and everything between.
    """
    if limit <= 0:
        # Not "unlimited" -- the caller asked for none. Reading it the other way
        # is how `--frame-limit 0` would copy the whole pile into the vault.
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    span = len(items) - 1
    picked: list = []
    seen: set[int] = set()
    for step in range(limit):
        index = round(step * span / (limit - 1))
        if index not in seen:
            seen.add(index)
            picked.append(items[index])
    return picked


def tail_frames(bundle: Path, *, frame_limit: int, exclude: set[str] | None = None) -> list:
    """The picking-list frames the note samples, in order.

    `exclude` drops frames the synthesis body already cites -- those are copied
    and embedded inline, and repeating them in the tail spends vault bytes to say
    the same thing twice.

    `render` and `write_note` both call this and must agree on the result, so it
    is a pure function of the bundle and the limit.
    """
    skip = exclude or set()
    candidates = [
        description
        for description in read_descriptions(bundle)
        if description.on_screen_text.strip()
        and description.frame.path.name not in skip
        # A description whose frame is gone would render as an embed pointing at
        # a file `write_note` never managed to copy -- the broken-embed, phantom
        # graph-node failure this module already guards against for body frames.
        and (bundle / FRAMES_DIRNAME / description.frame.path.name).is_file()
    ]
    return _evenly_spaced(candidates, frame_limit)


def _split_notes(text: str) -> tuple[str, str]:
    """The document's frontmatter block and its body, minus the picking list.

    The `## Frames` section is dropped: it is a working surface for choosing
    which images matter, it is two thirds of the file, and it is meaningless in
    a vault that does not hold the images. What replaces it is a single link
    back to the bundle.
    """
    body = text
    if text.startswith("---"):
        closing = text.find("\n---\n", 3)
        if closing != -1:
            body = text[closing + len("\n---\n") :]
    cut = body.find(f"\n{FRAMES_HEADING}")
    if cut != -1:
        body = body[:cut]
    return body.strip(), ""


def render(
    bundle: Path,
    frontmatter: Frontmatter,
    *,
    embed_frames: bool = False,
    frame_limit: int = DEFAULT_FRAME_LIMIT,
    assets_dirname: str | None = None,
) -> str:
    """The note's markdown: frontmatter, synthesis, then pointers to the bundle."""
    notes_file = bundle / NOTES_NAME
    if not notes_file.is_file():
        raise VaultError(
            f"{bundle} has no {NOTES_NAME}; a bundle without synthesis is not "
            "something to publish into a vault"
        )
    body, _ = _split_notes(notes_file.read_text(encoding="utf-8"))
    body_names = set(body_frame_names(body))
    if assets_dirname is not None:
        # The body's frame references are bundle-relative and dangle in the
        # vault -- Obsidian resolves them against the note's own directory,
        # renders a broken embed, and pollutes the graph with phantom
        # `tXXXXXX.jpg` nodes. `write_note` copies the referenced frames in;
        # this points the references at those copies.
        body = _BODY_FRAME_REF.sub(
            lambda match: f"]({assets_dirname}/{match.group(1)})", body
        )

    meta = frontmatter.meta
    reference = meta.ref
    tags = ["source/youtube", f"channel/{slugify(reference.channel)}"]
    provenance = frontmatter.provenance

    head = [
        "---",
        f'title: "{reference.title}"',
        f'url: "{reference.url}"',
        f'channel: "{reference.channel}"',
        f"video_id: {reference.video_id}",
        f"duration_minutes: {round(meta.duration_seconds / 60)}",
        f"language: {meta.language}",
        f"upload_date: {meta.upload_date.isoformat()}",
        f"processed_at: {frontmatter.processed_at.isoformat()}",
        f"frames: {frontmatter.frame_count}",
        f"interpret_frames: {str(provenance.interpret_frames).lower()}",
        f"notes_model: {provenance.notes_model}",
        f"whisper_model: {provenance.whisper_model}",
        f'bundle: "{bundle}"',
        "generated: yt2k",
        "tags:",
        *[f"  - {tag}" for tag in tags],
        "---",
        "",
        "> [!info] Generated",
        "> Written by `yt2k` from the video below. The notes are a model synthesis of"
        " the transcript, not something I verified. The verbatim transcript and every"
        " kept frame stay in the bundle, outside this vault.",
        "",
        f"[Watch]({reference.url}) · "
        f"[Transcript]({_file_uri(bundle / TRANSCRIPT_NAME)}) · "
        f"[Frames]({_file_uri(bundle / FRAMES_DIRNAME)}) · "
        f"[Frame text]({_file_uri(bundle / FRAMES_DIRNAME / DESCRIPTIONS_NAME)})",
        "",
    ]

    tail = _frame_pointer(
        bundle,
        embed_frames=embed_frames,
        frame_limit=frame_limit,
        assets_dirname=assets_dirname,
        exclude=body_names,
    )
    return "\n".join(head) + body.strip() + "\n" + tail


def _frame_pointer(
    bundle: Path,
    *,
    embed_frames: bool,
    frame_limit: int,
    assets_dirname: str | None = None,
    exclude: set[str] | None = None,
) -> str:
    """A sample of the picking list, not the picking list itself."""
    descriptions = read_descriptions(bundle)
    if not descriptions:
        return ""
    sampled = tail_frames(bundle, frame_limit=frame_limit, exclude=exclude)
    lines = [
        "",
        "",
        "## Frames",
        "",
        f"{len(descriptions)} frames kept, in "
        f"[{bundle.name}/frames]({_file_uri(bundle / FRAMES_DIRNAME)}). "
        f"{len(sampled)} of them are sampled below, spread across the running "
        "time. The full picking list, with every frame's on-screen text, is in "
        f"the bundle's own `{NOTES_NAME}`.",
        "",
    ]
    for description in sampled:
        name = description.frame.path.name
        stamp = format_hhmmss(description.frame.timestamp)
        excerpt = " ".join(description.on_screen_text.split())[:90]
        if assets_dirname is not None:
            # Copied into the vault by `write_note`, so an embed here is inert:
            # local-images-plus has nothing left to localise.
            lines.append(f"- **{stamp}** — {excerpt}...")
            lines.append(f"  ![{stamp}]({assets_dirname}/{name})")
            continue
        # Still outside the vault. A link, unless the caller has explicitly
        # accepted the localisation risk.
        target = _file_uri(bundle / FRAMES_DIRNAME / name)
        link = f"![{stamp}]({target})" if embed_frames else f"[{stamp}]({target})"
        lines.append(f"- {link} — {excerpt}...")
    skip = exclude or set()
    inline = sum(1 for d in descriptions if d.frame.path.name in skip)
    remaining = len(descriptions) - len(sampled) - inline
    if remaining > 0:
        lines.append(f"- _...and {remaining} more in the bundle_")
    return "\n".join(lines) + "\n"


def write_note(
    bundle: Path,
    vault: Path,
    *,
    embed_frames: bool = False,
    frame_limit: int = DEFAULT_FRAME_LIMIT,
) -> VaultNote:
    """Render `bundle` into `vault` and return where it landed.

    Overwrites without asking: the note is generated, lives in `raw/`, and is
    reproducible from the bundle. Refusing to overwrite would leave a stale note
    beside a rebuilt bundle, which is the worse failure.
    """
    frontmatter = read_frontmatter(bundle)
    if frontmatter is None:
        raise VaultError(
            f"{bundle} has no readable frontmatter; nothing identifies the video "
            f"it came from. Expected one of {', '.join(DOCUMENT_NAMES)}."
        )
    target = note_path(vault, frontmatter)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Copy in both populations of frame -- the model-curated few the synthesis
    # body cites, and `frame_limit` more sampled across the picking list -- so
    # the note renders its images inside the vault. Vault-local copies keep
    # CLAUDE.md's rule intact (no embeds pointing *outside* the vault); the cost
    # is bounded by `frame_limit`, not by how many frames the bundle kept. The
    # assets directory is regenerable and owned by this generator, so it is
    # rebuilt from scratch each time: a stale frame beside a fresh note would
    # silently illustrate the wrong claim.
    notes_file = bundle / NOTES_NAME
    body_text = notes_file.read_text(encoding="utf-8") if notes_file.is_file() else ""
    referenced = body_frame_names(_split_notes(body_text)[0])
    sampled = tail_frames(
        bundle, frame_limit=frame_limit, exclude=set(referenced)
    )
    wanted = referenced + [d.frame.path.name for d in sampled]
    assets_dirname = f"{target.stem}-frames"
    assets_dir = target.parent / assets_dirname
    if assets_dir.is_dir():
        shutil.rmtree(assets_dir)
    copied = 0
    for name in wanted:
        source = bundle / FRAMES_DIRNAME / name
        if source.is_file():
            assets_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, assets_dir / name)
            copied += 1

    text = render(
        bundle,
        frontmatter,
        embed_frames=embed_frames,
        frame_limit=frame_limit,
        assets_dirname=assets_dirname if copied else None,
    )
    target.write_text(text, encoding="utf-8")
    return VaultNote(
        path=target,
        frames=frontmatter.frame_count,
        bytes_written=len(text.encode("utf-8")),
    )


# --------------------------------------------------------------------------- #
# The log
# --------------------------------------------------------------------------- #


def append_log(vault: Path, op: str, title: str, body: str, *, day: date) -> None:
    """Append one entry to `<vault>/log.md`, creating the file if absent.

    Gist format: `## [YYYY-MM-DD] <op> | <title>` with a short prose body.
    Append-only by design — this function never rewrites what is there, because
    the log is the one file whose value is that nothing edits it.

    `day` is explicit rather than `date.today()` so the pipeline stamps the
    ingest's own date and tests are deterministic.
    """
    log = vault / LOG_NAME
    if log.is_file():
        existing = log.read_text(encoding="utf-8")
        prefix = "" if existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
    else:
        vault.mkdir(parents=True, exist_ok=True)
        log.write_text(_LOG_HEADER, encoding="utf-8")
        prefix = "\n"
    entry = f"## [{day.isoformat()}] {op} | {title}\n\n{body.strip()}\n"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(prefix + entry)


def has_ingest_entry(vault: Path, video_id: str) -> bool:
    """Whether `log.md` already records an `ingest-raw` for this video.

    Keyed on the video id, not the title — titles change and repeat; the id is
    the identity (same reasoning as the skip guard, D24). `vault-sync` uses
    this to stay idempotent: re-emitting a note is safe, duplicating a log
    entry is noise forever, because nothing may ever rewrite the log.
    """
    log = vault / LOG_NAME
    if not log.is_file():
        return False
    # Split into entries so an `ingest-wiki` entry mentioning the id cannot
    # satisfy the check on someone else's `ingest-raw` heading.
    for chunk in log.read_text(encoding="utf-8").split("\n## ")[1:]:
        heading = chunk.splitlines()[0] if chunk else ""
        if "ingest-raw" in heading and video_id in chunk:
            return True
    return False
