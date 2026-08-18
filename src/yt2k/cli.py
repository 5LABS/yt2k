"""The command line: `ingest`, `status`, `retry-pending`, `refresh-stale`.

A thin shell over `pipeline` and `state`. Everything it knows about ordering,
failure handling and cost lives in those modules; this one parses flags, builds a
`Config`, renders results, and picks an exit code.

Two rules it does enforce, because they are properties of the *interface*:

**`--dry-run` spends nothing.** `pipeline.ingest` already returns before any
work when `cfg.dry_run` is set, but a dry run here also swaps in
`llm.RaisingClient`, which raises if it is called at all. One of those is a
promise and the other makes it structurally impossible to break -- and this is a
flag people reach for precisely when they are unsure what a command will cost.

**`retry-pending` resumes rather than restarting.** `open_queue` writes every
video up front (D26), so an entry with `failed_stage: None` is the *common*
shape -- a crash that recorded no failure, not an edge case. Resuming from what
the bundle actually contains is the only reading that makes such an entry
recoverable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from yt2k import TOOL_VERSION
from yt2k.bundle import read_frontmatter, stale_differences
from yt2k.config import ConfigError, load_config
from yt2k.llm import RaisingClient
from yt2k.pipeline import Runtime, ingest_video
from yt2k.pipeline import ingest as ingest_url
from yt2k.state import load_pending, rebuild_index
from yt2k.types import Config, IngestResult, RunReport, VideoRef
from yt2k.vault import DEFAULT_FRAME_LIMIT, append_log, has_ingest_entry
from yt2k.vault import write_note as vault_write_note

__all__ = ["app", "main"]

app = typer.Typer(
    name="yt2k",
    help="Turn YouTube videos into a local, searchable knowledge base.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
errors = Console(stderr=True)

_OUT = Annotated[
    Path | None,
    typer.Option("--out", help="Library root. Defaults to ~/knowledge/youtube."),
]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def _config(**overrides: Any) -> Config:
    """A `Config` from flags over file over defaults, or a clean exit.

    `None` overrides are dropped by `load_config`, so an unset flag inherits
    rather than clobbering the config file with a null.
    """
    try:
        return load_config(overrides={k: v for k, v in overrides.items() if v is not None})
    except ConfigError as exc:
        errors.print(f"[red]configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


def _dry_runtime() -> Runtime:
    """A runtime whose client raises if anything reaches for it."""
    return Runtime(client=RaisingClient())


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _render_run(report: RunReport) -> None:
    for result in report.succeeded:
        console.print(f"[green]ok[/green]      {result.ref.title}")
    for result in report.skipped:
        console.print(f"[dim]skipped[/dim] {result.ref.title} — {result.error or 'already done'}")
    for result in report.failed:
        stage = result.failed_stage.value if result.failed_stage else "unknown stage"
        errors.print(f"[red]failed[/red]  {result.ref.title} — at {stage}: {result.error}")
    console.print(
        f"\n{len(report.succeeded)} ok, {len(report.failed)} failed, "
        f"{len(report.skipped)} skipped in {report.duration}"
    )


def _exit_code(results: list[IngestResult]) -> int:
    """Non-zero when anything failed. Skips are not failures."""
    return 1 if any(not r.skipped and r.status is not None and r.error for r in results) else 0


def _stale_bundles(cfg: Config) -> list[tuple[Path, frozenset[str]]]:
    """Every indexed bundle whose semantic provenance differs from `cfg`."""
    current = cfg.provenance(TOOL_VERSION)
    stale: list[tuple[Path, frozenset[str]]] = []
    for bundle in sorted(rebuild_index(cfg.library_root).values()):
        differences = stale_differences(bundle, current)
        if differences:
            stale.append((bundle, differences))
    return stale


def _ref_of(bundle: Path) -> VideoRef | None:
    """The video a bundle came from, read back out of its own frontmatter."""
    frontmatter = read_frontmatter(bundle)
    return frontmatter.meta.ref if frontmatter is not None else None


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    url: Annotated[str, typer.Argument(help="A video or playlist URL.")],
    out: _OUT = None,
    dhash_threshold: Annotated[int | None, typer.Option("--dhash-threshold")] = None,
    interval: Annotated[int | None, typer.Option("--interval")] = None,
    description_model: Annotated[str | None, typer.Option("--description-model")] = None,
    notes_model: Annotated[str | None, typer.Option("--notes-model")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    vault: Annotated[
        Path | None,
        typer.Option("--vault", help="Obsidian vault to emit notes into."),
    ] = None,
) -> None:
    """Ingest a video or playlist into the library."""
    cfg = _config(
        library_root=out,
        vault_root=vault,
        dhash_threshold=dhash_threshold,
        sample_interval_seconds=interval,
        description_model=description_model,
        notes_model=notes_model,
        force=force,
        dry_run=dry_run,
    )
    report = ingest_url(url, cfg, runtime=_dry_runtime() if dry_run else None)
    _render_run(report)
    raise typer.Exit(code=_exit_code(report.results))


@app.command()
def status(out: _OUT = None) -> None:
    """What is outstanding: pending work, failures, and stale bundles."""
    cfg = _config(library_root=out)
    pending = load_pending(cfg.library_root)
    stale = _stale_bundles(cfg)

    if pending:
        table = Table(title="Pending", show_lines=False)
        table.add_column("video")
        table.add_column("stage")
        table.add_column("attempts", justify="right")
        table.add_column("error")
        for entry in pending:
            table.add_row(
                entry.ref.title,
                entry.failed_stage.value if entry.failed_stage else "queued",
                str(entry.attempts),
                entry.error or "",
            )
        console.print(table)
    else:
        console.print("[green]Nothing pending.[/green]")

    if stale:
        table = Table(title="Stale (built with different settings)")
        table.add_column("bundle")
        table.add_column("differs on")
        for bundle, differences in stale:
            table.add_row(bundle.name, ", ".join(sorted(differences)))
        console.print(table)
        console.print("\nRun [bold]yt2k refresh-stale[/bold] to reprocess them.")
    else:
        console.print("[green]No stale bundles.[/green]")


@app.command("retry-pending")
def retry_pending(out: _OUT = None) -> None:
    """Reprocess everything on the pending list, resuming where it stopped."""
    cfg = _config(library_root=out)
    pending = load_pending(cfg.library_root)
    if not pending:
        console.print("[green]Nothing pending.[/green]")
        return

    results: list[IngestResult] = []
    for entry in pending:
        # `failed_stage: None` is the crash case and the common shape. It is not
        # a reason to skip: `ingest_video` resumes from whatever the bundle
        # actually contains, which is the only record that survived.
        console.print(f"retrying {entry.ref.title}")
        results.append(ingest_video(entry.ref, cfg))

    for result in results:
        if result.error:
            stage = result.failed_stage.value if result.failed_stage else "unknown stage"
            errors.print(f"[red]failed[/red]  {result.ref.title} — at {stage}: {result.error}")
        else:
            console.print(f"[green]ok[/green]      {result.ref.title}")
    raise typer.Exit(code=_exit_code(results))


@app.command("refresh-stale")
def refresh_stale(
    out: _OUT = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Reprocess bundles built with different semantic settings (D21)."""
    cfg = _config(library_root=out, force=True, dry_run=dry_run)
    stale = _stale_bundles(cfg)
    if not stale:
        console.print("[green]No stale bundles.[/green]")
        return

    for bundle, differences in stale:
        console.print(f"[yellow]stale[/yellow]   {bundle.name} — {', '.join(sorted(differences))}")

    if dry_run:
        console.print(
            f"\n[dim]dry run: would reprocess {len(stale)} bundle(s), "
            "spending nothing[/dim]"
        )
        return

    results: list[IngestResult] = []
    for bundle, _ in stale:
        ref = _ref_of(bundle)
        if ref is None:  # pragma: no cover -- stale implies readable frontmatter
            errors.print(f"[red]unreadable[/red] {bundle}")
            continue
        results.append(ingest_video(ref, cfg))

    for result in results:
        if result.error:
            errors.print(f"[red]failed[/red]  {result.ref.title} — {result.error}")
        else:
            console.print(f"[green]ok[/green]      {result.ref.title}")
    raise typer.Exit(code=_exit_code(results))


@app.command("vault-sync")
def vault_sync(
    out: _OUT = None,
    vault: Annotated[
        Path | None,
        typer.Option("--vault", help="Obsidian vault to emit notes into."),
    ] = None,
    frame_limit: Annotated[
        int,
        typer.Option(
            "--frame-limit",
            help=(
                "Picking-list frames to sample into each note, on top of the "
                "ones the synthesis cites. Every sampled frame is copied into "
                "the vault, so this is what bounds how much the vault grows."
            ),
        ),
    ] = DEFAULT_FRAME_LIMIT,
) -> None:
    """Emit a vault note for every complete bundle. Backfill and repair.

    Idempotent: notes are regenerated in place (they are views, owned by this
    generator), but `log.md` entries are only appended for videos the log does
    not already record -- the log is append-only and duplicates would be noise
    forever.
    """
    cfg = _config(library_root=out, vault_root=vault)
    if cfg.vault_root is None:
        errors.print(
            "[red]no vault configured:[/red] pass --vault or set vault_root "
            "in the config file"
        )
        raise typer.Exit(code=2)

    bundles = rebuild_index(cfg.library_root)
    if not bundles:
        console.print("No complete bundles in the library.")
        return

    synced = 0
    logged = 0
    for video_id, bundle in sorted(bundles.items()):
        frontmatter = read_frontmatter(bundle)
        if frontmatter is None:  # pragma: no cover -- indexed implies readable
            errors.print(f"[red]unreadable[/red] {bundle}")
            continue
        note = vault_write_note(bundle, cfg.vault_root, frame_limit=frame_limit)
        synced += 1
        if not has_ingest_entry(cfg.vault_root, video_id):
            reference = frontmatter.meta.ref
            append_log(
                cfg.vault_root,
                "ingest-raw",
                reference.title,
                f"yt2k ingested {reference.url} (video id {video_id}). "
                f"Bundle: `{bundle}`. Vault note: `{note.path}`. "
                "Wiki pass pending.",
                day=frontmatter.processed_at.date(),
            )
            logged += 1
        console.print(f"[green]synced[/green]  {note.path.name}")
    console.print(f"\n{synced} note(s) written, {logged} log entr(ies) added")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
