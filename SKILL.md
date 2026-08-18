---
name: yt2k
description: Turn a YouTube video or playlist into a local, searchable knowledge base — verbatim transcript, deduplicated frame descriptions with OCR, and synthesized English notes. Use when the user wants to ingest, transcribe, or take notes from a YouTube URL, asks what is pending or stale in their video library, or wants to reprocess bundles after changing a setting.
---

# yt2k

Ingests a YouTube video or playlist into `~/knowledge/youtube/` as one directory
per video: `transcript.md` (verbatim, source language), `notes.md` (English,
chapter-anchored), and `frames/` with `descriptions.json`.

Transcription runs locally on whisper.cpp and is unmetered. **Frame descriptions
and notes call the Anthropic API and cost money** — roughly one Sonnet call per
kept frame (capped at 300) plus 8–15 Opus calls per video.

## Commands

```sh
yt2k ingest <URL>              # a video or a playlist; it detects which
yt2k status                    # what is pending, failed, or stale
yt2k retry-pending             # resume everything outstanding
yt2k refresh-stale             # reprocess bundles built with older settings
```

Useful flags:

- `--dry-run` on `ingest` and `refresh-stale` — reports what would happen and
  **spends nothing**. It is enforced, not promised: a dry run is handed a client
  that raises if anything reaches for it.
- `--out DIR` — a different library root.
- `--force` — reprocess a video the guard would skip.
- `--dhash-threshold N`, `--interval SECONDS` — frame sampling and dedup.

## When to reach for which

**"Get me notes from this video"** → `yt2k ingest <URL>`. Re-running a playlist
is safe and cheap: completed videos are skipped by video id, so only new ones
cost anything.

**"What happened to that playlist?"** → `yt2k status`. Failures stay on the
pending list until they actually succeed; a crashed run leaves a resumable entry
rather than vanishing.

**"It failed partway"** → `yt2k retry-pending`. It resumes from what each bundle
already contains — a video that failed at the notes stage does not re-pay for
transcription or for its vision calls.

**"I changed a model / threshold / prompt"** → `yt2k status` names the stale
bundles and what differs; `yt2k refresh-stale` reprocesses exactly those. Run it
with `--dry-run` first to see the size of the bill.

## Before running it for real

Check the cost first on anything longer than a short clip:

```sh
yt2k ingest <URL> --dry-run
```

A playlist ingests sequentially and a long video can take a while — transcription
is deliberately accuracy-first (`large-v3`), not speed-first.

## Things worth knowing

- **Videos without chapters are refused before the download**, because the
  segmentation prompt for them does not exist yet. The refusal is deliberate and
  costs nothing; do not work around it by inventing chapters.
- **Notes are always English**, whatever the video's language. The transcript
  stays verbatim in the source language. There is no flag for this.
- **A partial bundle is never treated as done.** If a run fails, the video stays
  outstanding — the guard reads a status field, not directory existence.

## Requirements

`ffmpeg`, `yt-dlp`, a self-built `whisper-cli` (≥ v1.8.1) with `large-v3`
weights, and `ANTHROPIC_API_KEY` or an `ant auth login` profile. See the repo's
`README.md` for setup and `SPEC.md` for why the whisper build needs doing by
hand.
