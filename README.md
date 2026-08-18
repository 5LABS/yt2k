# yt2k

Turn YouTube videos into a local, searchable knowledge base.

Given a video or playlist URL, `yt2k` produces a per-video bundle: a verbatim
transcript in the source language, the visually distinct frames each described
and OCR'd into searchable prose, and a synthesized English notes document
anchored to the video's chapters.

The output is files on disk. What consumes them — a RAG pipeline, grep, your
editor — is deliberately left to you.

## Status

Implemented. Start with:

- **[DECISIONS.md](./DECISIONS.md)** — what was decided and why
- **[SPEC.md](./SPEC.md)** — output contract, pipeline stages, CLI surface
- **[PROMPTS.md](./PROMPTS.md)** — the three model calls, as reviewable text
- **[IMPLEMENTATION.md](./IMPLEMENTATION.md)** — build order, interfaces, tests
- **[CODE-REVIEW.md](./CODE-REVIEW.md)** — the adversarial review, and what it found
- **[SKILL.md](./SKILL.md)** — the agent wrapper (Claude Code, Codex, Cursor)

## How it works

```
URL ─▶ metadata ─▶ captions ─┐
                             ├─▶ whisper.cpp large-v3 ─▶ transcript.md
      audio ─────────────────┘         (captions steer the vocabulary)

      frames every 2s ─▶ perceptual-hash dedup ─▶ Sonnet 5 describes each
                                                          │
                        transcript + chapters + ───────────┴─▶ Opus 5 ─▶ notes.md
```

Transcription runs locally and is unmetered; only the frame descriptions and the
notes synthesis hit an API.

## Output

```
~/knowledge/youtube/<channel>/<video>/
├── notes.md          # TL;DR + chapter-anchored sections, English
├── transcript.md     # verbatim, source language, timestamped
└── frames/           # the frames that survived deduplication
```

Both markdown files carry frontmatter recording the models and thresholds that
produced them, so a later change to the pipeline can be re-run against exactly
the bundles it affects.

## Requirements

- Python 3.11+ (managed with [uv](https://docs.astral.sh/uv/))
- `ffmpeg`
- whisper.cpp with `large-v3` weights
- `ANTHROPIC_API_KEY`, or an `ant auth login` profile

## Usage

```sh
yt2k ingest https://www.youtube.com/watch?v=...     # one video
yt2k ingest https://www.youtube.com/playlist?list=... # a playlist
yt2k status                                         # pending, failed, and stale
yt2k retry-pending                                  # resume failed work
yt2k refresh-stale                                  # reprocess after a settings change
```

`--dry-run` on `ingest` and `refresh-stale` reports what would happen and
**spends nothing** — enforced by handing the run a client that raises if
anything reaches for it, not merely promised.

Re-running a playlist skips videos already completed and picks up only what is
new — failed and half-finished videos stay on the pending list until they
actually succeed.

## Development

```sh
uv sync                 # one venv for everything, dev dependencies included
uv run pytest           # the default suite
uv run ruff check src tests
```

**The default suite costs nothing and touches nothing.** `pytest` deselects two
markers: `api` (a real, billable Anthropic call) and `network` (the public
internet). Run them explicitly when you mean to:

```sh
uv run pytest -m api        # needs credentials; costs money
uv run pytest -m network    # needs the internet
uv run pytest -m slow       # needs whisper-cli / ffmpeg over real media
```

`tests/conftest.py` enforces the first of those rather than trusting it: for
every test not marked `api` it removes Anthropic credentials from the
environment and points the SDK's base URL at a closed port, so an accidental
real call fails in milliseconds instead of appearing on a bill.

### Fixtures

Frames, audio and video are **generated at test time** — no third-party media is
committed. The one exception is `tests/fixtures/ytdlp/*.json`, three saved
`yt-dlp -J` payloads captured once from the network so that metadata parsing can
be tested offline. Re-capture them with:

```sh
uv run python tests/fixtures/ytdlp/capture.py
```

See [tests/fixtures/README.md](./tests/fixtures/README.md) for what each fixture
is and, for the dedup fixtures, why they are constructed the way they are.

### Shared contracts

`src/yt2k/types.py`, `config.py` and `llm.py` are imported by every other module.
Treat them as an interface: if one of them looks wrong, say so rather than
editing it in passing. `tests/test_config.py` enforces SPEC's rule that every
configurable value appears in provenance and vice versa, by comparing the two
field sets — a knob added on one side only fails there.

No test calls the Anthropic API. `yt2k.llm` provides `FakeClient` (counts calls,
records their arguments and timing, can be told to fail on the *n*th) and
`RaisingClient` (fails if called at all), which is how the "spends nothing on
this path" assertions are made.
