# yt2k — technical specification

Derived from [DECISIONS.md](./DECISIONS.md). Where this document and that one
disagree, DECISIONS.md wins and this document is wrong.

## Purpose

Turn a YouTube video — or a playlist of them — into a local, inspectable,
retrieval-ready bundle: a verbatim transcript, a set of deduplicated frames each
rendered as searchable prose, and a synthesized notes document.

## Non-goals

- No automatic ingestion into a vector store. The output is files; what consumes
  them is a separate concern (D1).
- No channel-wide ingestion (D8).
- No translation of the verbatim transcript (D7).

## Prerequisites

| Dependency | Purpose | Notes |
|---|---|---|
| `ffmpeg` | audio extraction, frame sampling | already installed |
| `yt-dlp` | metadata, captions, video download | Python dependency |
| whisper.cpp + `large-v3` weights | transcription | self-built, see below; weights fetched separately |
| `ANTHROPIC_API_KEY` | frame descriptions, notes synthesis | or an `ant auth login` profile |

### whisper.cpp setup (D16)

The tool **shells out to the `whisper-cli` binary** rather than using Python
bindings. Two reasons: whisper.cpp emits structured JSON with per-segment
timings (`-oj`), so there is no fragile stdout parsing, and the initial-prompt
flag that D5 depends on is guaranteed present rather than dependent on what a
binding version chose to expose.

**Build it yourself.** Homebrew ships a bottled `whisper-cpp`, but a prebuilt
bottle almost certainly lacks Core ML — that requires `WHISPER_COREML=1` at
build time plus a separate model conversion step. *This was not verified;* it is
inference from the bottle being prebuilt. If someone confirms brew enables Core
ML, this section should change.

Setup is therefore three steps, and the spec owes each of them a real procedure:

1. Clone and build whisper.cpp with Metal **and** Core ML enabled.
2. Fetch the `large-v3` GGML weights (brew does not download models either).
3. Convert the model to `.mlmodelc` for the Core ML encoder.

Metal alone comes free on Apple Silicon; Core ML is the part that needs
deliberate work. A Metal-only build is a valid degraded configuration — it just
runs slower, which under the standing principle is acceptable.

The binary path is configurable; the tool verifies it exists and reports a clear
fatal error if not (see Failure taxonomy).

**Minimum version: whisper.cpp v1.8.1** (October 2025). Earlier builds lack
`--carry-initial-prompt`, which the captions stage depends on — and an unknown
flag is not something to leave to chance. The tool checks the binary's version at
startup and records it in provenance as `whisper_binary_version`.

### The initial-prompt budget (D5)

D5 feeds the caption track to whisper as an initial prompt to bias decoding
toward the video's jargon and proper nouns. **That prompt has a hard ceiling of
223 tokens**, and everything about this stage follows from it.

Verified against whisper.cpp's source at `master` and tag `v1.9.2`, its
`whisper.h` field documentation, and `whisper-cli --help`:

- Whisper's text decoder has 448 positions and reserves exactly half for prompt
  conditioning; one is the `<|startofprev|>` marker, leaving **223 usable
  tokens**. This is structural to the model, identical across all sizes, and
  cannot be raised — `--max-context` can only lower it.
- **Over-length prompts are silently truncated from the front.** No error, no
  warning, no non-zero exit on the default path. The failure mode looks exactly
  like success.
- A 2-hour caption track is on the order of 20,000 tokens. Flattening it into the
  prompt means whisper reads roughly **1% of it, from the wrong end**.

Three rules follow:

1. **Extract a vocabulary; never flatten caption text.** The captions stage emits
   a deduplicated list of proper nouns, jargon and identifiers, ordered by
   frequency or rarity rather than first appearance, because the budget binds.
   Measured cost is ~4.4 tokens per comma-separated term, so the budget buys
   roughly 30–50 terms. Term lists run ~2.9 characters per token, so the familiar
   "4 characters per token" rule under-counts proper nouns by about a third —
   budget at 3 chars/token or overflow silently.
2. **Pass `--carry-initial-prompt`, and budget ~150 tokens, not 223.** Without
   it the prompt sits at the front of the rolling history and is evicted by
   decoded speech after roughly 80 seconds — so on any real video it steers the
   opening and nothing else. With it, the prompt is re-prepended to every window.
   The cost is that it comes out of the same 223-token budget first, so spending
   all of it leaves zero room for cross-window conditioning and degrades
   punctuation and style continuity. ~150 tokens leaves usable headroom.
3. **Never combine `--prompt` with `--max-context 0`.** The whole prompt-assembly
   block is gated on `n_max_text_ctx > 0`, so `-mc 0` disables the initial prompt
   entirely, with no diagnostic. It is commonly recommended as an
   anti-hallucination measure, which makes this an easy accident.

The flag is `--prompt`. There is no `--initial-prompt` alias.

**What D5 actually buys, stated honestly.** A vocabulary bias, not a constraint —
whisper's own documentation is explicit that a prompt does not override the
model's comprehension of the audio. Two things further weaken it in whisper.cpp
specifically: it tokenizes prompts by greedy longest-prefix matching rather than
real BPE (upstream issue #1098, open since 2023), so on a representative
technical vocabulary about **35% of terms tokenize differently than the model was
trained on** — worst on exactly the rare proper nouns this exists to fix. The
size of that penalty is unmeasured inference, not a benchmark. Treat D5 as a
modest bias worth having, and verify empirically that it helps (see M4's test).

---

## Output contract

### Bundle layout

```
~/knowledge/youtube/<channel-slug>/<video-slug>/
├── notes.md          # synthesized, English, chapter-anchored
├── transcript.md     # verbatim, source language, timestamped
└── frames/
    ├── descriptions.json   # every kept frame: description, OCR, type
    ├── t000412.jpg
    └── t001938.jpg
```

Library root defaults to `~/knowledge/youtube/`, overridable per invocation (D10).
The directory path is human-facing presentation only — nothing keys off it. The
identity of a bundle is its `video_id` (see State and resume).

### Frontmatter

Both `notes.md` and `transcript.md` carry the same YAML block (D15). `status` is
the field the skip guard reads — never directory existence (D14).

**`transcript.md`'s frontmatter is authoritative for `status`.** It is written
first and exists whenever there is anything to skip; `notes.md` is absent in
every bundle that failed before synthesis, so a guard reading it would treat
those bundles as unprocessed. `notes.md` carries the same block for
self-containedness, and if the two ever disagree, `transcript.md` is right.

```yaml
---
title: "..."
video_id: "dQw4w9WgXcQ"
url: "https://www.youtube.com/watch?v=..."
channel: "..."
upload_date: 2026-03-14
duration_seconds: 2714
language: de              # detected source language
chapters:                 # empty when yt-dlp reports none
  - { start: 0,    title: "Intro" }
  - { start: 184,  title: "Architecture" }
frame_count: 47
processed_at: 2026-08-17T14:22:05Z
status: complete          # complete | partial
failed_stage: null        # set when status is partial
provenance:
  tool_version: "0.1.0"
  whisper_model: "large-v3"
  whisper_binary_version: "1.9.2"  # ≥ 1.8.1 required (--carry-initial-prompt)
  vocabulary_token_budget: 150     # of whisper's hard 223-token ceiling
  description_model: "claude-sonnet-5"
  notes_model: "claude-opus-5"
  interpret_frames: false            # frames are OCR'd, not described
  description_effort: high            # low|medium|high|xhigh|max
  notes_effort: high
  dhash_threshold: 8
  sample_interval_seconds: 2
  transcript_window_seconds: 30   # window handed to each frame call
  media_max_height: 1080          # download cap, see stage 5
  max_kept_frames: 300            # per-video spend bound
  max_concurrent_calls: 5         # LLM fan-out within a video
  prompt_versions:        # see PROMPTS.md
    frame: "frame/1"
    chapter: "chapter/1"
    tldr: "tldr/1"
---
```

### `notes.md`

TL;DR section, then one section per chapter (D12):

```markdown
## TL;DR
<dense summary — the one high-signal chunk>

## [00:03:04] Architecture
<summary of what is said in this chapter>

![frame](frames/t000412.jpg)
**Frame at 00:04:12** — <description written by the vision model>
**Text in frame** — <OCR>
```

Sections are the intended chunk boundaries. Always English, regardless of the
video's language (D7). When there are no chapters, the synthesis stage segments
the transcript itself and emits synthetic section headings with timestamps.

Timestamps are written `HH:MM:SS` everywhere — in headings, in frame captions
and in `transcript.md`. `MM:SS` is ambiguous past one hour and does not line up
with the `t<HHMMSS>` frame filenames.

### `transcript.md`

Verbatim, in the source language, whisper segment timings preserved:

```markdown
**[00:04:12]** Wir schauen uns jetzt die Architektur an.
```

### `frames/descriptions.json`

The complete record of the describe stage: **every** kept frame, including
`talking_head` frames and any other frame the notes stage will not embed.

```json
{
  "frames": [
    {
      "timestamp": "00:04:12",
      "filename": "t000412.jpg",
      "frame_type": "diagram",
      "description": "prose: what this frame shows and why it matters here",
      "on_screen_text": "verbatim OCR — empty string if none"
    }
  ]
}
```

Three reasons it exists rather than living only in memory:

- **D2 and D17 are otherwise unmet.** D2 promises every kept frame is saved
  *and* rendered as searchable prose, and D17 promises OCR is searchable
  exactly. `notes.md` embedding is curated — incidental frames are omitted,
  `talking_head` frames are never embedded, and OCR is quoted only where it
  matters — so without this file most of the vision output that was paid for
  never reaches disk, and exact-match OCR search depends on what the synthesis
  model chose to quote.
- **It is the resume input for the synthesis stage.** A video that fails during
  synthesis keeps its descriptions and re-runs only the Opus calls.
- **It makes a notes-only prompt change cheap.** Rewriting `chapter/N` no longer
  means re-paying for every frame call.

`notes.md` stays curated as it is: the JSON is the complete record, the notes are
the readable view over it.

**This is a stage output, not the per-call cache D19 rejected.** It is written
once, when the describe stage completes successfully — not incrementally as each
call returns. A stage that dies halfway writes nothing and is re-run in full, so
none of D19's invalidation questions arise.

---

## Pipeline

Stages run in order per video. Each stage records completion so a resumed run
skips what already succeeded (D14).

| # | Stage | Output | Notes |
|---|---|---|---|
| 1 | **Resolve** | work list | `yt-dlp -J` on a video or playlist URL |
| 2 | **Guard** | filtered work list | look each `video_id` up in `.state/index.json`; drop entries whose bundle has `status: complete` |
| 3 | **Metadata** | frontmatter fields | title, channel, duration, chapters, upload date |
| 4 | **Captions** | vocabulary list | subtitle track → deduplicated term list, ~150 tokens; prefer a track matching the audio language; discarded after stage 6 |
| 5 | **Fetch media** | video + audio in a temp dir | one yt-dlp download capped at 1080p, then local ffmpeg audio extraction (see below) |
| 6 | **Transcribe** | `transcript.md` | whisper.cpp `large-v3` over the extracted audio; vocabulary passed via `--prompt` with `--carry-initial-prompt` |
| 7 | **Sample + dedup** | `frames/` | ffmpeg frame every 2s from the downloaded video → dHash → keep only frames beyond the Hamming threshold from the last kept frame; abort the video if more than `max_kept_frames` survive |
| 8 | **Describe** | `frames/descriptions.json` | one `claude-sonnet-5` call per kept frame; cached system prompt |
| 9 | **Synthesize** | `notes.md` | segment the transcript if the video has no chapters, then per-chapter `claude-opus-5` calls, then one TL;DR call over the section summaries (see below) |
| 10 | **Finalize** | `status: complete` | write frontmatter to both files, add the bundle to `.state/index.json`, remove the pending entry |

Stage 6 is the expensive one and runs before any network-dependent LLM stage —
this ordering is why partials are kept rather than discarded.

### Media fetch contract (stage 5)

Frames and audio come from **one** download.

- **One yt-dlp call per video**, capped at **1080p** by default
  (`media_max_height`, configurable, recorded in provenance as a semantic
  field — the frames a 480p source yields are not the frames a 1080p source
  yields, and OCR on a slide is exactly where that shows).
- **Audio is extracted locally with ffmpeg** from that file. There is no second
  download: pulling the audio stream separately means fetching the same video
  twice and gives whisper nothing the local extraction does not.
- The file lands in a **per-video temp directory outside the library root**, so
  a half-finished download is never mistaken for bundle content.
- The temp directory is **deleted on both the success and the failure path** —
  in a cleanup that runs whatever the outcome, not only when the video
  completes. Otherwise a playlist that fails partway leaves tens of gigabytes
  behind. Deletion is scoped to the temp directory and must never touch anything
  already persisted into the bundle (`transcript.md`, `frames/`).

**Accepted cost:** a run resuming at transcribe or sample re-downloads, because
the media it needed is gone. A run resuming at describe or later does not — by
then `transcript.md` and `frames/` are on disk and no stage looks at the video
again. Keeping multi-gigabyte files around across runs to cover the first case is
the worse trade: bandwidth is cheap, and unlike the LLM calls it is not billed
per attempt.

### Per-video frame budget (stage 7)

Dedup bounds nothing by itself. A busy screencast — scrolling code, a moving
cursor, an animated UI — clears the Hamming threshold on almost every sample and
can keep hundreds of frames, each of which is a paid vision call in stage 8. That
is the same unbounded-cost property D8 rejected channel ingestion for, arriving
through a different door.

So: **`max_kept_frames`, default 300**, configurable, semantic provenance field.
If more frames survive dedup than that, the video is marked `partial` with
`failed_stage: frames` and an error naming both the count and the limit — before
a single vision call is made. Failing loudly with the numbers in hand is the
point: the user can raise the threshold, raise the cap, or skip the video, and
either way finds out before the money is spent rather than after.

At the default sample interval this is roughly a 10-minute video in which every
single sample differs — well past anything a slide deck or a normal talk
produces, and squarely in the range where the dedup threshold is the thing that
actually wants tuning.

### Frame description contract (stage 8)

Each kept frame gets one `claude-sonnet-5` call that receives the frame image
**and the transcript window covering that timestamp** — ±30 s by default
(`transcript_window_seconds`) — so the description explains the frame's role
rather than captioning it blind. The window is a semantic provenance field:
widen or narrow it and the descriptions change, which is the definition of a
bundle worth rebuilding. The default is a starting point, not a measurement;
DECISIONS lists the right window size as still open.

Output is enforced with structured outputs (`output_config.format`) — the call
runs unattended dozens of times per video and its result is templated straight
into markdown, so a malformed response must not be able to corrupt the file.

```json
{
  "description": "prose: what this frame shows and why it matters here",
  "on_screen_text": "verbatim OCR — exact, not paraphrased; empty string if none",
  "frame_type": "slide | code | diagram | ui | talking_head | other"
}
```

- `on_screen_text` is kept separate from `description` so slide and code text is
  searchable exactly rather than paraphrased into uselessness.
- `frame_type` drives rendering: `talking_head` frames are described but not
  embedded in `notes.md`; the rest are. Every frame is written to
  `descriptions.json` regardless — rendering choices do not decide what is
  recorded.
- The model does **not** decide whether a frame is kept. Retention is dHash's
  job and stays deterministic (D3).

When the last call returns, the stage writes `frames/descriptions.json` with one
entry per kept frame. The stage is not complete until that file is on disk.

**Known cost:** carrying a transcript window per frame roughly doubles input
tokens on this stage, working against D9's reason for using the cheaper model
here. Prompt caching on the system prompt offsets part of it. If it proves too
expensive, dropping the transcript window is the fallback.

### Notes synthesis contract (stage 9)

Generated per chapter, not in one pass (D18).

0. **Segmentation, when the video has no chapters.** yt-dlp reports no chapters
   for most videos, so the model derives its own segmentation from the
   transcript and those synthetic segments become the units for step 1. This
   happens **here, at the top of stage 9** — not during metadata. Segmentation
   reads the transcript, and the transcript does not exist until stage 6.
   Videos that do have chapters skip this step.
1. **One `claude-opus-5` call per chapter**, receiving that chapter's transcript
   span and the entries from `descriptions.json` whose timestamps fall inside
   it. Produces one `## [HH:MM:SS] Title` section. Output language is English
   regardless of the video's language (D7).
2. **One final `claude-opus-5` call** over the assembled section summaries,
   producing the TL;DR header. It reads the summaries, not the raw transcript —
   a summary of summaries is the right input for it.
3. Sections are concatenated in chapter order under the TL;DR.

The stage's input is `frames/descriptions.json`, read from disk rather than
carried over in memory. That is what makes it independently resumable: a run
that died in synthesis, or a prompt rewrite that only touches `chapter/N`,
re-runs stage 9 alone and re-pays for no vision calls.

`talking_head` frames are described in stage 8 but not embedded here (D17) —
they are in `descriptions.json` either way.

**Tradeoffs accepted:** roughly 8–15 Opus calls per video instead of one, and
weaker cross-chapter coherence than a single pass would give. Bought in exchange
for focused per-section attention and granular retry — a failed chapter is a
retryable unit, not a lost document.

### Concurrency (D20)

- **Frame description calls run bounded-parallel** within a video. Starting
  bound: 4–6 concurrent, recorded in provenance as `max_concurrent_calls`
  (default 5). It is recorded-only, not semantic — fan-out changes how fast a
  bundle is built, never what it contains.
- **Videos are processed sequentially.** Transcription is GPU-bound on Metal, so
  parallel videos mostly means two half-speed transcriptions plus double the
  disk churn — contention for almost no gain.
- Chapter synthesis calls may run bounded-parallel on the same basis as frames;
  the TL;DR call is necessarily serial after them.

The bound matters more than the parallelism. Under D19 an exhausted retry costs
the whole stage, so aggressive fan-out into a rate limit is expensive.

**Cache warm-up ordering.** The first frame call of a video is fired alone; the
fan-out starts once its first token has arrived. A cached system prompt only
becomes readable after the response that wrote it begins streaming, so an
unstaggered first batch of five all miss the cache and all pay to write it. One
serialized call at the head of the stage buys cache hits for every call behind
it — the caching D9 counts on as a cost lever does not happen for free.

### Frame timestamps

Frame filenames encode their timestamp (`t<HHMMSS>.jpg`) so a frame can always be
traced to a point in the video and to the transcript segment covering it.

---

## State and resume

Two files under `<library-root>/.state/`, both derived and both rebuildable.

### `pending.json` — the work queue

**Written up-front, when a run starts, with one entry per video in the resolved
work list.** Entries are removed as videos complete. It is a queue of outstanding
work, not a log of recorded failures.

That distinction is the whole point. If entries were only added when a failure is
*handled*, a hard kill — `SIGKILL`, a dead battery, a full disk — would write
nothing at all, and the video it was halfway through would be invisible to both
`status` and `retry-pending`. Writing the queue first means the crash case is the
default case: the entry is already there, so anything not removed is by
definition unfinished.

```json
{
  "entries": [
    {
      "video_id": "dQw4w9WgXcQ",
      "url": "https://...",
      "bundle_path": "some-channel/some-video/",
      "failed_stage": null,
      "error": null,
      "attempts": 0,
      "last_attempt_at": null
    },
    {
      "video_id": "9bZkp7q19f0",
      "url": "https://...",
      "bundle_path": "some-channel/another-video/",
      "failed_stage": "describe",
      "error": "429 rate_limit_error",
      "attempts": 2,
      "last_attempt_at": "2026-08-17T14:22:05Z"
    }
  ]
}
```

The failure fields are null until something fails: the first entry is queued or
interrupted, the second failed and was recorded. `bundle_path` is relative to the
library root.

Rules:

- The file is rewritten after every video, so an interrupted run is resumable.
- A video is retried **once** within a run before being skipped (D14).
- A skipped video leaves its partial bundle in place with `status: partial` and
  `failed_stage` set.
- `yt2k retry-pending` reprocesses only the entries in this file, resuming each
  at its `failed_stage` — or from the beginning when it is null, which is what a
  crashed video looks like.
- Entries are removed on successful completion, never silently.

### `index.json` — `video_id` → bundle path

```json
{
  "dQw4w9WgXcQ": "some-channel/some-video/"
}
```

**The skip guard resolves by `video_id`, through this index.** It does not derive
a path from the current channel and title and look to see what is there. A
channel rename or a title edit changes the slug path; a guard keyed on that path
would miss, and re-ingest the whole playlist into a second set of duplicate
bundles at the new slugs. `video_id` is the only identifier YouTube does not let
change.

- Written when a bundle reaches `status: complete` (stage 10). Partials are not
  indexed — the guard must not skip them (D14).
- The slug path stays **presentation only**. It is a human-readable place to put
  files, and nothing keys off it.
- The index is a **cache, not a source of truth**. If it is missing or corrupt it
  is rebuilt by walking the library root and reading `video_id` and `status` from
  each `transcript.md`'s frontmatter. Frontmatter is the record; losing
  `.state/` costs a directory scan, never a re-ingest.

---

## CLI surface

```
yt2k ingest <URL> [--out DIR] [--dhash-threshold N] [--interval SECONDS]
                  [--description-model M] [--notes-model M]
                  [--force] [--dry-run]

yt2k retry-pending [--out DIR]
yt2k status [--out DIR]          # pending, failed, and stale bundles
yt2k refresh-stale [--out DIR] [--dry-run]
```

`<URL>` is a video or a playlist; the tool detects which (D8). `--force`
reprocesses bundles the guard would otherwise skip.

There is no `--notes-lang`. Notes are English, full stop (D7) — every prompt in
PROMPTS.md hard-codes it and provenance records no notes language, so the flag
promised something the pipeline does not do. Normalizing the synthesized layer to
one language is the decision, not a default to be overridden per invocation.

## Configuration

Flags override a config file at `~/.config/yt2k/config.toml`, which overrides the
defaults recorded in DECISIONS.md. Not every configurable value gets a flag — the
ones tuned per run do; the rest live in the config file.

### The provenance symmetry rule, and its two exemptions

Every value that appears in `provenance` must be configurable, and every
configurable value must appear in `provenance` — **except** for two named
categories. The original rule was stated absolutely and is false as written; that
was found when it was first implemented as a test.

- **Location fields** are configurable but never recorded: `library_root`,
  `whisper_binary`, `whisper_model_path`. These say *where a thing lives*, not
  *what the pipeline did*. Recording them would pin a bundle's provenance to one
  machine's filesystem layout, so that moving the whisper binary would mark the
  entire library stale.
- **Derived fields** are recorded but not configurable: `whisper_binary_version`.
  It is read off the binary at startup, not chosen.

Both categories are declared in production code next to the fields they exempt,
not in the test — a hand-maintained exemption list in a test rots silently. The
symmetry test compares programmatically-derived sets, and a second test asserts
every location exemption is genuinely `Path`-typed, so a future non-path knob
cannot be parked in that category to make the first test pass.

### Semantic vs. recorded fields (D21)

Provenance fields are split into two classes, declared in config:

- **Semantic** — changing one means existing bundles were built differently
  enough to be worth rebuilding: `whisper_model`, `description_model`,
  `notes_model`, `interpret_frames`, `description_effort`, `notes_effort`,
  `dhash_threshold`,
  `sample_interval_seconds`,
  `transcript_window_seconds`, `media_max_height`, `max_kept_frames`,
  `vocabulary_token_budget`, and every entry in `prompt_versions`. A prompt rewrite changes output quality as much as
  a model swap does, so it marks bundles stale on the same terms. The last three
  earn their place the same way: the window changes what the descriptions say,
  the height cap changes what the frames look like and what OCR can read off
  them, and the frame cap changes which videos got a complete set of frames at
  all.
- **Recorded only** — captured for the audit trail but never marks a bundle
  stale: `tool_version`, `processed_at`, `max_concurrent_calls`,
  `whisper_binary_version`. Fan-out affects how long a bundle took, not what is
  in it. The whisper binary version is a deliberate judgment call the other way:
  a whisper.cpp upgrade *can* change transcription output, but treating it as
  semantic would stale the entire library on every routine `git pull` of an
  upstream dependency — the exact noise this split exists to prevent. It is
  recorded so a suspicious transcript can be traced to the build that made it.

Without this split every patch release would mark the whole library stale, and
the staleness report becomes noise you learn to ignore.

## Staleness (D21)

A bundle is **stale** when any *semantic* provenance field differs from the
current effective config.

- `yt2k status` reports stale bundles alongside pending and failed ones.
- `yt2k refresh-stale` reprocesses exactly those, honouring `--dry-run`.
- Staleness **never triggers automatic reprocessing.** A one-character change to
  a threshold must not silently re-spend money across the whole library — the
  tool notices, the user decides.

## Module layout

```
src/yt2k/
├── cli.py            # typer entry point
├── config.py         # defaults, config file, provenance record
├── resolve.py        # URL → work list (yt-dlp -J)
├── metadata.py       # frontmatter assembly
├── captions.py       # subtitle fetch → vocabulary prompt
├── media.py          # yt-dlp video fetch, ffmpeg audio extraction, temp-dir lifecycle
├── transcribe.py     # whisper.cpp wrapper → transcript.md
├── frames.py         # ffmpeg sampling + dHash dedup + frame budget
├── describe.py       # per-frame vision calls → frames/descriptions.json
├── notes.py          # segmentation + notes synthesis
├── bundle.py         # bundle paths, frontmatter read/write, status guard
└── state.py          # pending.json, index.json
```

## Failure taxonomy

| Class | Example | Behavior |
|---|---|---|
| Permanent, per-video | private video, no audio stream | record, skip, do not retry |
| Transient, per-video | 429, 5xx, network reset | retry once, then record and skip |
| Transient, per-call | one frame or chapter call 429s | retry that call with backoff (D19) |
| Partial-stage | a call exhausts its retries | keep partial, record `failed_stage` |
| Budget, per-video | kept frames exceed `max_kept_frames` | keep partial, record `failed_stage: frames`, spend nothing on vision |
| Fatal | bad library root, missing ffmpeg | abort the whole run with a clear message |

Whatever the class, the per-video temp directory from stage 5 is removed on the
way out.

### LLM call retry (D19)

Individual frame and chapter calls retry with backoff. The video is only marked
`partial` once a call exhausts its retries.

**Completed call results are not persisted.** A resumed run re-executes the whole
failed stage, re-paying for calls that had already succeeded. This was chosen
deliberately over per-call result caching — the cost is accepted in exchange for
not maintaining a second cache layer with its own staleness and invalidation
questions.

**Consequence to keep in view:** a late failure in a frame stage of 80 calls
discards 79 successful ones. This makes rate-limit pressure expensive, which is
why concurrency stays conservative.

`frames/descriptions.json` does not change this and is not a hole in it. It is
written once, when the describe stage has fully succeeded, so a stage that dies
at call 79 leaves no partial file and is re-run whole. What it buys is the
boundary *between* stages: a failure in synthesis no longer re-pays for frames.

Under no circumstances does a failure produce a bundle that the guard reads as
complete.

## Open items

- **DEFERRED** — a calibration CLI mode to settle the two empirical values
  below by measurement rather than guess.
- Core ML is **not** automatic. Metal comes free on Apple Silicon, but the
  Core ML encoder needs the model converted to `.mlmodelc` and a build compiled
  with Core ML support. The prerequisites section owes a real procedure here.
- Default dHash threshold and sample interval need calibration against a real
  slide deck and a real screencast. The values in this document are starting
  points, not measurements. The same goes for `max_kept_frames` and the
  transcript window size.
- Frame downsampling before upload is a stated cost lever (D9) but no target
  resolution has been chosen. This is a separate knob from `media_max_height`:
  that one caps what is downloaded and therefore what is sampled, this one caps
  what is sent to the vision model.
