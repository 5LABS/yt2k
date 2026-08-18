# Design decisions

Decided in a Q&A session on 2026-08-17, before any code was written. Each entry
records what was chosen and why, so a later change is a deliberate reversal
rather than an accident.

## Standing principle

**Time is not a constraint — long runs are fine. Quality wins.**
Applies to every speed/quality tradeoff in the pipeline. This is about *time*,
not *spend*: it does not override the cost-driven model split in D9.

---

### D1 — Endpoint: local markdown, with images
Output is files on disk, not an automatic push into a RAG pipeline. A transcript
you cannot eyeball before ingesting is a transcript you cannot debug. Images are
part of the deliverable, not text only.

### D2 — An image becomes a file + description + OCR
Each kept frame is saved *and* rendered as searchable prose. An image with no
text description is invisible to retrieval; keeping the file means you can still
look at the diagram once retrieval points you there. Deduplication is part of
the contract, not an option.

### D3 — "Significantly different" is decided by perceptual hash
Sample a frame every ~2s, dHash it, drop anything within N Hamming distance of
the last *kept* frame. Deterministic and free. The threshold is a tunable, not a
constant — slide decks and screencasts want different sensitivity. No LLM merge
pass.

### D4 — Both caption fetch and local transcription
Not a fallback ladder: do both. Engine is **whisper.cpp** (C/C++, Metal +
Core ML), chosen over faster-whisper for Apple Silicon throughput.

### D5 — Whisper output is the transcript; captions are a decoding prompt
Whisper gives punctuation, sentence boundaries and clean segment timings — what
makes a transcript chunk well. Its weak point is proper nouns and jargon, which
is exactly what a caption track fixes, so captions are fed in as the initial
prompt and then discarded.

### D6 — Two files per video
`notes.md` (synthesized) and `transcript.md` (verbatim, timestamped), ingested
independently. Amends D1: output is a per-video *bundle*, so each video gets its
own directory.

### D7 — Transcript in source language, notes normalized to English
A translated verbatim transcript is not verbatim, and whisper's translate mode is
weaker than its transcribe mode. But notes scattered across two languages split
the embedding space and make half the corpus invisible to any given query — so
the synthesized layer is normalized and the verbatim layer is not.

### D8 — Input is a single video or a playlist
Playlists are the natural unit for a knowledge base. Channel-wide ingestion is
excluded because its cost is bounded by nothing you chose. Requires a
skip-if-already-processed guard so re-running a playlist that gained one video
does not reprocess the rest.

### D9 — Model split by job
Per-frame description + OCR is high volume → `claude-sonnet-5`. The one-shot
notes synthesis → `claude-opus-5`. Cost levers: downsample frames before upload,
and cache the description system prompt.

### D10 — Output lands in a dedicated library root
`~/knowledge/youtube/<channel>/<video-slug>/`, with a per-invocation override.
One root to index, back up and grep. Explicitly not the current working
directory, which would scatter bundles into unrelated repos.

### D11 — Python CLI core plus an agent-skill wrapper
The pipeline's dependencies are native to Python — `yt-dlp`, `imagehash`/Pillow,
`pywhispercpp`, the Anthropic SDK are one import each, versus a subprocess and a
parser in any other stack. A `SKILL.md` wrapper makes it reachable from Claude
Code, Codex and Cursor. Build the CLI first; add the wrapper once flags settle.

### D12 — `notes.md` is a TL;DR header plus chapter-anchored sections
Chapter boundaries are author-provided segmentation and double as chunk
boundaries; each section carries a timestamp back to source. The TL;DR gives
retrieval one dense target for "what is this video about". When yt-dlp reports no
chapters, the model derives its own segmentation from the transcript.

### D13 — whisper `large-v3`
Best accuracy, strongest on German and on jargon. Speed is not a consideration.

### D14 — Retry once, then skip, keeping marked partials
A playlist must not die on one bad video. Transcription is the expensive stage
and runs first, so discarding a partial throws away correct work when a later
stage fails.

Two load-bearing details:
- A partial bundle **must not** satisfy the D8 skip guard. The guard checks a
  status field, not directory existence — otherwise every re-run silently skips
  exactly the videos that failed.
- Uncompleted work is **durable**, not an end-of-run summary. Failures and
  half-finished bundles persist across runs with their reason and the stage they
  died at.

### D15 — Rich frontmatter including pipeline provenance
Records the whisper model, description model, notes model, dHash threshold and
tool version that produced each bundle. The pipeline will be tuned; without
provenance, "was this built before or after that change?" is unanswerable and
the only safe answer is rebuilding everything.

---

## Spec-level decisions

### D16 — Shell out to `whisper-cli`, self-built
Not the `pywhispercpp` bindings. whisper.cpp emits structured JSON with
per-segment timings (`-oj`), so there is no fragile stdout parsing, and the
initial-prompt flag D5 depends on is guaranteed present rather than dependent on
what a binding version chose to expose.

Self-built rather than Homebrew, because **Core ML is not automatic**: Metal
comes free on Apple Silicon, but the Core ML encoder needs `WHISPER_COREML=1` at
build time plus conversion of the model to `.mlmodelc`. Core ML was part of the
stated reason for choosing whisper.cpp in D4, so the build that delivers it is
the one to use.

*Caveat:* whether Homebrew's bottle enables Core ML was **not verified** — the
formula body was not inspectable locally. The conclusion is inference from the
bottle being prebuilt. If someone confirms otherwise, revisit.

A Metal-only build is a valid degraded configuration; it is just slower, which
the standing principle accepts.

Still unresolved from this thread: whether to add a calibration CLI mode.

### D17 — A frame description is structured, and sees the transcript
Fields: prose `description`, verbatim `on_screen_text`, and `frame_type`. The
call also receives the transcript window at that timestamp, so the description
explains the frame's role instead of captioning it blind — "the retry path being
discussed at 12:04" rather than "a diagram with three boxes". OCR stays separate
from prose so slide text is searchable exactly. Enforced with structured
outputs, because the result is templated straight into markdown.

Accepted cost: a transcript window per frame roughly doubles input tokens on
this stage. Retention stays dHash's job — the model never vetoes a frame (D3).

### D18 — Notes are synthesized per chapter, then a TL;DR over the summaries
One Opus call per chapter with that chapter's transcript span and frames, then
one final call over the section summaries for the TL;DR. Quality lives in the
sections, and per-chapter calls get focused attention instead of diluting across
a two-hour video; failure is also granular.

Accepted cost: 8–15 Opus calls per video instead of one, and weaker
cross-chapter coherence than a single pass gives.

### D19 — Per-call retry with backoff; no per-call result cache
Individual frame and chapter calls retry with backoff; the video goes `partial`
only once a call exhausts its retries. Completed call results are **not**
persisted — a resumed run re-executes the whole failed stage.

Accepted cost, stated plainly: a late failure in an 80-call stage discards 79
successful calls. Chosen over per-call caching to avoid maintaining a second
cache layer with its own invalidation questions.

### D20 — Bounded-parallel frames, sequential videos
Frame calls fan out 4–6 at a time; videos run one after another. Transcription
is GPU-bound on Metal, so parallel videos would mean two half-speed
transcriptions plus double the disk churn. The bound matters more than the
parallelism — under D19, fanning out into a rate limit is expensive.

### D21 — Provenance drives a staleness report, never automatic reprocessing
`yt2k status` reports bundles whose *semantic* provenance differs from current
config; `yt2k refresh-stale` reprocesses exactly those. Automatic reprocessing
is rejected: a one-character threshold change must not silently re-spend money
across the library.

Requires splitting provenance into **semantic** fields (models, dHash
threshold, sample interval) and **recorded-only** fields (`tool_version`,
`processed_at`) — otherwise every patch release marks the whole library stale
and the report becomes noise.

---

## Amendments from the senior review (2026-08-17)

An independent review of the four documents found defects that the decision
record had not caught. Each amendment below either corrects a decision or adds
one the design turned out to need.

### D5 — AMENDED. The initial prompt is capped at 223 tokens
**The original decision was sound; its stated mechanism was not.** D5 assumed a
caption track could be handed to whisper wholesale. It cannot: whisper's decoder
reserves 223 positions for prompt conditioning, and over-length prompts are
**silently truncated from the front**. A 2-hour caption track is ~20,000 tokens,
so flattening delivered roughly its last 1% and discarded the rest, with no
error. The design would have shipped a feature that looked like it worked.

Verified against whisper.cpp source at `master` and tag `v1.9.2`, its `whisper.h`
documentation, and `whisper-cli --help` — not inferred from OpenAI's
implementation. Nothing was executed; no end-to-end measurement was made.

The amended mechanism: **extract a deduplicated vocabulary** (~30–50 terms,
budgeted at 150 tokens), pass it with **`--carry-initial-prompt`** so it survives
past the first ~80 seconds of speech, and never combine `--prompt` with
`--max-context 0`, which disables prompt assembly outright.

**D5's honest value is lower than assumed.** It is a bias, not a constraint, and
whisper.cpp tokenizes prompts by greedy longest-prefix matching rather than BPE
(upstream issue #1098) — on a representative technical vocabulary ~35% of terms
tokenize differently than the model was trained on, worst on the rare proper
nouns D5 exists to fix. That penalty is reasoned, not measured. M4's test is now
load-bearing: it answers whether D5 helps at all.

### D16 — AMENDED. Minimum whisper.cpp v1.8.1
`--carry-initial-prompt` shipped in v1.8.1 (October 2025). Earlier builds lack
it, and silently ignoring an unknown flag would degrade D5 back to the broken
behaviour above. The version is checked at startup and recorded in provenance.

### D22 — Frame descriptions are persisted as a bundle artifact
`frames/descriptions.json` holds every kept frame — timestamp, filename, type,
description, verbatim OCR — including `talking_head` frames and frames the notes
stage never embeds.

Without it, D2's promise ("saved *and* rendered as searchable prose") and D17's
promise (OCR "searchable exactly") were both unmet: descriptions existed only in
memory and reached disk solely at the synthesis model's discretion. It is also
what lets a video that failed during synthesis resume without re-paying for every
vision call. **It is a stage output, not the per-call cache D19 rejected** —
written once when the stage completes, so none of D19's invalidation questions
arise. `notes.md` stays the curated readable view over it.

### D23 — Media is fetched once, explicitly, and cleaned up
The pipeline sampled frames from a video file no stage produced. One yt-dlp
download per video capped at 1080p; audio extracted locally with ffmpeg rather
than downloaded twice; per-video temp directory deleted on **both** the success
and failure paths, without touching anything already persisted into the bundle.

### D24 — The skip guard resolves by `video_id`, not by path
Bundles live at `<channel>/<video>/`, and a channel rename or title edit changed
that path — so the guard missed and the video was reprocessed into a duplicate
bundle. `.state/index.json` maps video_id → bundle path; the slug path is
human-facing presentation only, and the index is rebuildable by scanning
frontmatter.

### D25 — Per-video frame spend is bounded
D8 rejected channel-wide ingestion because its cost was bounded by nothing the
user chose. Kept-frame count had the same property: a busy screencast can defeat
dHash and keep hundreds of frames, each a paid vision call. `max_kept_frames`
(default 300) marks the video `partial` rather than spending silently.

The default is a number chosen without data. It should be revisited alongside the
dHash calibration.

### D26 — `pending.json` is the full work queue, written up-front
It previously gained entries only when a failure was *recorded*, so a hard kill
mid-video left nothing behind and `status` never learned about it. Written at run
start, entries removed on success, so a crash leaves a resumable entry.

### D27 — dHash, named as such
The algorithm is dHash; the field was called `phash_threshold`. Thresholds are
not comparable across hash families, so provenance must name the algorithm it
used. Renamed to `dhash_threshold` throughout.

---

## Engine re-evaluation (2026-08-17) — D4 unchanged

Prompted by a survey of the mid-2026 on-device ASR landscape on Apple Silicon.
The engine was reconsidered from scratch and **stays whisper.cpp `large-v3`**.
Recorded so the next reader does not relitigate it from the same headline.

### The comparison that settled it

One number in that survey compares both engines on the same corpus:

| Engine | German FLEURS WER |
|---|---|
| **Whisper large-v3** | **4.30%** |
| Parakeet TDT 0.6b v3 (base) | 5.04% (NVIDIA eval) / ~5.9% (FluidAudio CoreML harness) |

Whisper is **more accurate on German than base Parakeet**. The widely-quoted
"Parakeet ≈5% German WER" is real but is not a quality upgrade — it is a modest
accuracy *loss* bought with a large speed gain (~110–220× real time vs whisper's
~40× on an M4 Pro).

### Why the rest of the landscape does not apply here

Every other advantage on offer is one this project's decisions already declined:

- **Speed** is the headline everywhere, and D13 says time is not a constraint.
  `large-v3` was already chosen over `large-v3-turbo` on exactly that basis.
- **Streaming, sub-200ms latency, diarization** — out of scope; this batch-processes
  downloaded files.
- **Apple SpeechAnalyzer** (~6.7% German) is worse than both *and* has no
  custom-vocabulary hints, which would remove D5's mechanism outright.
- **Licensing** — Whisper is MIT, Parakeet CC-BY-4.0 (attribution). Immaterial for
  a personal knowledge base, but MIT is the safer default.
- **Language coverage** — 99 vs Parakeet's 25 European languages. Free insurance.

### The one better number, and why it was not acted on

The German fine-tune `parakeet-primeline` reports **2.95%** average German WER.
That is lower than 4.30%, but the two are **not comparable**: 2.95% averages
Tuda-De and Common Voice, while 4.30% is FLEURS. Different corpora, as the survey
itself cautions.

Three further reasons to park rather than chase it: it ships in NeMo format and
needs a non-turnkey MLX/CoreML conversion; its license is unverified; and every
benchmark in this space — FLEURS, Common Voice, LibriSpeech — is **read speech**,
while this corpus is technical conference talks full of jargon and proper nouns.
Benchmark transfer to that is weak for every model in the table.

### Two useful confirmations

- whisper.cpp's v1.9.2 release line clears D16's ≥1.8.1 floor.
- Native Silero VAD has shipped since v1.7.6 — R8d's requested knob exists rather
  than being assumed.

### D16 footnote — the decision stands, its stated reason did not

D16 justified shelling out partly because the initial-prompt flag was "guaranteed
present rather than dependent on what a binding version chose to expose."
`pywhispercpp` 1.5.0 exposes both `initial_prompt` and `carry_initial_prompt`, so
that argument was wrong. D16 stands on the remaining grounds: the binding vendors
whisper.cpp pinned to a commit (so it lags upstream), and `transcribe.py` is
already built and tested against the CLI.

### What would reopen this

Wanting throughput over accuracy; ingesting beyond the 25 European languages; or
a German fine-tune benchmarked on **spoken technical content** rather than read
speech. `transcribe.py` returns a `Transcript` from behind a clean seam, so the
swap stays contained whenever one of those becomes true.

---

## Code-review fixes (2026-08-17)

Findings from the adversarial review in [CODE-REVIEW.md](./CODE-REVIEW.md),
worked in its ranked order. Findings 1, 2 and 7 were already fixed in
`pipeline.py` — written in parallel, without sight of the review — and were
verified rather than redone.

### F3 — `mark_complete` now requires the artifacts (was: enforced nothing)
`bundle.is_complete` reads `transcript.md` and nothing else, and `mark_complete`
flipped `status` on whatever was on disk. A bundle with no `notes.md` and no
`descriptions.json` became complete the moment anything called it.

SPEC's strongest sentence — no failure may produce a bundle the guard reads as
complete — was therefore enforced entirely by `pipeline.py`'s call ordering: one
caller, in another module, written by another author.

`REQUIRED_ARTIFACTS` and `missing_artifacts()` now live in `bundle.py`, and
`mark_complete` raises `BundleError` naming what is absent.
`descriptions.json` is additionally parsed, because a truncated write leaves a
file that exists and is worthless. **The module that owns completeness owns the
check.** Cost: three `is_file()` calls on the one path where being wrong is
unrecoverable. `pipeline.py` already routes a `finalize` failure to `partial`, so
a refusal degrades correctly rather than crashing a run.

### F4 — `effort` is now a recorded knob (was: an implicit constant)
`llm.py` sent no `output_config.effort`, so both models ran at the API default —
adaptive thinking at effort `high`. On the describe stage that is Sonnet 5 at the
expensive setting, ~300× per video, which takes back most of what D9's model
split was for.

The deeper problem was not the cost but the silence: effort changes what the
model produces, so it is a **semantic** provenance field, and it was recorded
nowhere. If Anthropic changed that default, every existing bundle would quietly
stop being reproducible and nothing would report it — exactly what provenance
exists to prevent.

`description_effort` and `notes_effort` are now `Config` fields with `Provenance`
counterparts, both semantic, threaded into `output_config` on every call.

**Both default to `"high"`, which is what the API already did.** This change
records the constant; it does not choose a new spend level. Lowering the describe
stage to `low` or `medium` is now a one-line config change that correctly stales
existing bundles — and it is a spend decision, so it stays the user's.

### F5 — one retry layer, not two (was: 9 attempts, not 3)
`anthropic.Anthropic()` was constructed with SDK defaults, and the SDK retries
408/409/429/5xx and connection errors twice *inside* the `messages.stream()` call
that `RetryingClient` also retries three times. A rate-limited frame call made up
to nine HTTP requests, with the outer backoff measured against attempts that
already contained the SDK's own waits.

D19 and D20 both reason explicitly about the cost of retrying into a rate limit,
so the real number matters. It was invisible because every retry test runs
against `FakeClient`, which has no nested layer — the suite was right about the
fake and wrong about production.

Now `anthropic.Anthropic(max_retries=0)`, with a test that monkeypatches the SDK
constructor and asserts it.

### F6 — the eviction test now uses speech, not silence
`test_the_prompt_still_steers_past_the_eviction_point` padded its clip with 90
seconds of **silence** and claimed that an un-carried prompt would have been
evicted by then. It would not have been: whisper's initial prompt is pushed out
of the rolling history by **decoded tokens**, not by elapsed time, and silence
decodes to approximately nothing. The test would have passed with
`--carry-initial-prompt` removed — worse than no test, because it is the only
assertion that proves the flag was set.

`media.spoken_wav` gained `seconds_of_speech_before`, which prepends real filler
speech carrying none of the vocabulary terms. Verified: it produces a 95-second
clip, comfortably past the ~80-second eviction point.

**Still unverified end to end.** All three whisper tests skip without
`whisper-cli`, which is not installed here, so "does D5 actually help?" remains
open. The fixture is now capable of answering it; nothing has.

### F9 — an unknown audio language no longer disables D5 silently
`metadata` records `"und"` when yt-dlp reports no language, which is common.
`select_caption_track` found no track whose primary subtag was `und`, returned
`None`, and whisper ran unbiased — no error, no warning, nothing in provenance
saying the prompt was absent. The whole D5 apparatus no-opped on those videos and
looked identical to working.

It now falls back to the `-orig` automatic track. That is a **match, not a
guess**: YouTube's `-orig` suffix marks the ASR track taken from the audio rather
than a machine translation of it, so it is in the audio's language by
construction. `None` is still the answer when there is no `-orig` track, because
then any choice really would be a guess.

### F10 — two tests stopped claiming more than they prove
Neither was deleted; both had their scope written down honestly.

`test_the_budget_is_enforced_before_a_single_vision_call` uses a local stand-in
for the describe stage, so it proves the *generator* refuses up front and nothing
about ordering elsewhere. The system-level property is `test_describe.py`'s,
which calls the real `describe_all`.

`test_generated_sections_contain_no_cross_references` runs the detector over
prose this test file wrote clean, round-tripped through a fake client that
returns it verbatim. It is a regression guard on the *assembly* path, not a check
on the prompt — no amount of prompt erosion could make it fail. The module
docstring said it was load-bearing; it now says which test actually is (the
`api`-marked one, deselected by default).

### F11 — the smaller things
- **Retry backoff is jittered.** Under D20 several frame calls run concurrently,
  so a shared rate limit trips them at the same instant; identical sleeps meant
  retrying in lockstep and failing together — one burst per attempt rather than a
  spread. Multiplicative jitter in [0.5, 1.5), injectable so delay assertions
  stay exact.
- **Frame timestamps are sanity-checked.** They are derived as `index * interval`,
  so a dropped or duplicated frame from the `fps` filter would shift every later
  timestamp by a growing offset — silently misaligning each frame's transcript
  window and its caption. `sample` now probes the video's duration and refuses a
  run whose last timestamp lands past the end. The probe is best-effort: a
  missing ffprobe does not fail a stage ffmpeg handled fine.
- **The heading search is bounded** to the first few lines. An unbounded `find`
  matched a heading quoted mid-paragraph and discarded everything before it.
- **A partial `prompt_versions` override no longer resets the others.** `_coerce`
  merged every table over the module defaults rather than over the accumulated
  value, so setting one prompt version silently reverted the rest — and since
  prompt versions are semantic, that would mark bundles stale for prompts nobody
  touched. Now each precedence layer merges over the one below it.
- **Not fixed:** frames and transcript segments outside every chapter are dropped
  from the notes. YouTube chapters tile, so this is theoretical; the one way to
  open a gap is `parse_chapters` dropping a zero-length chapter. Recorded rather
  than fixed because the fix (synthesising a covering chapter) invents structure
  the author did not write, which is the same objection that keeps the
  chapterless path refused.

---

## Still open

- **Whether to add a post-transcription proper-noun repair pass.** Raised by the
  R3 verification and deliberately **not** applied. Because D5's prompt steering
  is a weak bias with a hard 223-token ceiling, the more reliable route to the
  same goal is to align whisper's output against the caption track afterwards
  with an LLM and correct the names it got wrong — no length limit, and the
  pipeline already holds both inputs. It is a new pipeline stage and a real cost
  increase, so it needs an explicit decision rather than arriving as a "fix".
- Whether to add a **calibration CLI mode** (deferred by request).
- The **dHash threshold** and **frame downsample resolution** — empirical, not
  decidable from an armchair. They need one slide deck and one screencast.
  `max_kept_frames`' default of 300 belongs in the same experiment.
- Whether the two spend-related knobs (`max_kept_frames`, `media_max_height`)
  deserve CLI flags rather than config-file entries. Currently config-only.
- Four questions raised by writing the prompts, listed at the foot of
  [PROMPTS.md](./PROMPTS.md): the transcript-window size for the frame call,
  the missing prompt for deriving section titles on chapterless videos, whether
  very long chapters need splitting, and whether `on_screen_text` should be
  deduplicated across consecutive frames of the same slide.

---

## Judgment calls made without asking

- Frames are binaries: gitignored or LFS'd, never committed to an output repo.
- The pending-work list lives at `<library-root>/.state/pending.json`.
