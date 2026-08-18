# W3-b — Adversarial code review of `src/yt2k/` and `tests/`

Reviewed: 11 modules (~4,000 lines) and 14 test files (~7,000 lines) against
DECISIONS.md, SPEC.md, PROMPTS.md and IMPLEMENTATION.md. Suite run: 711 passed,
3 skipped (whisper-cli absent), 3 deselected (`api`/`network`). `pipeline.py`
does not exist yet.

---

## Verdict

**The parts are good. The whole does not yet work, and two of the gaps are in
the seams between modules rather than inside any of them.**

The invariants the design actually rests on are implemented and genuinely
tested: a partial bundle never reads as complete; the guard is keyed on
`video_id` and survives a slug rename; `pending.json` and `index.json` are
written temp-file-plus-rename and survive a simulated crash mid-write; the frame
budget raises rather than truncates; the describe stage writes its artifact once
and writes nothing at all when it dies partway; the cache warm-up releases on
first token rather than dispatch; no test can make a paid call, and `conftest.py`
enforces that rather than trusting it. The dedup drift fixture validates its own
drift property, which is the difference between a real test of the
last-kept-frame policy and one that passes under the wrong policy. The
Anthropic request shape is correct against the current API (`output_config.format`
with `json_schema`, streaming, `cache_control` on system, refusal checked before
`content` is read), and the cache minimums quoted in the docstrings (1024 Sonnet 5
/ 512 Opus 5) are right.

Against that: **nothing in the codebase puts the kept frame images into the
bundle**, and **the notes stage refuses to run on any video without chapters —
after the entire vision bill has been paid.** By `metadata.py`'s own account,
"yt-dlp reports `chapters: null` for most videos". So on today's code the
majority of inputs cost full price and produce a `partial` bundle with no notes,
and every bundle that *does* complete has a `frames/` directory that is either
empty or holds every sampled frame rather than the kept ones.

Neither is a bug in a module. Both are work nobody was assigned, and both are
invisible to a test suite where every module is tested alone.

Safe to build the CLI on top **after** findings 1–3. Findings 4–6 should be
closed before the first real playlist run, because they are the ones that cost
money quietly.

---

## Findings, ranked

### 1. Nothing copies the kept frames into the bundle — D2 is unmet (critical)

`frames.sample(video, interval, dest)` writes every sampled frame into `dest`.
`frames.dedup` returns a subset and deletes nothing. `describe.write_descriptions`
records `path.name` only. `notes` emits `![frame](frames/{filename})`. No
function anywhere in `src/yt2k/` copies a kept frame into `<bundle>/frames/` or
removes a dropped one.

Both available choices are wrong:

- Sample into `tmp_dir` — which is what `frames.py`'s own module docstring shows
  (`sample(video, cfg.sample_interval_seconds, tmp_dir)`) — and the images die
  with the temp directory. `descriptions.json` names files that do not exist and
  every image link in `notes.md` is dead. D2 ("each kept frame is saved *and*
  rendered as searchable prose") and D1 ("images are part of the deliverable")
  are both unmet, in a bundle that `is_complete` returns `True` for.
- Sample into `<bundle>/frames/` and the bundle keeps all ~1,800 sampled frames
  of a one-hour video instead of the ~47 kept ones, and `frame_count` in
  frontmatter contradicts the directory.

**Fix:** add `frames.persist(kept, dest) -> list[Frame]` that copies the kept
frames into `<bundle>/frames/` and returns re-pathed `Frame`s, called between
`enforce_budget` and `describe_stage`. Sampling stays in `tmp_dir`. Test it:
sample 8, keep 3, assert `frames/` holds exactly 3 files whose names match the
`descriptions.json` entries.

### 2. Chapterless videos fail at stage 9, after the whole vision bill (high)

`notes.segment_transcript` raises `SegmentationUnavailable`, always. That is the
right call — PROMPTS.md has no segmentation prompt and inventing one would ship
an unreviewed design under a `chapter/1` provenance stamp. The problem is
*where* the refusal lands.

`synthesize` is stage 9. By then the video has been downloaded, transcribed on
the GPU, sampled, deduped, and every kept frame has been through a paid Sonnet 5
call. `meta.chapters == []` is known for free at stage 3, before any of that.

So the default outcome for a majority of YouTube videos is: pay for up to 300
vision calls, then fail, then mark `partial`, then have `retry-pending` do it
again and fail identically. This is exactly the "spend money, then find out"
shape D25 exists to prevent — arriving through a different door, the same way
D25 said unbounded frame counts did.

**Fix:** export a predicate from `notes.py` (`can_synthesize(meta) -> bool`, or
have `segment_transcript`'s exception raised from a cheap `notes.precheck(meta)`)
and have the orchestrator call it immediately after `fetch_meta`. Fail the video
at `Stage.METADATA` with the same message, before the download. One line of
orchestration, and it turns a recurring bill into a recurring skip. Note this
also means `refresh-stale` and `retry-pending` stop re-spending on the same
videos every run.

### 3. `mark_complete` enforces nothing (high)

`bundle.is_complete` reads `transcript.md`'s frontmatter and nothing else.
`mark_complete` flips `status` to `complete` on whatever is on disk. A bundle
with no `notes.md`, no `frames/`, and no `descriptions.json` is complete the
moment someone calls `mark_complete` on it.

SPEC's strongest sentence — *"Under no circumstances does a failure produce a
bundle that the guard reads as complete"* — is therefore enforced entirely by
`pipeline.py`'s call ordering, in a file that does not exist yet and is being
written by someone who did not write `bundle.py`. IMPLEMENTATION.md asks for a
property test of exactly this invariant and puts it in M8, so today it is
guarded by nothing at all.

The module that owns completeness should own the check.

**Fix:** give `mark_complete` a required-artifacts check —
`transcript.md`, `notes.md`, `frames/descriptions.json` present and the last
parseable — and raise `BundleError` otherwise. It costs three `is_file()` calls
on the one path where correctness is unrecoverable, and it converts a whole
class of orchestration bug from silent to loud.

### 4. The describe stage runs Sonnet 5 with adaptive thinking at effort `high`, ~300× per video (medium-high)

`llm.AnthropicClient` sends no `output_config.effort` and no `thinking`. On both
Sonnet 5 and Opus 5 that means **adaptive thinking on, effort `high`** — the API
defaults. `max_tokens` (8192 structured / 16000 text) is bounding thinking *plus*
the answer, which `llm.py`'s docstring correctly notes.

D9 splits the models by job specifically because per-frame description is high
volume and should be cheap. Running the cheap model at the expensive setting on
the high-volume call takes most of that back, and prompt caching cannot offset
it — the cache is on ~700 input tokens of system prompt, while the spend here is
output-side thinking, at 300 calls a video.

`llm.py` is not wrong to refuse the knob — its docstring says so explicitly, and
correctly: *"If a stage needs `effort`, that is a `Config` change to raise, not a
parameter to slip in at this layer."* That Config change is now owed. And by
SPEC's own configuration rule it is owed twice over: effort changes what the
model produces, so it is a **semantic** provenance field, and today it is an
implicit constant recorded nowhere. If Anthropic changes the default, every
existing bundle silently stops being reproducible and nothing reports it — the
exact failure the provenance design exists to prevent.

**Fix:** add `description_effort` / `notes_effort` to `Config` and `Provenance`
(both semantic), thread them through `StructuredRequest` / `TextRequest` into
`output_config`, and default the describe stage to `low` or `medium`. The
existing `test_every_knob_has_a_provenance_counterpart_and_vice_versa` will keep
you honest for free. `test_no_sampling_effort_or_thinking_knob_is_sent` needs
updating deliberately when you do this — it currently asserts the absence.

### 5. The effective retry budget is 9 attempts, not 3 (medium)

`AnthropicClient.client` constructs `anthropic.Anthropic()` with defaults. The
SDK's own `max_retries` defaults to 2 — it retries 408/409/429/5xx and connection
errors internally, with its own backoff, *inside* the `messages.stream()` call
that `RetryingClient` then also retries three times. A rate-limited frame call
makes up to nine HTTP requests, not three, and the outer backoff schedule
(1s, 2s) is measured against attempts that already contain the SDK's own waits.

D19 and D20 both reason explicitly about the cost of retrying into a rate limit
("under D19, fanning out into a rate limit is expensive"), so the real number
matters. It is invisible in the suite because every retry test runs against
`FakeClient`, which has no nested layer — `test_retries_are_bounded_and_back_off`
asserts exactly 4 calls and is right about the fake and wrong about production.

**Fix:** `anthropic.Anthropic(max_retries=0)`. One layer, the one you wrote,
the one the tests describe.

### 6. The load-bearing `--carry-initial-prompt` test almost certainly cannot fail (medium)

`test_the_prompt_still_steers_past_the_eviction_point` builds a clip with **90
seconds of silence** in front of the proper noun and asserts the prompt still
bites. Its docstring claims "Without the flag this fails and the shorter test
above still passes."

That claim looks wrong. The initial prompt is evicted from whisper's rolling
text history by **decoded tokens**, not by wall-clock time — SPEC says so
("evicted by decoded speech after roughly 80 seconds"). Ninety seconds of
silence decodes to approximately nothing, so `prompt_past` never fills and
nothing is trimmed. The un-carried prompt would very likely still be present.
The test would pass with the flag removed, which makes it worse than no test:
IMPLEMENTATION.md calls this "the assertion that proves the flag is actually
set", and it is the only one.

To exercise eviction you need ~90 seconds of *speech* before the term, not
silence — `spoken_wav` can produce it by concatenating filler sentences ahead of
the target one.

Compounding this: all three `slow` whisper tests skip on any machine without
`whisper-cli`, including this one. **D5 has never been verified end to end.**
M4 calls that verification load-bearing rather than precautionary, and it is
still outstanding.

### 7. `pending.json` will accumulate a permanent entry per skipped video (medium)

`open_queue` is specified (IMPLEMENTATION M8) to be called with "the whole
resolved work list" — stage 1's output, *before* the stage 2 guard filters it —
and `clear_entry` is called "as each one completes". A video the guard skips
never completes, so its entry is never cleared.

Re-run a 200-video playlist that gained one video and `yt2k status` reports 199
outstanding videos forever, and `retry-pending` tries to reprocess all of them.
That inverts D8's entire purpose. `state.py` is not wrong — `open_queue` is
deliberately additive and its tests are good — but the contract handed to
`pipeline.py` produces this by default.

**Fix (pipeline author):** either call `open_queue` with the post-guard work
list, or call `clear_entry` on a guard hit as well as on completion. Prefer the
first; it also keeps `pending.json` meaning "outstanding work" rather than
"videos we looked at".

### 8. `attempts` is a lifetime counter, but D14's "retry once" is per-run (medium)

`record_failure` increments `attempts`, and `open_queue` deliberately preserves
it across runs (correctly — it is a record of what happened). But D14 says a
video is retried **once within a run** before being skipped. An orchestrator that
implements that as `if entry.attempts >= 2: skip` gets it right in run 1 and
permanently wrong afterwards: a video with `attempts: 1` from last week is
skipped after a single failure today, and once it reaches 2 `retry-pending` will
never attempt it again.

Nothing in `state.py` distinguishes lifetime attempts from this-run attempts, and
no test covers the multi-run case.

**Fix:** track the per-run count in the orchestrator's own memory and leave
`attempts` as the durable audit number. Say so in `PendingEntry`'s docstring so
the next reader does not make the same inference.

### 9. D5 is silently off whenever yt-dlp reports no `language` (medium)

`metadata.py` records `UNKNOWN_LANGUAGE = "und"` when the payload carries no
language — which is common. `select_caption_track` then finds no track whose
primary subtag is `und` and returns `None`, so no vocabulary prompt is built and
whisper runs unbiased. No error, no warning, nothing in provenance says the
prompt was absent. The whole D5 apparatus — a SPEC section, a 223-token budget,
a version gate on the binary — no-ops on those videos and looks identical to
working.

There is a cheap correct answer the code declines to take: YouTube's
`-orig`-suffixed automatic track is *by construction* in the audio's language.
`select_caption_track` already ranks `-orig` above its siblings; when
`audio_language` is unknown it could select the `-orig` track outright instead of
returning `None`. That is a match, not a guess.

(Minor, related: `select_caption_track`'s docstring says it returns `None` "when
the audio language is unknown", but `primary_language("und")` returns `"und"`,
which is truthy — the `None` comes from finding no candidate, not from the
documented branch. It works by accident on real payloads.)

### 10. Two tests read as coverage and prove nothing (low-medium)

- `tests/test_frames.py::test_the_budget_is_enforced_before_a_single_vision_call`
  defines its own local `describe_stage()` that is not the real one. It proves
  `enforce_budget` raises — already covered three tests above — and says nothing
  about ordering anywhere in the system. (The equivalent in `test_describe.py`
  does call the real `describe_all`, so the property *is* covered; this one is
  just noise that reads like a second guarantee.)
- `tests/test_notes.py::test_generated_sections_contain_no_cross_references` runs
  a regex over `SECTION_BODIES` — prose the test file itself wrote to be clean —
  round-tripped through a fake client that returns it verbatim. It asserts that a
  hard-coded string passes a check written against that string. The file's
  docstring lists it as one of four "load-bearing" tests and says self-containment
  is "the first instruction to erode when a prompt is edited"; nothing here would
  detect that erosion. The only real check is the `api`-marked test, which is
  deselected by default. Downgrade the docstring's claim, or drop the fake-client
  version and keep the detector test plus the `api` one.

### 11. Smaller things

- **No jitter in `RetryingClient` backoff.** Five concurrent frame calls that 429
  simultaneously sleep for identical intervals and retry in lockstep, three
  times, then all fail together. `base_delay * 2**(n-1) * random.uniform(0.5, 1.5)`
  is the fix. `retry-after` is also parsed nowhere.
- **`frames.sample` derives timestamps from `index * interval`,** not from
  ffmpeg. If the `fps` filter ever drops or duplicates a frame — variable frame
  rate, a non-zero container start time — every subsequent timestamp is wrong by
  a growing offset, silently, and that offset propagates into the transcript
  window each frame is described against and into the captions in `notes.md`.
  Nothing cross-checks the last timestamp against `meta.duration_seconds`. A
  one-line sanity assert would catch the pathological case.
- **`notes._ensure_heading` truncates at the first occurrence of the heading
  string anywhere in the response,** not just at the start. Prose that quotes its
  own heading mid-paragraph loses everything before it. Unlikely; cheap to bound
  to the first few lines.
- **A `prompt_versions` CLI override discards the config file's entries.**
  `_coerce` merges the override over `DEFAULT_PROMPT_VERSIONS`, not over the
  file's already-merged value, so a flag that sets one prompt version silently
  reverts the others to defaults. Only reachable from a CLI that exposes the
  knob, which none does yet.
- **Frames and transcript segments outside every chapter are dropped from the
  notes** (`frames_for` / `chapter_transcript` are half-open per chapter, and
  nothing covers the gaps). YouTube chapters tile, so this is theoretical — but
  `metadata.parse_chapters` drops zero-length chapters, which can open a gap that
  did not exist in the payload.

---

## What is fine, stated plainly

`bundle.py` and `state.py` are the strongest work here and their tests are the
strongest tests. The malformed-input matrix (truncated block, truncated
provenance, unparseable YAML, unknown status, contradictory status, undecodable
bytes, a directory where a file should be) is thorough and every case resolves
toward redoing work. `test_slug_drift` is the assertion a path-keyed guard would
fail and it is written correctly. The atomicity tests monkeypatch `os.replace`
and assert on both the surviving content and the absence of temp files.

`media.py`'s teardown coverage is complete: success, download failure, exception
at transcribe, exception at frames, body-deleted-the-directory — with the bundle
digested before and after each time. The one-download assertion counts
invocations rather than inferring.

`frames.dedup` implements the last-kept-frame rule and the fixture that proves
it validates its own drift property before the test runs. `test_dedup_drops_a_frame_exactly_at_the_threshold_boundary`
covers the off-by-one that would otherwise be invisible.

`describe_all`'s warm-up gate is right and `FakeClient.warm_up_respected` is a
real discriminator — `test_llm.py` proves it by showing it fails on an
unstaggered fan-out. Cancelling the fan-out when the warm-up call fails
non-retryably is a genuine cost saving nobody asked for.

The config↔provenance symmetry test compares derived sets and the exemptions are
declared in production code with a second test asserting the location exemptions
are actually `Path`-typed. That is SPEC's rule implemented as SPEC describes it.

The prompt constants are compared against PROMPTS.md character for character and
guarded by a digest pinned to the version string. `notes.synthesize` refuses to
run when the provenance it was handed disagrees with the prompts it ships.

The Anthropic integration is correct against the current API. `output_config`
with `{"format": {"type": "json_schema", "schema": ...}}` is the right shape (not
the deprecated `output_format`); the schema uses only supported constructs and
sets `additionalProperties: false`; refusal and `max_tokens` are checked before
`content` is read; `on_first_token` fires on the first `content_block_delta`;
`claude-sonnet-5` and `claude-opus-5` are valid IDs; the cache minimums in the
docstrings are correct, and PROMPTS.md's warning that a ~700-token system prompt
will not cache on Sonnet 5 is accurate and honestly flagged rather than papered
over with filler.

---

## Could not verify

- **The three `slow` whisper tests** — no `whisper-cli` on this machine, so
  `--carry-initial-prompt`, the version gate against a real binary, and the
  D5-actually-helps question are all unverified by execution. Finding 6 is
  reasoning about eviction semantics from SPEC and whisper.cpp's documented
  behaviour, not a measurement.
- **The `api`-marked tests** — whether prompt caching engages on a ~2.8 kB system
  prompt, and whether a real chapter call produces the heading format. Both are
  correctly marked and correctly deselected.
- **The `network` test** and real yt-dlp behaviour: whether `--no-playlist` plus
  `--flat-playlist` behaves as `resolve.py`'s docstring describes on today's
  yt-dlp, and whether `_downloaded_file`'s stem-match survives every merge path.
  The reasoning in both docstrings is sound; only the captured fixtures were
  checked.
- **Anything about `pipeline.py`**, which does not exist. Findings 1, 2, 3, 7 and
  8 are all obligations that land on it, and none of them is written down
  anywhere it will be read.
