# Implementation plan

Build order, module interfaces, and what "done" means at each step.

[SPEC.md](./SPEC.md) says what the finished system does. This says how to reach
it, in what order, and how you know a step actually works.

## Build order principle

**The build order runs against the pipeline order.** Stage 1 is the first thing
that executes at runtime and roughly the last thing worth building, because
`bundle.py` and `state.py` define the guard and resume semantics that every
other module has to respect. Retrofitting a status guard into eight modules that
already write files their own way is the expensive mistake available here.

So: the invariants first, then the cheap deterministic stages, then the slow
local one, then the paid ones, then orchestration.

Milestones M1–M5 need no API key and cost nothing beyond bandwidth. That is
deliberate — more than half the system can be built and tested before the first
billable call.

Stages are referred to here by name (`describe`, `notes`, …) rather than by the
numbers in SPEC.md's pipeline table. The names are what `failed_stage` actually
stores, and they do not shift when a stage is inserted.

---

## Shared types

Defined in `yt2k/types.py`, imported everywhere. Frozen dataclasses; no dicts
crossing module boundaries.

```python
class Stage(StrEnum):
    RESOLVE = "resolve"; METADATA = "metadata"; CAPTIONS = "captions"
    MEDIA = "media"; TRANSCRIBE = "transcribe"; FRAMES = "frames"
    DESCRIBE = "describe"; NOTES = "notes"; FINALIZE = "finalize"

class BundleStatus(StrEnum):
    COMPLETE = "complete"; PARTIAL = "partial"
    # No third member for "absent". read_status returns BundleStatus | None,
    # so a missing bundle cannot be confused with a recorded state.

class FrameType(StrEnum):
    SLIDE = "slide"; CODE = "code"; DIAGRAM = "diagram"
    UI = "ui"; TALKING_HEAD = "talking_head"; OTHER = "other"

@dataclass(frozen=True)
class VideoRef:
    video_id: str; url: str; title: str; channel: str

@dataclass(frozen=True)
class Chapter:
    start: int; end: int; title: str          # seconds

@dataclass(frozen=True)
class VideoMeta:
    ref: VideoRef; upload_date: date; duration_seconds: int
    language: str; chapters: list[Chapter]     # empty list, never None

@dataclass(frozen=True)
class Segment:
    start: float; end: float; text: str

@dataclass(frozen=True)
class Transcript:
    language: str; segments: list[Segment]

@dataclass(frozen=True)
class Frame:
    timestamp: float; path: Path       # serialised relative to the bundle

@dataclass(frozen=True)
class FrameDescription:
    frame: Frame; description: str
    on_screen_text: str; frame_type: FrameType

@dataclass(frozen=True)
class Provenance:
    tool_version: str; whisper_model: str
    whisper_binary_version: str        # recorded only, see SPEC's rationale
    vocabulary_token_budget: int       # semantic
    description_model: str; notes_model: str
    dhash_threshold: int; sample_interval_seconds: int
    max_kept_frames: int; max_video_height: int
    transcript_window_seconds: int; frame_concurrency: int
    prompt_versions: dict[str, str]

    SEMANTIC_FIELDS: ClassVar[frozenset[str]]   # D21
    # Semantic: the models, dhash_threshold, sample_interval_seconds,
    # max_kept_frames, max_video_height, transcript_window_seconds, and every
    # prompt_versions entry. Recorded only: tool_version, and frame_concurrency
    # — concurrency changes throughput, not output. (processed_at is on
    # Frontmatter and is recorded only for the same reason.)

@dataclass(frozen=True)
class Frontmatter:
    meta: VideoMeta                    # supplies title, video_id, url, channel, …
    frame_count: int
    processed_at: datetime
    status: BundleStatus
    failed_stage: Stage | None         # set iff status is PARTIAL
    provenance: Provenance

    # Nested here, flattened on write to the YAML shape in SPEC.md. One source
    # of truth for the metadata fields beats copying eight of them.

@dataclass(frozen=True)
class PendingEntry:
    ref: VideoRef; bundle_path: Path
    failed_stage: Stage | None         # None while queued, and after a crash
    error: str | None                  #   that recorded no failure
    attempts: int                      # 0 for a freshly queued entry
    last_attempt_at: datetime | None

@dataclass(frozen=True)
class Config:
    library_root: Path
    whisper_binary: Path               # the whisper-cli executable, ≥ v1.8.1
    whisper_model: str                 # "large-v3" — the name in provenance
    whisper_model_path: Path           # the weights on disk
    vocabulary_token_budget: int       # 150, of whisper's hard 223 ceiling
    description_model: str; notes_model: str
    dhash_threshold: int; sample_interval_seconds: int
    max_kept_frames: int               # 300 (D8's cost bound, applied per video)
    max_video_height: int              # 1080
    transcript_window_seconds: int     # 30
    frame_concurrency: int             # 4–6 (D20)
    prompt_versions: dict[str, str]
    force: bool; dry_run: bool         # per-invocation; never in provenance

    def provenance(self, tool_version: str) -> Provenance

@dataclass(frozen=True)
class IngestResult:
    ref: VideoRef; bundle: Path
    status: BundleStatus | None        # None when skipped — nothing ran
    failed_stage: Stage | None
    error: str | None
    skipped: bool                      # guard hit: neither success nor failure

@dataclass(frozen=True)
class RunReport:
    results: list[IngestResult]
    started_at: datetime; finished_at: datetime
    # Counts are derived from `results`, never stored. Two places to update is
    # one place to forget.
```

`Config` mirrors SPEC's configuration section: every field except the two
per-invocation flags has a provenance counterpart, which is SPEC's "every
configurable value appears in provenance" rule written as code. `provenance()`
is the only place that mapping lives, and a test comparing the two field sets is
what stops a knob being added on one side only.

---

## M1 — Bundle and state

**No network. No API key. Build this first.**

```python
# bundle.py
def bundle_path(root: Path, channel: str, title: str, video_id: str) -> Path
def read_status(bundle: Path) -> BundleStatus | None      # None if no bundle
def is_complete(bundle: Path) -> bool                     # path-level primitive
def is_processed(root: Path, video_id: str) -> bool       # the D8 guard
def is_stale(bundle: Path, current: Provenance) -> bool    # D21, semantic only
def write_frontmatter(bundle: Path, fm: Frontmatter) -> None
def mark_partial(bundle: Path, failed: Stage) -> None
def mark_complete(bundle: Path) -> None

# state.py — everything under <root>/.state/
def resolve_bundle(root: Path, video_id: str) -> Path | None   # index.json
def record_bundle(root: Path, video_id: str, bundle: Path) -> None
def rebuild_index(root: Path) -> dict[str, Path]               # scan frontmatter

def open_queue(root: Path, work: list[tuple[VideoRef, Path]]) -> None
def load_pending(root: Path) -> list[PendingEntry]
def record_failure(root: Path, ref: VideoRef, bundle: Path,
                   stage: Stage, error: str) -> None
def clear_entry(root: Path, video_id: str) -> None
```

**The guard resolves by `video_id`, not by path.** `.state/index.json` maps
video_id → bundle path; `is_processed` looks the video up there and asks
`is_complete` about whatever path comes back. The slug path is human-facing
presentation only. A channel rename or a title edit changes the path but not the
id, so the guard still hits and the video is not reprocessed into a second
bundle. `record_bundle` runs when a bundle completes.

The index is a cache, not the record of truth — the frontmatter is. A missing or
corrupt index must be rebuildable by scanning bundles for their `video_id`, and
`rebuild_index` is what every read path falls back to rather than failing.

**`pending.json` is the full work queue, written up-front.** `open_queue` writes
an entry for every video in the run before any work starts; `clear_entry` removes
one on successful completion. That ordering is the whole point: a hard kill
mid-video leaves the entry on disk with no `failed_stage`, so `status` and
`retry-pending` still know about it. Recording only failures would mean a
crash — the case most likely to lose work — records nothing.

**Done when:** a test suite proves the invariants directly.

- A bundle with `status: partial` returns `False` from `is_complete` — the
  single most important assertion in the codebase. If this breaks, re-runs
  silently skip exactly the videos that failed (D14).
- A bundle with no frontmatter, truncated frontmatter, or unparseable YAML is
  treated as incomplete, never as complete. Fail toward redoing work.
- **Slug drift is handled.** Write a complete bundle, then change the channel
  name and the title so `bundle_path` computes a different directory, and assert
  `is_processed` is still `True`, that it resolves to the *original* directory,
  and that nothing was created at the new path. Path-keyed guards pass every
  other test in this list and fail this one.
- A `.state/index.json` that is missing, truncated or points at a directory that
  no longer exists does not raise and does not report a video as processed on
  the strength of a stale entry — it rebuilds from frontmatter and answers from
  that. A bundle whose frontmatter is unreadable is left out of the rebuilt index
  rather than aborting the rebuild.
- `is_stale` ignores `tool_version`, `processed_at` and `frame_concurrency`, and
  fires on every semantic field including each `prompt_versions` entry (D21).
- **Crash resume:** start a five-video run, kill the process during video two
  without recording a failure, and assert `load_pending` returns four entries —
  videos two through five. The entry for video two has `failed_stage: None` and
  `attempts: 0` and is still resumable. This is the assertion that fails if
  entries are written lazily.
- `pending.json` survives a simulated crash mid-write — write to a temp file and
  rename, so an interrupted run cannot corrupt the resume record. Same for
  `index.json`.

**Slug collisions.** Two videos on one channel can share a title. `bundle_path`
must disambiguate with the video id; the spec doesn't say how, so decide it here
and write it down. Note this is a separate problem from slug drift above:
collision is two videos wanting one path, drift is one video wanting two.

---

## M2 — Resolve and metadata

```python
# resolve.py
def resolve(url: str) -> list[VideoRef]        # video or playlist (D8)

# metadata.py
def fetch_meta(ref: VideoRef) -> VideoMeta
```

Both wrap `yt-dlp -J`. Keep the JSON parsing in one place — yt-dlp's output
shape changes between releases, and you want one file to fix when it does.

**Done when:** a saved `yt-dlp -J` payload for one video and one playlist parses
into the right types, including a video with no chapters (empty list) and one
with chapters. Network is not required for the test; it is required once, to
capture the fixture.

---

## M3 — Captions → vocabulary

```python
# captions.py
def fetch_caption_track(ref: VideoRef, audio_language: str) -> str | None
def extract_vocabulary(caption_text: str, *, token_budget: int) -> list[str]
def vocabulary_prompt(ref: VideoRef, audio_language: str,
                      *, token_budget: int) -> str | None
```

**This stage extracts a term list. It does not flatten caption text.** Whisper's
initial prompt is capped at 223 tokens and silently truncates *from the front*,
so a flattened 2-hour track delivers roughly its last minute and discards the
rest — with no error. See SPEC's "The initial-prompt budget" for the verified
mechanism and the numbers.

`extract_vocabulary` returns deduplicated proper nouns, jargon and identifiers,
ordered by frequency or rarity rather than first appearance, since the budget
binds long before the material runs out. `vocabulary_prompt` joins them to a
comma-separated string within `token_budget` (default 150) and returns `None`
when no usable track exists.

`fetch_caption_track` prefers a manual track over auto-generated, **and a track
whose language matches the audio over one that does not** — a budget of ~35 terms
spent on translated vocabulary is a wholly wasted prompt.

**Done when:**

- It returns `None` cleanly for a video with no captions. That path runs
  constantly and must not raise.
- The emitted prompt fits the budget **measured in characters, conservatively**.
  There is no tokenizer available that agrees with whisper.cpp's — it uses greedy
  longest-prefix matching, not BPE, and `whisper_token_count()` exists in the C
  API but `whisper-cli` does not expose it. Term lists run ~2.9 chars/token, so
  budget at 3 chars/token rather than the usual 4, or overflow silently.
- A track in a different language from the audio is rejected in favour of a
  matching one when both exist.

Assert on the length rule with a term list you have hand-counted. Getting this
wrong produces a prompt that is silently trimmed, which looks identical to one
that worked.

---

## M4 — Media fetch and transcription

The first slow step, and the first one worth caching by hand while developing.

**One download per video.** The transcript needs audio and the frame stage needs
pixels; both come from a single yt-dlp fetch, capped at `max_video_height`
(default 1080). Audio is extracted from that file locally with ffmpeg — a second
download for audio-only would double the network cost and can land on a
different rendition of the same video.

```python
# media.py
@dataclass(frozen=True)
class Media:
    video: Path          # inside tmp_dir
    tmp_dir: Path        # per-video, outside the library root
    height: int          # what was actually obtained, not what was asked for

@contextmanager
def fetched_media(ref: VideoRef, *, max_height: int,
                  tmp_root: Path) -> Iterator[Media]
def extract_audio(media: Media) -> Path      # ffmpeg → 16 kHz mono wav in tmp_dir

# transcribe.py
def whisper_version(binary: Path) -> str          # verified ≥ 1.8.1 at startup
def transcribe(audio: Path, model: Path, *,
               vocabulary_prompt: str | None,     # ≤ token budget, from M3
               binary: Path) -> Transcript
```

`transcribe` passes the vocabulary via `--prompt` **together with
`--carry-initial-prompt`**. Without that second flag the prompt sits at the front
of the rolling history and is evicted by decoded speech after roughly 80 seconds,
so it steers the opening of the video and nothing after it. The flag requires
whisper.cpp ≥ 1.8.1, which is why `whisper_version` exists and why the version is
recorded in provenance.

It must never pass `--max-context 0`. That gate disables prompt assembly outright
and would make D5 a silent no-op.

`Media` lives in `media.py` rather than `types.py` because it owns a directory on
disk and must not outlive it. A context manager rather than a
`fetch`/`delete` pair, because "deleted on the success path *and* the failure
path" is then a language guarantee instead of a rule someone has to remember at
four `return` statements.

**The temp directory spans two milestones.** It opens before transcription and
closes after M5 has sampled its frames — the orchestrator holds it across both
stages (M8). It contains only downloaded and derived media. Nothing already
written into the bundle (`transcript.md`, `frames/`) is ever inside it, and
teardown removes `tmp_dir` by handle, never by recomputing a path.

`transcribe` shells out to `whisper-cli` with `-oj` and parses the JSON (D16).
Do **not** parse stdout text.

**Done when:**

- A two-minute audio file produces segments with plausible timestamps, and the
  vocabulary prompt demonstrably changes output — take a clip with an unusual
  proper noun, run it with and without the prompt, and confirm the transcription
  differs. If it doesn't, the flag isn't reaching the binary and D5 is silently
  doing nothing. **This test is now load-bearing rather than precautionary:** the
  effect is a modest bias, further weakened in whisper.cpp by its non-BPE prompt
  tokenizer, so "does this help at all?" is a real open question and this is what
  answers it.
- **The prompt still steers past the first 80 seconds.** Run a clip longer than
  two minutes with the proper noun spoken near the end. Without
  `--carry-initial-prompt` the prompt has been evicted by then and the late
  occurrence is unaffected; with it, it should still bite. This is the assertion
  that proves the flag is actually set, and it is invisible on a short clip.
- **A binary older than v1.8.1 fails loudly at startup**, not at the first
  transcription. `--carry-initial-prompt` does not exist there, and an ignored
  unknown flag would degrade silently into the previous bullet's failure.
- **`--max-context 0` never appears in the invoked command line.** Assert on the
  arguments, not the output — this one disables the prompt with no diagnostic.
- **Exactly one download happens per video.** Assert with a counting fake around
  yt-dlp; the audio path must go through ffmpeg against the already-downloaded
  file. A second call here is the regression that reintroduces the old
  audio-only fetch.
- **The temp directory is gone on every exit path.** Run the context to
  completion, then run it again with an exception injected at fetch, at
  transcribe, and at frame sampling. In all four cases assert `tmp_dir` no longer
  exists — and, in the failure cases, that the partial bundle's `transcript.md`
  and `frames/` are still on disk and byte-identical. Cleanup handed the wrong
  path is a data-loss bug that only shows up on the failure path, which is the
  path least likely to be exercised by hand.
- The height cap is honoured, and `Media.height` records what was actually
  obtained. A video whose best format is 720p records 720, not 1080 — provenance
  has to say what was used, not what was requested.

Also verify here whether the build has Core ML or only Metal, and record which.

---

## M5 — Frames and dedup

```python
# frames.py
def sample(video: Path, interval: float, dest: Path) -> list[Frame]
def dedup(frames: list[Frame], threshold: int) -> list[Frame]   # dHash, D3
def enforce_budget(kept: list[Frame], limit: int) -> list[Frame]

class FrameBudgetExceeded(Exception): ...
```

`dedup` compares each candidate against the last **kept** frame, not its
immediate predecessor. Against the predecessor, a slow transition — a crossfade,
a slide that scrolls, a screencast where code appears one line at a time — moves
less than the threshold between any two adjacent frames, so every frame is
dropped and the change is never captured at all, however different the end state
is from the start. Comparing against the last kept frame lets that drift
accumulate until it crosses the threshold, and one frame is kept at the point
the picture has actually changed.

The chosen policy's failure mode is the opposite one: genuinely busy footage
never drifts back below the threshold and keeps nearly every sampled frame.
That is what the budget is for.

**`max_kept_frames` (default 300) bounds per-video spend.** Every kept frame is
a paid vision call in M6, so an uncapped `dedup` has exactly the unbounded-cost
property D8 rejected channel ingestion for. `enforce_budget` raises
`FrameBudgetExceeded` rather than truncating: silently describing the first 300
of 800 frames would produce a bundle that looks complete and isn't. The
orchestrator marks the video `partial` at `frames` with an error naming the kept
count and both knobs. Retrying is free and will fail again identically until
someone raises `dhash_threshold` or the cap — which is correct, because that is a
decision to make, not a condition to retry into.

**Done when:**

- Dedup is proven on synthetic input — generate a sequence of images where you
  know the right answer (five identical, then a changed one) and assert the kept
  count. This is the module most likely to be subtly wrong in a way that only
  shows up as a suspiciously large frames directory.
- **The drift case is tested explicitly:** a sequence in which each frame differs
  from the one before it by *less* than the threshold, but the last differs from
  the first by far more, must keep at least one frame after the first. This is
  the exact case predecessor-comparison gets wrong, and the identical-frames test
  above passes under both policies, so it proves nothing on its own.
- A sequence that keeps more than the cap raises `FrameBudgetExceeded` rather
  than returning a truncated list, and the message names the count, the
  threshold and the cap.

**Fold in the calibration mode here** if it's wanted: sweeping thresholds is
trivial once `dedup` is a pure function over a frame list, and it settles two of
the three remaining open items in DECISIONS.md.

---

## M6 — Frame description

**First billable milestone.**

```python
# describe.py
def describe_frame(frame: Frame, window: str, meta: VideoMeta) -> FrameDescription
def describe_all(frames: list[Frame], transcript: Transcript,
                 meta: VideoMeta, *, concurrency: int) -> list[FrameDescription]
def write_descriptions(bundle: Path, descs: list[FrameDescription]) -> None
def read_descriptions(bundle: Path) -> list[FrameDescription] | None   # None if absent
```

Uses structured outputs (D17), bounded concurrency of 4–6 (D20), per-call retry
with backoff (D19).

**`frames/descriptions.json` is a fourth bundle artifact.** Written once when the
stage completes, it holds **every** kept frame — timestamp, filename,
`frame_type`, `description`, `on_screen_text` — including `talking_head` frames
and every frame the notes stage will decide not to embed. Without it, most of
what this milestone pays for exists only in memory and reaches disk only if the
chapter prompt happens to quote it, which makes exact OCR search a matter of
model discretion and leaves a video that dies at `notes` with nothing to resume
from.

It is a **stage output, like `transcript.md` — not the per-call result cache
rejected in D19.** The distinction is when it is written: once, at the end of a
completed stage, versus incrementally per successful call. D19's cost is still
paid in full — a stage that fails partway re-runs every call.

`notes.md` stays curated as SPEC describes. The JSON is the complete record; the
notes are the readable view of it.

**Cache warm-up ordering.** `describe_all` fires one call, waits for its first
token, and only then fans out to `concurrency`. A cache entry is not readable
until the response that writes it has begun streaming, so an unstaggered first
batch of five all miss and all pay the write price. The stagger costs one
round-trip once per video.

**Done when:**

- One real frame returns a valid `FrameDescription`.
- A forced schema violation is retried rather than crashing.
- **Prompt caching is verified, not assumed.** Read
  `usage.cache_read_input_tokens` on the second call. If it is zero, the system
  prompt is under Sonnet 5's 1024-token minimum and the cache is doing nothing —
  a real possibility flagged in PROMPTS.md. Find out now, not from a bill.
- **The warm-up actually staggers.** With a fake client recording call start and
  first-token times, assert no second call starts before the first response has
  begun streaming. A stagger that releases the fan-out on request dispatch rather
  than on first token looks correct in every other respect and shows up only on
  the bill.
- Concurrency is genuinely bounded — assert with a counting fake, not by
  watching it run.
- `frames/descriptions.json` has one entry per kept frame. Assert the count
  equals the kept-frame count on a fixture containing at least one
  `talking_head` frame, and that the `talking_head` entry is present. The bug
  this catches is the notes stage's filter being applied at write time rather
  than at render time.
- A description list written and read back compares equal, with frame paths
  stored relative to the bundle so a moved or renamed library still resolves.
- No vision call is made when M5 raised `FrameBudgetExceeded` — assert with a
  client that raises if invoked at all. The cap only saves money if it lands
  before the calls do.

---

## M7 — Notes synthesis

```python
# notes.py
def frames_for(chapter: Chapter,
               descs: list[FrameDescription]) -> list[FrameDescription]
def synthesize_chapter(chapter: Chapter, transcript: Transcript,
                       frames: list[FrameDescription], meta: VideoMeta) -> str
def synthesize_tldr(sections: list[str], meta: VideoMeta) -> str
def assemble(tldr: str, sections: list[str], fm: Frontmatter) -> str
```

**Frame descriptions come from `frames/descriptions.json`, not from M6's return
value.** `read_descriptions` is this milestone's input, which is what makes the
stage restartable and what makes iterating on the chapter prompt cost Opus calls
only. `frames_for` selects the descriptions whose timestamps fall inside a
chapter and drops `talking_head` — the filtering happens here, before the call,
not inside the prompt, and it never touches the JSON, which keeps every frame.

Per-chapter calls, then TL;DR over the section summaries (D18).

**Blocked on a known gap:** chapterless videos need a segmentation step that
produces section titles, and that prompt does not exist yet (see PROMPTS.md).
Segmentation runs immediately before chapter synthesis — it needs the finished
transcript — so it belongs to this milestone, not to orchestration. Write the
prompt here, or restrict M7 to videos that have chapters and close the
chapterless path before M8 ships.

**Done when:**

- A real chapter produces a section whose heading matches the required format
  exactly, and the output contains no cross-references to other sections — the
  self-containment rule from PROMPTS.md is the thing most likely to erode as
  prompts get edited, so assert on it.
- **M7 runs from disk with M6 unavailable.** Point the notes stage at a bundle
  that has `frames/descriptions.json` and a vision client that raises if called.
  `notes.md` is still produced, complete, and the vision client records zero
  calls. If this fails, every notes-prompt iteration silently re-pays for the
  whole frame stage, and a video that died at `notes` cannot be resumed without
  re-describing frames it already described.
- `frames_for` drops `talking_head` frames from the call while
  `descriptions.json` still contains them — assert both halves. Dropping them at
  the wrong layer is how the complete record quietly stops being complete.

---

## M8 — Orchestration

```python
# pipeline.py
def ingest_video(ref: VideoRef, cfg: Config) -> IngestResult
def ingest(url: str, cfg: Config) -> RunReport
```

Wires the stages together with the failure taxonomy: per-video retry once,
per-call retry with backoff, partials kept and marked, videos sequential.

Two ordering obligations live here and nowhere else:

- `ingest` calls `open_queue` with the whole resolved work list *before* the
  first video starts, and `clear_entry` as each one completes.
- `ingest_video` holds `fetched_media` open across transcription and frame
  sampling, and lets it close before the first paid call. Vision and notes work
  from the bundle, so the media is dead weight by then.

**Done when:** failure paths are tested with injected faults, not hoped for.

- A video failing at `describe` leaves `status: partial`, `failed_stage:
  describe`, an entry in `pending.json` — and a transcript still on disk.
- The next run does **not** skip it.
- A playlist where video 3 of 5 fails still completes 1, 2, 4, and 5.
- A run killed hard mid-video — no exception, no recorded failure — is picked up
  by the next run from the entry `open_queue` already wrote.
- The temp media directory is gone after every video, successful or not, and no
  bundle file was removed with it.
- **Resuming at `notes` makes zero vision calls.** A video that failed at
  `notes` is retried with a raising vision client and still completes, reading
  `frames/descriptions.json`. This is the payoff for writing that artifact and
  the assertion that will rot first if the resume path is ever rewritten.
- A completed video is in `.state/index.json`, and re-running the same URL after
  renaming its channel skips it — one bundle, one index entry, no duplicate.
- No failure path can produce a bundle that `is_complete` returns `True` for.
  Worth a property test rather than three examples.

---

## M9 — Status, retry, refresh

```python
# cli.py
def status(cfg) -> None            # pending, failed, stale
def retry_pending(cfg) -> None     # resumes at failed_stage
def refresh_stale(cfg) -> None     # D21, honours --dry-run
```

**Done when:**

- Changing one semantic field in config makes existing bundles report as stale,
  and changing `tool_version` alone does not.
- `refresh-stale --dry-run` never makes a paid call — verify with a fake client
  that raises if invoked.
- `retry-pending` handles an entry with `failed_stage: None` — the crash case
  from M1 — by resuming from whatever the bundle actually contains rather than
  skipping it for want of a stage to resume at. Since `open_queue` writes every
  video up-front, this is now the common shape of a pending entry, not an edge
  case.

---

## M10 — Skill wrapper

`SKILL.md` per D11, written once the flags have stopped moving. Deliberately
last: a wrapper around an unstable CLI is churn.

---

## Testing approach

**Generate fixtures; don't commit media.** Frame dedup tests should run against
images the test generates — solid colours, simple shapes, a synthetic "slide"
with drawn text. Transcription tests want a short synthetic audio file. Beyond
avoiding third-party content in the repo, generated fixtures let you assert
exact expected outputs, which real footage never does.

The one place a real capture is needed is yt-dlp's JSON shape (M2). Save one
video's and one playlist's metadata payload as fixture files.

**Fake the media fetch too.** `fetched_media` behind a protocol that yields a
temp directory containing a short generated video lets M4's and M8's cleanup
assertions run in a second without touching the network — and cleanup on the
failure path is the thing worth running on every commit.

**Fake the Anthropic client at the boundary.** One protocol, two
implementations: the real client, and a fake that returns canned responses and
counts calls. Every test above M5 runs against the fake. The handful of tests
that hit the real API are marked and excluded by default.

**The invariant worth a property test** is M8's: across any injected failure, no
bundle ends up in a state where `is_complete` is `True` but a stage did not run.
Everything else in this system is recoverable by re-running. That one silently
corrupts the library's completeness, which is exactly what you can't detect by
looking at it.

---

## Deliberately not built yet

- Parallel video processing — rejected in D20; don't let it creep back as an
  optimisation.
- Per-call result caching — rejected in D19; the accepted cost is re-running a
  stage. `frames/descriptions.json` is not this, and the difference is worth
  keeping straight: it is written once when the describe stage *finishes*, so a
  stage that fails partway still re-runs every call. Writing it incrementally
  per successful call would turn it into the cache D19 rejected.
- Any RAG ingestion — out of scope by D1.
- Channel-wide input — out of scope by D8.

Each was decided against for a recorded reason. Reversing one is fine; doing it
by accident during implementation is not.
