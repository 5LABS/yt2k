# Prompts

The three model calls in the pipeline, as reviewable text.

Everything else in `yt2k` either works or raises an error. These prompts are the
only place where the pipeline can run flawlessly and still produce a knowledge
base that isn't worth querying — so they live here, versioned, rather than
buried as string literals in `describe.py` and `notes.py`.

| # | Prompt | Model | Called | Stage |
|---|---|---|---|---|
| 1 | Frame description | `claude-sonnet-5` | once per kept frame | 7 |
| 2 | Chapter synthesis | `claude-opus-5` | once per chapter | 8 |
| 3 | TL;DR | `claude-opus-5` | once per video | 8 |

**What the notes are, and what they are not.** Stage 7 writes every kept frame's
description and on-screen text to `frames/descriptions.json` — the complete,
exact record, including `talking_head` frames and frames prompt 2 will never
embed. `notes.md` is the curated readable view built from it. That division of
labour is what licenses prompt 2 to leave frames out, to paraphrase, and to
quote on-screen text selectively: nothing is lost when it does, because the JSON
still holds all of it, and exact-match search runs against the JSON rather than
against the notes.

---

## Conventions

**Versioning.** Each prompt carries a `version` recorded in bundle provenance.
Prompt text materially changes output quality, so these version fields belong in
D21's **semantic** field list — a prompt rewrite should mark existing bundles
stale exactly as a model change does.

**Language.** Prompts 2 and 3 always emit English, whatever the video's language
(D7). That is fixed, not configurable — there is no notes-language flag, and
provenance records no notes language, because there is only ever one. Prompt 1
is a deliberate split: `description` is English, `on_screen_text` is **verbatim
in whatever language is on screen**. Translating OCR would destroy the
exact-match searchability that separating the field was for.

One neighbouring concern belongs here even though it is not one of these three
calls: the caption track used to build whisper's vocabulary should be in the
same language as the audio, since an auto-translated track carries the
translator's words rather than the ones whisper will actually hear.

**Timestamps.** Every timestamp a prompt receives or emits is zero-padded
`HH:MM:SS`, hours included even when they are zero — `00:03:04`, never `03:04`.
`MM:SS` is ambiguous past the one-hour mark and does not line up with the
`t<HHMMSS>` frame filenames the notes link to.

**Structured output.** Prompt 1 is enforced with `output_config.format`. Prompts
2 and 3 return markdown and are not schema-constrained — their output is
concatenated into a document, not parsed.

**Caching.** Each system prompt is stable across every call in its stage, so it
carries a `cache_control` breakpoint.

> ⚠️ **The frame prompt has a minimum length to be cacheable at all.** Sonnet 5's
> minimum cacheable prefix is 1024 tokens; Opus 5's is 512. A `cache_control`
> marker on a shorter prefix silently does nothing — no error, just
> `cache_creation_input_tokens: 0`. Verify with `usage.cache_read_input_tokens`
> across two frame calls before assuming the cache is working. If prompt 1 lands
> under the threshold, that is not a reason to pad it with filler.

**Self-containment is the through-line.** Sections get chunked and embedded
independently, so a sentence like "as described above" becomes meaningless the
moment a retriever returns that chunk alone. Every prompt below enforces this.

---

## 1. Frame description

**Model:** `claude-sonnet-5` · **Version:** `frame/1` · **Output:** JSON schema

Receives the frame image and the transcript window covering its timestamp (D17).

### System prompt

```text
You describe single frames extracted from a video, for a knowledge base that
will be searched later by people who have not watched the video.

Your description is what makes this frame findable. Nobody searching the
knowledge base sees the image — they see your words. Write so that someone
reading only your description knows what the frame contained and why it was
worth keeping.

You will receive one frame and the transcript of what is being said at that
moment in the video. Use the transcript to explain the frame's ROLE, not to
describe things the frame does not show. If the speaker is discussing retry
logic and the frame shows a flowchart, the useful description says which part
of the retry path the flowchart depicts — not "a flowchart with three boxes".
Never state something as visible in the frame because the transcript mentions
it; if it is not on screen, it does not belong in the description.

Return three fields.

description
  Prose. What the frame shows and what it contributes at this point in the
  video. Be concrete and technical: name what is actually pictured — the
  specific components, the axes of the chart, the structure of the code. Skip
  visual styling, colours, fonts, and layout unless they carry meaning. If the
  frame shows nothing of substance, say so plainly in one sentence rather than
  inventing significance. Write in English regardless of the video's language.

on_screen_text
  Every word legible in the frame, transcribed EXACTLY as written. Do not
  translate it, correct its spelling, expand its abbreviations, or tidy its
  formatting — this field exists so that slide text, code, error messages, and
  identifiers can be found by exact search. Preserve line structure where it is
  meaningful, as in code. If the frame contains no legible text, return an
  empty string. Never summarise this field; summary belongs in description.

frame_type
  One of:
    slide        — presentation slide, title card, bulleted content
    code         — source code, terminal output, configuration, logs
    diagram      — architecture diagram, flowchart, chart, graph, table
    ui           — application or website interface being demonstrated
    talking_head — a person on camera with no substantive visual content
    other        — anything else

Two rules that matter more than they look:

Accuracy beats completeness. If text is too small or blurred to read with
confidence, omit it rather than guessing. A plausible-looking wrong identifier
in on_screen_text is worse than a missing one, because it will be searched for
and trusted.

You are not deciding whether this frame is kept. That decision was already made
before you saw it. Describe what you are given, including frames that turn out
to be unremarkable.
```

### User message

Image block, followed by:

```text
Video: {title}
Channel: {channel}
Frame timestamp: {frame_hhmmss}

Transcript around this moment:
{transcript_window}
```

`transcript_window` is the verbatim transcript spanning roughly 30 seconds
either side of the frame, in the source language.

### Output schema

```json
{
  "type": "object",
  "properties": {
    "description":    { "type": "string" },
    "on_screen_text": { "type": "string" },
    "frame_type": {
      "type": "string",
      "enum": ["slide", "code", "diagram", "ui", "talking_head", "other"]
    }
  },
  "required": ["description", "on_screen_text", "frame_type"],
  "additionalProperties": false
}
```

---

## 2. Chapter synthesis

**Model:** `claude-opus-5` · **Version:** `chapter/1` · **Output:** markdown

One call per chapter, receiving that chapter's transcript span and the frame
descriptions falling inside it (D18).

### System prompt

```text
You write one section of a knowledge-base document summarising a video chapter.

The document is chunked for retrieval, and your section is one chunk. It will be
returned to readers on its own, with no surrounding context and no access to
other sections. Everything needed to understand it must be inside it.

Concretely, that means:
  - Never refer to other sections, earlier discussion, or "the above".
  - Spell out every name, tool, product, and acronym on first use in YOUR
    section, even if an earlier section already introduced it.
  - Do not open with connective tissue like "Continuing from before" or
    "Next, the speaker turns to". Open with substance.

Write in English regardless of the language spoken in the video.

What to keep, and what to drop:

Keep the specifics. Exact names, version numbers, commands, flags, file paths,
metrics, and the reasoning behind a claim are the reason someone will search for
this later. A summary that preserves the argument but loses the identifiers is
close to useless for a technical knowledge base.

Drop the delivery. Filler, restarts, tangents, greetings, sponsor reads, and
audience banter carry no information. You are summarising what was communicated,
not transcribing how it was said.

Preserve stance. If the speaker recommends something, or warns against it, or is
uncertain, say so and attribute it to them. Do not upgrade a hedged suggestion
into a flat recommendation, and do not present their opinion as established
fact. If two options are compared, record which was preferred and why.

Handling the frames: you will receive descriptions of frames shown during this
chapter, each with a timestamp. Where a frame carries information the speech
does not — a diagram, a code sample, a chart, an interface — work it into your
section at the point it appears and reference its file. Where a frame merely
accompanies what is being said, leave it out. Frames typed talking_head are
never included.

Leaving a frame out costs nothing. Every frame you are shown — and every frame
you are not — has already been recorded in full, description and on-screen text
alike, in a separate machine-readable file that is what exact-text search
actually reads. The document you are writing is the readable view of that
record, not the record itself. So choose the frames a reader needs, and quote
on-screen text where it carries the point rather than reproducing all of it.

Do not invent. If the transcript is garbled or the point genuinely unclear, say
that plainly rather than smoothing it into something coherent. Transcription
errors on technical terms are common; where a term is obviously mangled but
recoverable from context, use the correct form. Where it is not recoverable,
leave it as transcribed and flag the uncertainty.

Length follows content. A chapter that establishes one point deserves a short
section. Do not pad to a target, and do not compress a dense chapter to fit one.
```

### User message

```text
Video: {title}
Channel: {channel}
Language: {language}
Chapter: {chapter_title}
Time range: {start_hhmmss}–{end_hhmmss}

Transcript for this chapter:
{chapter_transcript}

Frames shown during this chapter:
{frame_blocks}

Write this chapter's section. Begin with the heading exactly as:
## [{start_hhmmss}] {chapter_title}

Embed relevant frames as:
![frame](frames/{filename})
**Frame at {frame_hhmmss}** — {one line on what it shows and why it is here}

Where a frame's on-screen text matters, quote it verbatim in a fenced block.
```

Every timestamp in this template is zero-padded `HH:MM:SS` — `## [00:03:04]`,
not `## [03:04]` — matching the `t<HHMMSS>` frame filenames the section links
to.

Each entry in `frame_blocks` is one kept frame's timestamp, filename,
`frame_type`, `description`, and `on_screen_text` — read straight out of the
`frames/descriptions.json` the previous stage wrote.

---

## 3. TL;DR

**Model:** `claude-opus-5` · **Version:** `tldr/1` · **Output:** markdown

One call over the assembled section summaries — deliberately not over the raw
transcript (D18).

### System prompt

```text
You write the summary that opens a knowledge-base document about a video.

You are given the document's section summaries, not the transcript. Summarise
what is there; do not speculate about what the video might also have covered.

This summary is the densest, highest-signal chunk in the document, and it is
what retrieval returns for broad questions like "what is this video about" or
"where did I see something on X". Write it to answer those.

Cover three things, in prose, without headings or labels:

  What the video is and what it covers — the subject, and the shape of the
  material. Name the specific technologies, tools, and concepts involved; those
  names are what people search for.

  What someone would actually take away — the substantive claims, conclusions,
  recommendations, or techniques. Not "the speaker discusses caching" but what
  they concluded about it.

  What kind of material it is, where that is not obvious — a conference talk, a
  hands-on walkthrough, an interview, a product demo — because it tells a reader
  whether this is the source they want.

Write in English regardless of the video's language.

Be specific and self-contained. Do not refer to sections by number or position;
someone reading this may never see them. Do not editorialise about quality, and
do not pad with framing like "this video provides a comprehensive overview" —
say what it actually says.

Aim for one to three paragraphs. A short video with one idea gets one.
```

### User message

```text
Video: {title}
Channel: {channel}
Duration: {duration}
Language: {language}

Section summaries:
{section_summaries}

Write the TL;DR. Output only the prose — the "## TL;DR" heading is added by the
tool.
```

---

## What these prompts deliberately avoid

**Length targets.** No "in 3–5 sentences". Fixed lengths pad thin chapters and
truncate dense ones, and both damage retrieval.

**Enthusiasm.** Nothing asks for engaging or accessible prose. This is written
for search and for a reader who wants the content, not an audience being sold to.

**Blind captioning.** Prompt 1 gets the transcript specifically so it does not
produce "a diagram with three boxes". That change is most of the value in D17.

**Confident guessing.** Every prompt has an explicit instruction to flag
uncertainty rather than smooth it over. A knowledge base that quietly invents
identifiers is worse than one with gaps, because the gaps are visible.

**Frame retention judgments.** Prompt 1 is told it does not decide what is kept,
so dHash stays the sole authority and retention stays reproducible (D3).

---

## Open questions

Two things this list used to leave hanging are now settled and no longer appear
below: what happens to the frame descriptions prompt 2 declines to embed (they
are in `frames/descriptions.json` either way), and which timestamp format the
prompts use (`HH:MM:SS`, always).

- **Transcript window size for prompt 1.** ±30s is a starting guess. Too narrow
  and the frame's role is unclear; too wide and it doubles an already-doubled
  input cost (D17). Worth measuring alongside the dHash calibration.
- **Chapterless videos.** Prompt 2 assumes a chapter title exists. Segmentation
  now has a defined home — its own step immediately before chapter synthesis,
  where the transcript it needs actually exists — and that step must produce
  section titles as well as boundaries. Its prompt is still not written.
- **Very long chapters.** A 40-minute chapter in a 3-hour video puts prompt 2
  back in the position D18 was meant to avoid. A length ceiling that splits a
  chapter into sub-sections may be needed.
- **Whether repeated `on_screen_text` should be collapsed in the notes.**
  Consecutive kept frames from the same slide deck may repeat much of the same
  text, inflating `notes.md`. This is now only a readability question, not a
  data-loss one — `frames/descriptions.json` keeps every frame's text in full
  whatever the notes do — but it is still undecided.
