"""Notes synthesis -- stage 9, M7 (D18).

One `claude-opus-5` call per chapter, then one final call over the assembled
section summaries for the TL;DR, then concatenation in chapter order:

    chapters = meta.chapters                       # see the blocked path below
    sections = [synthesize_chapter(c, transcript, frames_for(c, descs), meta,
                                   client=client, model=model)
                for c in chapters]
    tldr     = synthesize_tldr(sections, meta, client=client, model=model)
    document = assemble(tldr, sections, frontmatter)

`synthesize` runs exactly that sequence and is what the orchestrator calls.

**The input is `frames/descriptions.json`, read from disk.** This module takes a
`list[FrameDescription]` and never reads the file itself -- `describe.py` owns
that reader -- but the shape of the contract is the point: nothing here needs
M6's return value, so a video that died in synthesis, or a rewrite of prompt
`chapter/N`, re-runs this stage alone and re-pays for no vision call. Nothing in
this module makes a `structured()` call; if one ever appears here, the resume
path has been broken.

**`talking_head` frames are filtered out here, in `frames_for`, before the
call** -- not by an instruction inside the prompt, and never by omitting them
from `descriptions.json`, which stays the complete record of what was described
(D22). Filtering in the prompt would make the exclusion a matter of model
discretion; filtering at write time would make the complete record incomplete.

**No retry logic lives here.** D19's backoff is `llm.RetryingClient`, and the
`client` argument is required precisely so that the caller has to say what it is
passing. Wrap it:

    client = RetryingClient(AnthropicClient())

A chapter call that exhausts its retries raises out of `synthesize`, and the
orchestrator marks the video `partial` at `Stage.NOTES`; the chapter is the
retryable unit, so one bad chapter costs one call's worth of work rather than
the document.

## The blocked path: chapterless videos

`segment_transcript` raises `SegmentationUnavailable`. yt-dlp reports no
chapters for most videos, and turning a transcript into titled sections needs a
prompt that **PROMPTS.md does not contain** -- its "Open questions" section says
so explicitly. Inventing one here, or falling back to fixed-interval splitting,
would ship a segmentation design nobody chose, silently, under a `chapter/1`
provenance stamp that would not describe what produced the notes. So the
chaptered path is complete and the chapterless one raises before it spends
anything.

## Two normalizations this module applies to model output

Both exist because the document's shape is data we already hold, and a model
that formats it differently corrupts a bundle silently.

* **The section heading is enforced, not trusted.** `## [HH:MM:SS] Title` is
  built from the chapter, and a returned section that opens with some other
  heading has that first line replaced rather than kept. Sections are the chunk
  boundaries the whole retrieval design rests on; their format is not a thing to
  leave to sampling.
* **A `## TL;DR` heading the model volunteered is stripped**, because
  `assemble` writes that heading. Prompt 3 already says the tool adds it; this
  is the belt to that braces.

Neither one rewrites the model's prose. The single thing they discard is text
returned *before* the heading -- a "Here is the section:" preamble -- because a
section cannot begin before its own heading. If either normalization starts
firing in practice, that is a prompt problem to fix in PROMPTS.md, with a
version bump, not something to paper over here.
"""

from __future__ import annotations

import re
from pathlib import Path

from yt2k.bundle import NOTES_NAME, atomic_write_text, render_frontmatter
from yt2k.llm import DEFAULT_EFFORT, LLMClient, TextRequest
from yt2k.types import (
    Chapter,
    FrameDescription,
    FrameType,
    Frontmatter,
    Transcript,
    VideoMeta,
)

__all__ = [
    "CHAPTER_PROMPT_VERSION",
    "CHAPTER_SYSTEM",
    "CHAPTER_USER_TEMPLATE",
    "EMPTY_SECTION_NOTE",
    "TLDR_HEADING",
    "TLDR_PROMPT_VERSION",
    "TLDR_SYSTEM",
    "TLDR_USER_TEMPLATE",
    "SegmentationUnavailable",
    "assemble",
    "chapter_transcript",
    "format_hhmmss",
    "FRAMES_HEADING",
    "frame_blocks",
    "frame_reference_section",
    "frames_for",
    "render_prompt",
    "section_heading",
    "segment_transcript",
    "synthesize",
    "synthesize_chapter",
    "synthesize_tldr",
    "write_notes",
]


#: The versions recorded in `Provenance.prompt_versions` for the two prompts
#: this module sends. They are semantic provenance fields (D21): editing the
#: text below without changing these produces bundles that claim to be
#: reproducible and are not. `synthesize` refuses to run when the provenance it
#: was handed disagrees with them.
CHAPTER_PROMPT_VERSION = "chapter/1"
TLDR_PROMPT_VERSION = "tldr/1"

#: SPEC's `notes.md`: a TL;DR section, then one section per chapter (D12).
TLDR_HEADING = "## TL;DR"

#: Written in place of a section body when a chapter has neither a transcript
#: segment nor a frame inside it. Saying so is cheaper and more honest than
#: paying for a call whose only possible output is invention.
EMPTY_SECTION_NOTE = "*No transcript segments or frames fall inside this chapter.*"


class SegmentationUnavailable(NotImplementedError):
    """The chapterless path is blocked on a prompt that has not been written.

    A `NotImplementedError` subclass rather than a new exception hierarchy: the
    orchestrator catches it as `NotImplementedError` without importing this
    module, and the message names what is missing so the failure reads as a gap
    in PROMPTS.md rather than as a bug in the code.
    """


# --------------------------------------------------------------------------- #
# Prompts 2 and 3, verbatim from PROMPTS.md
# --------------------------------------------------------------------------- #
#
# Copied character for character. `tests/test_notes.py` compares these constants
# against the fenced blocks in PROMPTS.md on every run, so an edit in either
# place that is not made in both fails immediately -- which is the only thing
# keeping `prompt_versions` honest.

CHAPTER_SYSTEM = """\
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
section. Do not pad to a target, and do not compress a dense chapter to fit one."""

CHAPTER_USER_TEMPLATE = """\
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

Where a frame's on-screen text matters, quote it verbatim in a fenced block."""

TLDR_SYSTEM = """\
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

Aim for one to three paragraphs. A short video with one idea gets one."""

TLDR_USER_TEMPLATE = """\
Video: {title}
Channel: {channel}
Duration: {duration}
Language: {language}

Section summaries:
{section_summaries}

Write the TL;DR. Output only the prose — the "## TL;DR" heading is added by the
tool."""


#: `{name}` where `name` is a bare identifier. Deliberately not `str.format`:
#: both user templates contain placeholders that must reach the model *as
#: literal braces* -- `{filename}`, `{frame_hhmmss}` and
#: `{one line on what it shows and why it is here}` are the pattern the model is
#: being shown, not values to fill in. `str.format` cannot tell the two apart
#: without doubling braces in the copied text, which would make the constants
#: above no longer verbatim.
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def render_prompt(template: str, values: dict[str, str]) -> str:
    """Substitute `{name}` for the keys in `values`; leave the rest literal.

    One pass, so a substituted value containing braces is never rescanned.
    """
    return _PLACEHOLDER.sub(
        lambda match: values.get(match.group(1), match.group(0)), template
    )


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


def format_hhmmss(seconds: float) -> str:
    """`00:04:12`. Zero-padded, hours always present.

    Every timestamp this stage emits or hands a model uses this: section
    headings, frame captions, transcript lines, the TL;DR's duration. `MM:SS` is
    ambiguous past an hour and does not line up with `frames.frame_filename`'s
    `t<HHMMSS>`, which the notes link to -- rounding matches it for the same
    reason.
    """
    total = int(round(seconds))
    if total < 0:
        raise ValueError(f"timestamp cannot be negative: {seconds!r}")
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


def section_heading(chapter: Chapter) -> str:
    """SPEC's `## [HH:MM:SS] Title` for one chapter."""
    return f"## [{format_hhmmss(chapter.start)}] {chapter.title}"


# --------------------------------------------------------------------------- #
# Selecting a chapter's inputs
# --------------------------------------------------------------------------- #


def frames_for(
    chapter: Chapter, descs: list[FrameDescription]
) -> list[FrameDescription]:
    """The descriptions inside `chapter`, `talking_head` frames dropped.

    Half-open on `[chapter.start, chapter.end)`, so contiguous chapters
    partition the frames and no frame is described twice in two sections. A
    frame exactly on a boundary belongs to the chapter that starts there.

    The `talking_head` filter is here rather than in the prompt because the
    prompt is the one place that cannot be relied on to apply it every time
    (PROMPTS.md says such frames are never included; a model still decides). It
    is *not* applied when `descriptions.json` is written -- that file keeps every
    kept frame, and this function never touches it.

    Returned in timestamp order regardless of the input order: sections read
    top to bottom and so should the frames in them.
    """
    inside = [
        desc
        for desc in descs
        if chapter.start <= desc.frame.timestamp < chapter.end
        and desc.frame_type is not FrameType.TALKING_HEAD
    ]
    return sorted(inside, key=lambda desc: desc.frame.timestamp)


def chapter_transcript(chapter: Chapter, transcript: Transcript) -> str:
    """The transcript span for `chapter`, one `**[HH:MM:SS]** text` line each.

    Segments are assigned by their *start*, on the same half-open interval
    `frames_for` uses, so a segment straddling a boundary lands in one section
    rather than in both or neither. The rendering matches `transcript.md`'s, in
    the source language: the model is asked to write English, not to be fed it.
    """
    lines = [
        f"**[{format_hhmmss(segment.start)}]** {segment.text.strip()}"
        for segment in transcript.segments
        if chapter.start <= segment.start < chapter.end
    ]
    return "\n".join(lines)


def _fence_for(text: str) -> str:
    """A fence longer than the longest backtick run in `text`.

    On-screen text is verbatim OCR and can itself contain a code fence. A fixed
    three-backtick fence would end the block early and hand the model a mangled
    quotation of the thing that is supposed to be exact.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def frame_blocks(frames: list[FrameDescription]) -> str:
    """PROMPTS.md's `frame_blocks`: timestamp, filename, type, description, OCR.

    Read straight out of what `descriptions.json` holds, one block per frame,
    with the on-screen text fenced so the model can tell where verbatim OCR
    starts and stops. Empty when there are no frames, and the caller says so in
    the prompt rather than sending a blank section.
    """
    blocks: list[str] = []
    for desc in frames:
        timestamp = format_hhmmss(desc.frame.timestamp)
        lines = [
            f"[{timestamp}] {desc.frame.path.name} ({desc.frame_type.value})",
            f"description: {desc.description}",
        ]
        if desc.on_screen_text:
            fence = _fence_for(desc.on_screen_text)
            lines.append("on_screen_text:")
            lines.append(f"{fence}\n{desc.on_screen_text}\n{fence}")
        else:
            lines.append("on_screen_text: (none)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Segmentation -- the blocked path
# --------------------------------------------------------------------------- #


def segment_transcript(transcript: Transcript, meta: VideoMeta) -> list[Chapter]:
    """Derive titled sections from a transcript. **Not implemented.**

    Raises `SegmentationUnavailable`, always. The step has a defined home --
    here, at the top of stage 9, where the transcript it needs exists -- and no
    prompt: PROMPTS.md's "Open questions" lists "Chapterless videos ... Its
    prompt is still not written".

    Writing that prompt is a product decision, not a coding task, and the two
    ways of routing around it are both worse than failing:

    * An invented segmentation prompt ships a design nobody reviewed, under a
      `prompt_versions` record that names no such prompt.
    * Fixed-interval splitting produces sections with no titles and boundaries
      that fall mid-argument, which is the retrieval failure D12 and D18 exist
      to prevent -- and it would look like it worked.
    """
    raise SegmentationUnavailable(
        f"{meta.ref.video_id} has no chapters, and the segmentation prompt that "
        f"would derive them from its {len(transcript.segments)}-segment transcript "
        "does not exist: PROMPTS.md defines only frame/1, chapter/1 and tldr/1, and "
        "lists 'Chapterless videos ... Its prompt is still not written' under Open "
        "questions. That prompt has to produce section boundaries *and* titles, and "
        "writing it is a product decision. Until it exists, yt2k synthesizes notes "
        "only for videos that report chapters."
    )


# --------------------------------------------------------------------------- #
# The two calls
# --------------------------------------------------------------------------- #


#: How far into a response to look for the expected heading. A model that did
#: not lead with it puts it on line one or two; anything further in is prose
#: that happens to quote it, and truncating there would discard the section.
_HEADING_SEARCH_LINES = 3


def _ensure_heading(section: str, heading: str) -> str:
    """`section` beginning with exactly `heading`.

    Three shapes come back from a model that did not follow the instruction:

    * the right heading **within the first few lines** -- drop what precedes
      it. This is the only case that discards anything, and what it discards
      is text that by construction sits outside the section it introduces.
      The search is bounded to the preamble: an unbounded `find` would also
      match prose that quotes its own heading mid-paragraph and silently
      throw away everything before the quotation;
    * some other heading on the first line -- replace that line;
    * no heading at all -- prepend one, keeping every word.
    """
    body = section.strip()
    if not body:
        return heading

    preamble = body.split("\n")[:_HEADING_SEARCH_LINES]
    index = "\n".join(preamble).find(heading)
    if index != -1:
        return body[index:].strip()

    lines = body.splitlines()
    if lines[0].lstrip().startswith("#"):
        return "\n".join([heading, *lines[1:]]).strip()
    return f"{heading}\n\n{body}"


def synthesize_chapter(
    chapter: Chapter,
    transcript: Transcript,
    frames: list[FrameDescription],
    meta: VideoMeta,
    *,
    client: LLMClient,
    model: str,
    effort: str = DEFAULT_EFFORT,
) -> str:
    """One chapter's section: prompt 2 (`chapter/1`), one `text()` call.

    `frames` is what `frames_for` returned -- this function does not filter
    again, so passing raw descriptions here embeds talking heads.

    `client` and `model` are keyword-only and required. This is the milestone
    that spends money, and neither "which model" nor "with what retry policy"
    has a default that is safe to guess at: pass
    `RetryingClient(AnthropicClient())` and `cfg.notes_model`. A retryable
    failure is retried by that wrapper; one that exhausts its attempts raises,
    and the chapter -- not the document -- is what is lost.

    The returned section is guaranteed to open with `## [HH:MM:SS] Title`; see
    `_ensure_heading` for what happens when the model returns something else.
    """
    heading = section_heading(chapter)
    span = chapter_transcript(chapter, transcript)
    blocks = frame_blocks(frames)
    prompt = render_prompt(
        CHAPTER_USER_TEMPLATE,
        {
            "title": meta.ref.title,
            "channel": meta.ref.channel,
            "language": meta.language,
            "chapter_title": chapter.title,
            "start_hhmmss": format_hhmmss(chapter.start),
            "end_hhmmss": format_hhmmss(chapter.end),
            "chapter_transcript": span or "(no transcript segments in this chapter)",
            "frame_blocks": blocks or "(no frames were kept from this chapter)",
        },
    )
    response = client.text(
        TextRequest(model=model, system=CHAPTER_SYSTEM, prompt=prompt, effort=effort)
    )
    return _ensure_heading(response.text, heading)


def synthesize_tldr(
    sections: list[str],
    meta: VideoMeta,
    *,
    client: LLMClient,
    model: str,
    effort: str = DEFAULT_EFFORT,
) -> str:
    """The TL;DR prose: prompt 3 (`tldr/1`), one `text()` call.

    Reads the finished section summaries, never the raw transcript (D18) -- a
    summary of summaries is the right input, and it is also the cheap one.

    Returns prose with no heading: `assemble` writes `## TL;DR`, and a heading
    the model volunteered anyway is stripped here so the document never grows a
    second one.
    """
    if not sections:
        raise ValueError("cannot write a TL;DR with no sections to summarise")
    prompt = render_prompt(
        TLDR_USER_TEMPLATE,
        {
            "title": meta.ref.title,
            "channel": meta.ref.channel,
            "duration": format_hhmmss(meta.duration_seconds),
            "language": meta.language,
            "section_summaries": "\n\n".join(section.strip() for section in sections),
        },
    )
    response = client.text(
        TextRequest(model=model, system=TLDR_SYSTEM, prompt=prompt, effort=effort)
    )
    return _strip_tldr_heading(response.text)


def _strip_tldr_heading(text: str) -> str:
    body = text.strip()
    lines = body.splitlines()
    if lines and lines[0].strip().lower().rstrip(":") == TLDR_HEADING.lower():
        return "\n".join(lines[1:]).strip()
    return body


# --------------------------------------------------------------------------- #
# The document
# --------------------------------------------------------------------------- #


FRAMES_HEADING = "## Frames"

FRAMES_PREAMBLE = (
    "Every frame that survived deduplication, in order, for you to pick from.\n"
    "Nothing here was interpreted by a model: the text is Apple Vision's, verbatim\n"
    "and truncated for width. Delete the rows you do not want; the full text of\n"
    "every frame is in `frames/descriptions.json` either way."
)

#: How much OCR text to show per row. Enough to recognise a frame, short
#: enough that 200 rows stay skimmable -- the point of this section is
#: choosing, not reading.
FRAME_EXCERPT_CHARS = 120


def frame_reference_section(descs: list[FrameDescription]) -> str:
    """A picking list: one row per kept frame, with its image and its text.

    Deliberately *not* embedded in the chapter sections. Those are the
    retrieval chunks (D12), and pasting 200 candidate images through them
    would bury the prose they exist for. A reader picks here, then moves the
    handful that matter into the sections by hand.

    Rows carry the timestamp as a link to the image, the image itself, and a
    single-line excerpt of the on-screen text. A frame with no text still
    gets a row -- it may be exactly the diagram someone wants, and this
    module cannot tell.
    """
    if not descs:
        return ""
    rows: list[str] = []
    for description in sorted(descs, key=lambda d: d.frame.timestamp):
        stamp = format_hhmmss(description.frame.timestamp)
        name = description.frame.path.name
        excerpt = " ".join(description.on_screen_text.split())
        if len(excerpt) > FRAME_EXCERPT_CHARS:
            excerpt = excerpt[:FRAME_EXCERPT_CHARS].rstrip() + "..."
        rows.append(
            f"### [{stamp}](frames/{name})\n\n"
            f"![frame at {stamp}](frames/{name})\n\n"
            + (f"> {excerpt}\n" if excerpt else "> _(no text on screen)_\n")
        )
    return f"{FRAMES_HEADING}\n\n{FRAMES_PREAMBLE}\n\n" + "\n".join(rows)


def assemble(
    tldr: str,
    sections: list[str],
    fm: Frontmatter,
    *,
    frames: list[FrameDescription] | None = None,
) -> str:
    """`notes.md`: frontmatter, `## TL;DR`, then the sections in order.

    Sections are concatenated exactly as they were returned. Each must already
    open with `## [` -- `synthesize_chapter` guarantees that, and a section that
    does not is rejected here rather than written, because a chunk boundary that
    is not a heading silently merges two sections into one retrieval unit.

    The frontmatter block is `bundle.render_frontmatter`'s, so `notes.md` and
    `transcript.md` carry byte-identical YAML (D15).
    """
    for index, section in enumerate(sections):
        if not section.lstrip().startswith("## ["):
            first = section.strip().splitlines()[0] if section.strip() else ""
            raise ValueError(
                f"section {index} does not open with a '## [HH:MM:SS] Title' "
                f"heading (starts {first!r}); sections are the chunk boundaries "
                "and cannot be assembled without them"
            )
    parts = [f"{TLDR_HEADING}\n\n{tldr.strip()}", *(s.strip() for s in sections)]
    if frames:
        reference = frame_reference_section(frames)
        if reference:
            parts.append(reference.strip())
    body = "\n\n".join(parts)
    return f"{render_frontmatter(fm)}\n{body}\n"


def write_notes(bundle: Path, document: str) -> Path:
    """Write `document` to `<bundle>/notes.md`, atomically. Returns the path.

    Atomic because a half-written `notes.md` in a bundle whose `transcript.md`
    says `complete` is indistinguishable from a finished one on the next run.
    """
    bundle.mkdir(parents=True, exist_ok=True)
    path = bundle / NOTES_NAME
    atomic_write_text(path, document)
    return path


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #


def _check_prompt_versions(prompt_versions: dict[str, str]) -> None:
    """Refuse to run when provenance disagrees with the prompts in this module.

    `prompt_versions` is a semantic provenance field (D21): a bundle records
    `chapter/1` to say it was built with the text above. If the two ever
    disagree the record is a lie in the direction that matters -- staleness
    checks would clear a bundle that no current prompt would reproduce -- so it
    fails before the first call rather than producing notes nobody can trace.
    """
    expected = {"chapter": CHAPTER_PROMPT_VERSION, "tldr": TLDR_PROMPT_VERSION}
    wrong = {
        name: prompt_versions.get(name)
        for name, version in expected.items()
        if prompt_versions.get(name) != version
    }
    if wrong:
        detail = ", ".join(
            f"{name}: provenance says {got!r}, notes.py ships {expected[name]!r}"
            for name, got in sorted(wrong.items())
        )
        raise ValueError(
            f"prompt version mismatch ({detail}). Editing a prompt without "
            "changing its version -- or the reverse -- makes bundles "
            "unreproducible; fix PROMPTS.md, notes.py and the version together."
        )


def synthesize(
    transcript: Transcript,
    descs: list[FrameDescription],
    meta: VideoMeta,
    fm: Frontmatter,
    *,
    client: LLMClient,
    model: str | None = None,
    effort: str | None = None,
    frames_as_reference: bool = False,
) -> str:
    """Stage 9 end to end: sections, TL;DR, document. Makes no vision call.

    `model` and `effort` default to `fm.provenance.notes_model` and
    `notes_effort`, so what the bundle records and what produced it cannot
    drift apart. `descs` is what
    `describe.read_descriptions` returned -- every kept frame, talking heads
    included; the filtering is `frames_for`'s job.

    Raises `SegmentationUnavailable` for a video with no chapters, and
    `ValueError` if the provenance's prompt versions disagree with this module.
    Both happen before the first call, so a blocked video costs nothing.
    """
    _check_prompt_versions(fm.provenance.prompt_versions)
    chapters = sorted(meta.chapters, key=lambda chapter: chapter.start)
    if not chapters:
        # Raises `SegmentationUnavailable`. It never returns a chapter list, and
        # deliberately so -- see the module docstring's "blocked path".
        segment_transcript(transcript, meta)

    notes_model = model or fm.provenance.notes_model
    notes_effort = effort or fm.provenance.notes_effort
    sections: list[str] = []
    for chapter in chapters:
        frames = frames_for(chapter, descs)
        span = chapter_transcript(chapter, transcript)
        if not span and not frames:
            # Nothing to summarise. A call here can only invent, and it would be
            # billed for the privilege.
            sections.append(f"{section_heading(chapter)}\n\n{EMPTY_SECTION_NOTE}")
            continue
        sections.append(
            synthesize_chapter(
                chapter,
                transcript,
                frames,
                meta,
                client=client,
                model=notes_model,
                effort=notes_effort,
            )
        )

    tldr = synthesize_tldr(
        sections, meta, client=client, model=notes_model, effort=notes_effort
    )
    return assemble(tldr, sections, fm, frames=descs if frames_as_reference else None)
