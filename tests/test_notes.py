"""M7 -- notes synthesis (stage 9).

Four things in here are load-bearing, in the sense that the bug they catch is
silent:

`test_chapter_prompt_is_verbatim_promptsmd` / `test_tldr_prompt_is_verbatim`
    compare the prompt constants against the fenced blocks in PROMPTS.md
    character for character. `chapter/1` in a bundle's provenance is a claim
    about that text; edit one without the other and every bundle built since
    silently stops being reproducible. This is the only test that can tell.

`test_generated_sections_contain_no_cross_references`
    a regression guard on the *assembly* path: it proves sectioning and
    concatenation do not introduce a dangling reference. It is **not** a check
    on the prompt. The prose it inspects is `SECTION_BODIES`, written clean by
    this file and returned verbatim by a fake client, so no amount of prompt
    erosion could make it fail -- and self-containment is the first
    instruction to erode when a prompt is edited. The real check on the
    prompt is the `api`-marked test, which is deselected by default. The
    detector itself is exercised against known-bad prose below, so a detector
    that stopped detecting fails rather than passing everything.

`test_notes_run_from_descriptions_json_with_no_vision_client`
    the resume path. The stage reads `frames/descriptions.json` off disk and any
    `structured()` call at all is an error, so an implementation that reached
    back into the describe stage fails here instead of on someone's bill.

`test_frames_for_drops_talking_heads_that_descriptions_json_still_holds`
    both halves of the filtering rule in one assertion: dropped from the call,
    kept in the record.

The descriptions.json reader below is deliberately local to this file rather
than imported from `describe.py`: M7's own tests must not go red because M6 is
mid-write, and reading the artifact straight from SPEC's shape is what proves
the two stages agree on it.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from yt2k import notes as notes_module
from yt2k.bundle import (
    NOTES_NAME,
    parse_frontmatter,
    render_frontmatter,
    write_frontmatter,
)
from yt2k.config import DEFAULT_PROMPT_VERSIONS
from yt2k.frames import frame_filename
from yt2k.llm import (
    AnthropicClient,
    FakeClient,
    LLMTransportError,
    RaisingClient,
    RetryingClient,
    StructuredRequest,
    TextRequest,
)
from yt2k.notes import (
    CHAPTER_PROMPT_VERSION,
    CHAPTER_SYSTEM,
    CHAPTER_USER_TEMPLATE,
    EMPTY_SECTION_NOTE,
    TLDR_HEADING,
    TLDR_PROMPT_VERSION,
    TLDR_SYSTEM,
    TLDR_USER_TEMPLATE,
    SegmentationUnavailable,
    _ensure_heading,
    assemble,
    chapter_transcript,
    format_hhmmss,
    frame_blocks,
    frames_for,
    render_prompt,
    section_heading,
    segment_transcript,
    synthesize,
    synthesize_chapter,
    synthesize_tldr,
    write_notes,
)
from yt2k.types import (
    BundleStatus,
    Chapter,
    Frame,
    FrameDescription,
    FrameType,
    Segment,
    Transcript,
)

PROMPTS_MD = Path(__file__).resolve().parents[1] / "PROMPTS.md"

#: SPEC's section heading, as the regex a reader would have to match to chunk
#: the document. `## [HH:MM:SS] Title`, hours included.
HEADING_RE = re.compile(r"^## \[(\d{2}):(\d{2}):(\d{2})\] (.+)$")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _prompts_md_section(title: str) -> str:
    """One numbered `## N. ...` block of PROMPTS.md.

    The lookahead is `^## \\d+\\. ` rather than `^## `, because prompt 2's user
    template contains the literal line `## [{start_hhmmss}] {chapter_title}` --
    a naive split ends the section in the middle of the text being compared and
    the comparison then passes on a fragment.
    """
    doc = PROMPTS_MD.read_text(encoding="utf-8")
    match = re.search(
        r"^## " + re.escape(title) + r"$(.*?)(?=^## \d+\. |\Z)", doc, re.M | re.S
    )
    assert match is not None, f"PROMPTS.md has no section {title!r}"
    return match.group(1)


def _fenced(body: str, subheading: str) -> str:
    match = re.search(
        r"^### " + re.escape(subheading) + r"$\s*```text\n(.*?)\n```", body, re.M | re.S
    )
    assert match is not None, f"no ```text block under {subheading!r}"
    return match.group(1)


def _parse_hhmmss(value: str) -> float:
    hours, minutes, seconds = (int(part) for part in value.split(":"))
    return float(hours * 3600 + minutes * 60 + seconds)


def _write_descriptions(bundle: Path, descs: list[FrameDescription]) -> Path:
    """Write SPEC's `frames/descriptions.json` -- every frame, talking heads too.

    Local to this file on purpose: see the module docstring.
    """
    payload = {
        "frames": [
            {
                "timestamp": format_hhmmss(desc.frame.timestamp),
                "filename": desc.frame.path.name,
                "frame_type": desc.frame_type.value,
                "description": desc.description,
                "on_screen_text": desc.on_screen_text,
            }
            for desc in descs
        ]
    }
    path = bundle / "frames" / "descriptions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _read_descriptions(bundle: Path) -> list[FrameDescription]:
    payload = json.loads((bundle / "frames" / "descriptions.json").read_text("utf-8"))
    return [
        FrameDescription(
            frame=Frame(
                timestamp=_parse_hhmmss(entry["timestamp"]),
                path=Path("frames") / entry["filename"],
            ),
            description=entry["description"],
            on_screen_text=entry["on_screen_text"],
            frame_type=FrameType(entry["frame_type"]),
        )
        for entry in payload["frames"]
    ]


class VisionRefusingClient:
    """Answers `text()`, and fails any `structured()` call at all.

    The notes stage must never make a vision call -- that is what makes it
    resumable from `descriptions.json`. Making the client raise, rather than
    counting calls afterwards, means a call inside a swallowed `except` still
    fails the test.
    """

    def __init__(self, text_client: FakeClient) -> None:
        self.text_client = text_client
        self._refuse = RaisingClient("the notes stage must make no vision call")

    def structured(self, request: StructuredRequest, *, on_first_token=None):
        return self._refuse.structured(request, on_first_token=on_first_token)

    def text(self, request: TextRequest, *, on_first_token=None):
        return self.text_client.text(request, on_first_token=on_first_token)


#: Phrases that make a section meaningless once it is retrieved on its own.
#: PROMPTS.md's chapter prompt forbids exactly this class of sentence.
_CROSS_REFERENCE_PATTERNS = [
    r"\bas (?:described|mentioned|discussed|shown|explained|noted) "
    r"(?:above|earlier|previously|before)\b",
    r"\bas we (?:saw|discussed|covered)\b",
    r"\b(?:in|from) the (?:previous|preceding|earlier|next|following|last) section\b",
    r"\bsee (?:above|below)\b",
    r"\bcontinuing (?:from|where)\b",
    r"\bthe (?:previous|next) chapter\b",
    r"\brecall (?:that|from)\b",
    r"\bearlier in (?:this|the) (?:video|talk|document)\b",
]


def cross_references(text: str) -> list[str]:
    """Every phrase in `text` that points outside its own section."""
    found: list[str] = []
    for pattern in _CROSS_REFERENCE_PATTERNS:
        found.extend(match.group(0) for match in re.finditer(pattern, text, re.I))
    return found


#: Realistic section prose for the fake to return -- self-contained, with the
#: heading the prompt asks for. A canned response that read like a placeholder
#: would make the cross-reference assertion vacuous.
SECTION_BODIES = {
    "Intro": (
        "The speaker introduces a retry policy for HTTP clients and states the "
        "goal: a client that reports failure honestly rather than swallowing it."
    ),
    "Architecture": (
        "Requests pass through a bounded queue before dispatch. The backoff "
        "doubles on each attempt, capped at 30 seconds, and the speaker "
        "recommends jitter, warning that synchronized retries are what turn a "
        "brief 429 into an outage."
    ),
    "Wrapping up": (
        "Closing summary: retry only what is idempotent, and record the attempt "
        "count so a failure names how hard it was tried."
    ),
}

TLDR_BODY = (
    "A walkthrough of building an HTTP retry policy that reports failure "
    "honestly: bounded queueing, exponential backoff capped at 30 seconds with "
    "jitter, and retrying only idempotent requests."
)


def _section_client(**kwargs) -> FakeClient:
    """A fake that answers each chapter call with that chapter's prose.

    Keys off the `Chapter:` line of the rendered prompt, so the responses stay
    matched to the chapters even when the call order changes.
    """

    def respond(request: TextRequest) -> str:
        if request.system == TLDR_SYSTEM:
            return TLDR_BODY
        match = re.search(r"^Chapter: (.+)$", request.prompt, re.M)
        assert match is not None, "chapter prompt lost its Chapter: line"
        title = match.group(1)
        start = re.search(r"^Time range: (\d{2}:\d{2}:\d{2})", request.prompt, re.M)
        assert start is not None
        return f"## [{start.group(1)}] {title}\n\n{SECTION_BODIES[title]}"

    return FakeClient(text_response_for=respond, **kwargs)


def _synthesize(meta, transcript, descs, frontmatter, client, **kwargs) -> str:
    return synthesize(
        transcript, descs, meta, frontmatter, client=client, **kwargs
    )


# --------------------------------------------------------------------------- #
# The prompts are the ones PROMPTS.md reviewed
# --------------------------------------------------------------------------- #


def test_chapter_prompt_is_verbatim_promptsmd():
    # Both halves: the system prompt carries the self-containment rules and the
    # user template carries the heading format. A silent edit to either is a
    # bundle-reproducibility bug, not a wording change.
    section = _prompts_md_section("2. Chapter synthesis")
    assert _fenced(section, "System prompt") == CHAPTER_SYSTEM
    assert _fenced(section, "User message") == CHAPTER_USER_TEMPLATE


def test_tldr_prompt_is_verbatim_promptsmd():
    section = _prompts_md_section("3. TL;DR")
    assert _fenced(section, "System prompt") == TLDR_SYSTEM
    assert _fenced(section, "User message") == TLDR_USER_TEMPLATE


def test_prompt_versions_match_promptsmd_and_the_config_defaults():
    doc = PROMPTS_MD.read_text(encoding="utf-8")
    assert f"**Version:** `{CHAPTER_PROMPT_VERSION}`" in doc
    assert f"**Version:** `{TLDR_PROMPT_VERSION}`" in doc
    assert DEFAULT_PROMPT_VERSIONS["chapter"] == CHAPTER_PROMPT_VERSION
    assert DEFAULT_PROMPT_VERSIONS["tldr"] == TLDR_PROMPT_VERSION


def test_chapter_system_prompt_still_forbids_cross_references():
    # The instruction the whole chunking design depends on. Named explicitly so
    # that deleting it fails here rather than in a retrieval evaluation nobody
    # runs.
    assert "Never refer to other sections" in CHAPTER_SYSTEM
    assert "no access to\nother sections" in CHAPTER_SYSTEM
    assert "Write in English regardless of the language spoken in the video." in CHAPTER_SYSTEM
    assert "Frames typed talking_head are\nnever included." in CHAPTER_SYSTEM


def test_tldr_prompt_reads_summaries_and_stays_english():
    assert "You are given the document's section summaries, not the transcript." in TLDR_SYSTEM
    assert "Write in English regardless of the video's language." in TLDR_SYSTEM


def test_a_german_video_is_summarised_in_english_with_no_language_knob(
    video_meta, transcript, frame_descriptions, frontmatter
):
    # D7: notes are English, full stop. The source language reaches the model as
    # context, never as an output setting -- there is no notes-language
    # parameter to pass, and provenance records none.
    german = replace(
        video_meta,
        language="de",
        chapters=[Chapter(start=0, end=600, title="Architektur")],
    )
    client = FakeClient(
        text_responses=["## [00:00:00] Architektur\n\nEnglish prose.", TLDR_BODY]
    )
    document = _synthesize(german, transcript, frame_descriptions, frontmatter, client)
    assert document.rstrip().endswith("English prose.")

    chapter_call, tldr_call = client.calls
    assert "Language: de" in chapter_call.request.prompt
    assert "Language: de" in tldr_call.request.prompt
    assert "regardless of the language spoken in the video" in chapter_call.request.system
    assert "regardless of the video's language" in tldr_call.request.system
    assert "language" not in inspect.signature(synthesize).parameters


def test_synthesize_refuses_provenance_whose_prompt_versions_disagree(
    transcript, frame_descriptions, video_meta, frontmatter
):
    stale = replace(
        frontmatter.provenance,
        prompt_versions={**frontmatter.provenance.prompt_versions, "chapter": "chapter/2"},
    )
    with pytest.raises(ValueError, match="prompt version mismatch"):
        _synthesize(
            video_meta,
            transcript,
            frame_descriptions,
            replace(frontmatter, provenance=stale),
            RaisingClient(),  # and it costs nothing to find out
        )


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00"),
        (62, "00:01:02"),
        (184, "00:03:04"),
        (252.0, "00:04:12"),
        (3661, "01:01:01"),
        (36000, "10:00:00"),
        (2.4, "00:00:02"),  # rounded, like frame_filename
    ],
)
def test_timestamps_are_zero_padded_hhmmss(seconds, expected):
    assert format_hhmmss(seconds) == expected


def test_negative_timestamps_are_an_error():
    with pytest.raises(ValueError, match="negative"):
        format_hhmmss(-1)


@pytest.mark.parametrize("seconds", [0, 12, 252, 3661, 7322.4])
def test_timestamps_line_up_with_frame_filenames(seconds):
    # `t<HHMMSS>.jpg` is `HH:MM:SS` with the colons dropped. A caption that does
    # not match the file it links to is the reason SPEC fixed one format.
    assert format_hhmmss(seconds).replace(":", "") == frame_filename(seconds)[1:-4]


def test_section_heading_matches_specs_format():
    heading = section_heading(Chapter(start=184, end=420, title="Architecture"))
    assert heading == "## [00:03:04] Architecture"
    assert HEADING_RE.match(heading)


# --------------------------------------------------------------------------- #
# frames_for
# --------------------------------------------------------------------------- #


def test_frames_for_drops_talking_heads_that_descriptions_json_still_holds(
    tmp_path, frame_descriptions
):
    # Both halves of the rule in one place: the record keeps every kept frame,
    # the call does not see the talking head.
    bundle = tmp_path / "bundle"
    _write_descriptions(bundle, frame_descriptions)
    from_disk = _read_descriptions(bundle)

    assert [d.frame_type for d in from_disk].count(FrameType.TALKING_HEAD) == 1

    chapter = Chapter(start=184, end=420, title="Architecture")
    selected = frames_for(chapter, from_disk)

    assert [d.frame.timestamp for d in selected] == [252.0]
    assert all(d.frame_type is not FrameType.TALKING_HEAD for d in selected)
    # ... and the file on disk is untouched by the filtering.
    assert len(_read_descriptions(bundle)) == len(frame_descriptions)


def test_frames_for_is_half_open_on_the_chapter_boundary():
    descs = [
        FrameDescription(
            frame=Frame(timestamp=float(t), path=Path("frames") / frame_filename(t)),
            description=f"frame at {t}",
            on_screen_text="",
            frame_type=FrameType.SLIDE,
        )
        for t in (183, 184, 419, 420)
    ]
    chapter = Chapter(start=184, end=420, title="Architecture")

    assert [d.frame.timestamp for d in frames_for(chapter, descs)] == [184.0, 419.0]


def test_contiguous_chapters_partition_the_frames(video_meta, frame_descriptions):
    # No frame described twice in two sections, none silently dropped from a
    # chaptered video whose chapters cover it.
    counted: list[float] = []
    for chapter in video_meta.chapters:
        counted.extend(d.frame.timestamp for d in frames_for(chapter, frame_descriptions))

    expected = sorted(
        d.frame.timestamp
        for d in frame_descriptions
        if d.frame_type is not FrameType.TALKING_HEAD
    )
    assert sorted(counted) == expected
    assert len(counted) == len(set(counted))


def test_frames_for_returns_timestamp_order_whatever_the_input_order(
    frame_descriptions,
):
    chapter = Chapter(start=0, end=600, title="Everything")
    shuffled = list(reversed(frame_descriptions))
    order = [d.frame.timestamp for d in frames_for(chapter, shuffled)]
    assert order == sorted(order)


# --------------------------------------------------------------------------- #
# The prompt bodies
# --------------------------------------------------------------------------- #


def test_chapter_transcript_takes_only_this_chapters_span(transcript):
    chapter = Chapter(start=184, end=420, title="Architecture")
    rendered = chapter_transcript(chapter, transcript)

    assert rendered == (
        "**[00:03:04]** Here is the architecture.\n"
        "**[00:04:12]** The backoff doubles each attempt."
    )
    assert "Today we are looking at retries." not in rendered


def test_a_segment_straddling_a_boundary_lands_in_exactly_one_chapter():
    # Assigned by start. Both-or-neither is the failure mode: a sentence
    # duplicated across two chunks, or dropped from both.
    transcript = Transcript(
        language="en",
        segments=[Segment(start=180.0, end=190.0, text="It spans the boundary.")],
    )
    first = chapter_transcript(Chapter(start=0, end=184, title="Intro"), transcript)
    second = chapter_transcript(Chapter(start=184, end=420, title="Arch"), transcript)

    assert "spans the boundary" in first
    assert second == ""


def test_frame_blocks_carry_every_recorded_field(frame_descriptions):
    blocks = frame_blocks(frames_for(Chapter(0, 600, "All"), frame_descriptions))

    assert "[00:04:12] t000412.jpg (diagram)" in blocks
    assert "A flowchart of the retry path" in blocks
    assert "retry -> backoff -> give up" in blocks
    assert "def backoff(attempt):\n    return 2 ** attempt" in blocks  # exactly, in full

    # Every frame in that fixture has on-screen text, so the empty case gets its
    # own frame: an absent OCR field must read as absent, not as blank.
    empty = frame_blocks(
        [
            FrameDescription(
                frame=Frame(timestamp=1.0, path=Path("frames/t000001.jpg")),
                description="A blank interstitial.",
                on_screen_text="",
                frame_type=FrameType.OTHER,
            )
        ]
    )
    assert "on_screen_text: (none)" in empty


def test_on_screen_text_is_fenced_beyond_its_own_backticks():
    # OCR is verbatim and can contain a code fence. A fixed ``` would close the
    # quotation early and hand the model a mangled copy of the exact text.
    desc = FrameDescription(
        frame=Frame(timestamp=1.0, path=Path("frames/t000001.jpg")),
        description="A slide showing a markdown snippet.",
        on_screen_text="```python\nprint('hi')\n```",
        frame_type=FrameType.SLIDE,
    )
    block = frame_blocks([desc])
    assert "````" in block
    assert "print('hi')" in block


def test_render_prompt_fills_values_and_leaves_the_models_own_placeholders():
    rendered = render_prompt(
        CHAPTER_USER_TEMPLATE,
        {
            "title": "T",
            "channel": "C",
            "language": "de",
            "chapter_title": "Architecture",
            "start_hhmmss": "00:03:04",
            "end_hhmmss": "00:07:00",
            "chapter_transcript": "...",
            "frame_blocks": "...",
        },
    )
    assert "Chapter: Architecture" in rendered
    assert "## [00:03:04] Architecture" in rendered
    # These three are the pattern the model is shown, not values to substitute.
    assert "![frame](frames/{filename})" in rendered
    assert "**Frame at {frame_hhmmss}**" in rendered
    assert "{one line on what it shows and why it is here}" in rendered


# --------------------------------------------------------------------------- #
# synthesize_chapter
# --------------------------------------------------------------------------- #


def test_synthesize_chapter_makes_one_text_call_with_prompt_two(
    video_meta, transcript, frame_descriptions
):
    client = _section_client()
    chapter = video_meta.chapters[1]
    section = synthesize_chapter(
        chapter,
        transcript,
        frames_for(chapter, frame_descriptions),
        video_meta,
        client=client,
        model="claude-opus-5",
    )

    assert client.call_count == 1
    call = client.calls[0]
    assert call.kind == "text"
    assert call.request.model == "claude-opus-5"
    assert call.request.system == CHAPTER_SYSTEM
    assert "Here is the architecture." in call.request.prompt
    assert "t000412.jpg" in call.request.prompt
    assert section.startswith("## [00:03:04] Architecture")


def test_the_talking_head_never_reaches_the_prompt(
    video_meta, transcript, frame_descriptions
):
    client = _section_client()
    chapter = video_meta.chapters[1]  # the talking head at 00:03:10 is inside it
    synthesize_chapter(
        chapter,
        transcript,
        frames_for(chapter, frame_descriptions),
        video_meta,
        client=client,
        model="claude-opus-5",
    )
    prompt = client.calls[0].request.prompt
    assert "The speaker on camera" not in prompt
    assert "t000310.jpg" not in prompt


@pytest.mark.parametrize(
    ("returned", "reason"),
    [
        ("## [00:03:04] Architecture\n\nBody.", "already correct"),
        ("Here is the section:\n\n## [00:03:04] Architecture\n\nBody.", "preamble"),
        ("## Architecture\n\nBody.", "wrong heading format"),
        ("Body.", "no heading at all"),
    ],
)
def test_the_section_heading_is_enforced_not_trusted(
    video_meta, transcript, returned, reason
):
    # Sections are the chunk boundaries; their format is data we hold, not
    # something to leave to sampling. Whatever comes back, the prose survives.
    client = FakeClient(text_responses=[returned])
    section = synthesize_chapter(
        video_meta.chapters[1],
        transcript,
        [],
        video_meta,
        client=client,
        model="claude-opus-5",
    )
    assert section.startswith("## [00:03:04] Architecture"), reason
    assert section.count("## [00:03:04] Architecture") == 1, reason
    assert "Body." in section, reason
    assert HEADING_RE.match(section.splitlines()[0])


def test_synthesize_chapter_never_makes_a_vision_call(
    video_meta, transcript, frame_descriptions
):
    client = VisionRefusingClient(_section_client())
    chapter = video_meta.chapters[1]
    synthesize_chapter(
        chapter,
        transcript,
        frames_for(chapter, frame_descriptions),
        video_meta,
        client=client,
        model="claude-opus-5",
    )
    assert client.text_client.structured_calls == []


# --------------------------------------------------------------------------- #
# synthesize_tldr
# --------------------------------------------------------------------------- #


def test_tldr_reads_the_sections_not_the_transcript(video_meta, transcript):
    client = _section_client()
    sections = [
        f"## [00:00:00] Intro\n\n{SECTION_BODIES['Intro']}",
        f"## [00:03:04] Architecture\n\n{SECTION_BODIES['Architecture']}",
    ]
    tldr = synthesize_tldr(sections, video_meta, client=client, model="claude-opus-5")

    assert client.call_count == 1
    prompt = client.calls[0].request.prompt
    assert client.calls[0].request.system == TLDR_SYSTEM
    assert SECTION_BODIES["Architecture"] in prompt
    # D18: a summary of summaries. The raw transcript is not an input.
    for segment in transcript.segments:
        assert segment.text not in prompt
    assert "Duration: 00:10:00" in prompt
    assert tldr == TLDR_BODY


def test_a_volunteered_tldr_heading_is_stripped(video_meta):
    client = FakeClient(text_responses=["## TL;DR\n\nThe prose itself."])
    tldr = synthesize_tldr(
        ["## [00:00:00] Intro\n\nBody."], video_meta, client=client, model="claude-opus-5"
    )
    assert tldr == "The prose itself."


def test_a_tldr_with_no_sections_is_an_error_before_the_call(video_meta):
    with pytest.raises(ValueError, match="no sections"):
        synthesize_tldr([], video_meta, client=RaisingClient(), model="claude-opus-5")


# --------------------------------------------------------------------------- #
# assemble
# --------------------------------------------------------------------------- #


def test_assemble_builds_specs_document(frontmatter):
    sections = [
        "## [00:00:00] Intro\n\nFirst.",
        "## [00:03:04] Architecture\n\nSecond.",
        "## [00:07:00] Wrapping up\n\nThird.",
    ]
    document = assemble("Dense summary.", sections, frontmatter)

    body = document.split("---\n", 2)[2]
    assert body.lstrip().startswith(f"{TLDR_HEADING}\n\nDense summary.")
    headings = [line for line in document.splitlines() if line.startswith("## ")]
    assert headings == [TLDR_HEADING, *(s.splitlines()[0] for s in sections)]
    assert document.endswith("Third.\n")


def test_assemble_carries_the_same_frontmatter_block_transcript_md_has(
    tmp_path, frontmatter
):
    bundle = tmp_path / "bundle"
    document = assemble("Dense summary.", ["## [00:00:00] Intro\n\nFirst."], frontmatter)
    write_notes(bundle, document)

    assert (bundle / NOTES_NAME).read_text(encoding="utf-8") == document
    assert document.startswith(render_frontmatter(frontmatter))
    # Parsed out of `notes.md` itself: `read_frontmatter` deliberately reads
    # `transcript.md`, which is authoritative for status and which this stage
    # does not write.
    read_back = parse_frontmatter((bundle / NOTES_NAME).read_text(encoding="utf-8"))
    assert read_back is not None
    assert read_back.meta.ref.video_id == frontmatter.meta.ref.video_id
    assert read_back.status is BundleStatus.COMPLETE
    assert read_back.provenance.prompt_versions["chapter"] == CHAPTER_PROMPT_VERSION


def test_assemble_refuses_a_section_that_is_not_a_heading(frontmatter):
    with pytest.raises(ValueError, match="chunk boundaries"):
        assemble("Dense.", ["Just prose with no heading."], frontmatter)


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #


def test_synthesize_makes_one_call_per_chapter_plus_one_tldr(
    video_meta, transcript, frame_descriptions, frontmatter
):
    client = _section_client()
    document = _synthesize(video_meta, transcript, frame_descriptions, frontmatter, client)

    assert client.call_count == len(video_meta.chapters) + 1
    assert [c.request.model for c in client.calls] == ["claude-opus-5"] * 4
    systems = [c.request.system for c in client.calls]
    assert systems == [CHAPTER_SYSTEM] * 3 + [TLDR_SYSTEM]

    headings = [line for line in document.splitlines() if line.startswith("## ")]
    assert headings == [
        TLDR_HEADING,
        "## [00:00:00] Intro",
        "## [00:03:04] Architecture",
        "## [00:07:00] Wrapping up",
    ]


def test_sections_are_concatenated_in_chapter_order_not_call_order(
    video_meta, transcript, frame_descriptions, frontmatter
):
    shuffled = replace(video_meta, chapters=list(reversed(video_meta.chapters)))
    document = _synthesize(
        shuffled, transcript, frame_descriptions, frontmatter, _section_client()
    )
    starts = [
        int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        for m in (HEADING_RE.match(line) for line in document.splitlines())
        if m
    ]
    assert starts == sorted(starts)


def test_generated_sections_contain_no_cross_references(
    video_meta, transcript, frame_descriptions, frontmatter
):
    # The property the chunking design rests on. The detector is exercised
    # against known-bad prose below so that a detector which stopped detecting
    # cannot make this pass.
    document = _synthesize(
        video_meta, transcript, frame_descriptions, frontmatter, _section_client()
    )
    for section in document.split("\n## ")[1:]:
        assert cross_references(section) == [], section


@pytest.mark.parametrize(
    "prose",
    [
        "As described above, the backoff doubles.",
        "Recall that the queue is bounded.",
        "In the previous section the speaker introduced retries.",
        "Continuing from where the last chapter left off.",
        "See above for the flowchart.",
        "Earlier in this video the speaker set the goal.",
    ],
)
def test_the_cross_reference_detector_actually_detects(prose):
    assert cross_references(prose)


def test_the_cross_reference_detector_leaves_self_contained_prose_alone():
    assert cross_references(SECTION_BODIES["Architecture"]) == []
    assert cross_references(TLDR_BODY) == []


def test_the_model_used_is_the_one_provenance_records(
    video_meta, transcript, frame_descriptions, frontmatter
):
    other = replace(
        frontmatter,
        provenance=replace(frontmatter.provenance, notes_model="claude-opus-5-preview"),
    )
    client = _section_client()
    _synthesize(video_meta, transcript, frame_descriptions, other, client)
    assert {c.request.model for c in client.calls} == {"claude-opus-5-preview"}

    override = _section_client()
    _synthesize(
        video_meta,
        transcript,
        frame_descriptions,
        other,
        override,
        model="claude-opus-5",
    )
    assert {c.request.model for c in override.calls} == {"claude-opus-5"}
    # Never the cheap description model: D9 splits the models by job.
    assert frontmatter.provenance.description_model not in {
        c.request.model for c in client.calls
    }


def test_a_chapter_with_no_transcript_and_no_frames_costs_nothing(
    video_meta, transcript, frame_descriptions, frontmatter
):
    silent = Chapter(start=600, end=700, title="Outro music")
    meta = replace(video_meta, chapters=[*video_meta.chapters, silent])
    client = _section_client()
    document = _synthesize(meta, transcript, frame_descriptions, frontmatter, client)

    assert client.call_count == len(video_meta.chapters) + 1  # no call for the outro
    assert f"## [00:10:00] Outro music\n\n{EMPTY_SECTION_NOTE}" in document


def test_a_failed_chapter_is_retried_and_the_document_survives(
    video_meta, transcript, frame_descriptions, frontmatter, sleep_recorder
):
    # D19's retry is `RetryingClient`'s, not this module's. One chapter call
    # fails retryably; the chapter is the unit that is retried, and the document
    # still completes.
    inner = _section_client(raise_on={2: LLMTransportError("429", retryable=True)})
    client = RetryingClient(inner, sleep=sleep_recorder, jitter=lambda: 1.0)
    document = _synthesize(
        video_meta, transcript, frame_descriptions, frontmatter, client
    )

    assert inner.call_count == len(video_meta.chapters) + 2  # one extra attempt
    assert sleep_recorder.delays == [1.0]
    assert "## [00:03:04] Architecture" in document


def test_a_chapter_that_exhausts_its_retries_raises(
    video_meta, transcript, frame_descriptions, frontmatter, sleep_recorder
):
    inner = _section_client(fail_every_call=LLMTransportError("500", retryable=True))
    client = RetryingClient(inner, sleep=sleep_recorder, jitter=lambda: 1.0)
    with pytest.raises(LLMTransportError):
        _synthesize(video_meta, transcript, frame_descriptions, frontmatter, client)
    assert inner.call_count == 3  # attempts, then out -- not once per chapter


def test_notes_run_from_descriptions_json_with_no_vision_client(
    tmp_path, video_meta, transcript, frame_descriptions, frontmatter
):
    # M7's resume criterion: a bundle that already has descriptions.json
    # produces a complete notes.md while any vision call is an error.
    bundle = tmp_path / "bundle"
    write_frontmatter(bundle, replace(frontmatter, status=BundleStatus.PARTIAL))
    _write_descriptions(bundle, frame_descriptions)

    client = VisionRefusingClient(_section_client())
    document = _synthesize(
        video_meta, transcript, _read_descriptions(bundle), frontmatter, client
    )
    write_notes(bundle, document)

    assert client.text_client.structured_calls == []
    assert client.text_client.text_calls  # it did do the Opus work
    notes_md = (bundle / NOTES_NAME).read_text(encoding="utf-8")
    assert notes_md.count("## [") == len(video_meta.chapters)
    assert TLDR_HEADING in notes_md
    assert "t000412.jpg" in client.text_client.calls[1].request.prompt
    # The record the stage read is still complete, talking head and all.
    assert len(_read_descriptions(bundle)) == len(frame_descriptions)


def test_notes_md_is_written_atomically_over_an_existing_file(tmp_path, frontmatter):
    bundle = tmp_path / "bundle"
    document = assemble("Dense.", ["## [00:00:00] Intro\n\nFirst."], frontmatter)
    write_notes(bundle, document)
    second = assemble("Denser.", ["## [00:00:00] Intro\n\nSecond."], frontmatter)
    path = write_notes(bundle, second)

    assert path.read_text(encoding="utf-8") == second
    assert list(bundle.glob("*.tmp*")) == []


# --------------------------------------------------------------------------- #
# The blocked path
# --------------------------------------------------------------------------- #


def test_a_chapterless_video_raises_and_names_the_missing_prompt(
    video_meta, transcript, frame_descriptions, frontmatter
):
    chapterless = replace(video_meta, chapters=[])
    with pytest.raises(SegmentationUnavailable) as excinfo:
        _synthesize(
            chapterless, transcript, frame_descriptions, frontmatter, RaisingClient()
        )

    message = str(excinfo.value)
    assert "segmentation prompt" in message
    assert "not written" in message
    assert chapterless.ref.video_id in message
    # Catchable without importing this module, so the orchestrator can record it.
    assert isinstance(excinfo.value, NotImplementedError)


def test_segment_transcript_is_not_implemented(video_meta, transcript):
    with pytest.raises(NotImplementedError):
        segment_transcript(transcript, video_meta)


def test_the_chapterless_path_invents_no_segmentation():
    # The two ways of routing around the missing prompt, asserted absent: an
    # invented fourth prompt, and a fixed-interval fallback. Either would look
    # like the stage working.
    source = Path(notes_module.__file__).read_text(encoding="utf-8")
    versions = set(re.findall(r"\b[a-z_]+/\d+\b", source))
    assert not [v for v in versions if v.startswith("segment")]
    assert versions <= {CHAPTER_PROMPT_VERSION, TLDR_PROMPT_VERSION, "frame/1"}

    body = inspect.getsource(segment_transcript)
    assert "raise SegmentationUnavailable" in body
    assert not re.search(r"^\s+return\b", body, re.M), "segmentation returns nothing"


# --------------------------------------------------------------------------- #
# The live call (deselected by default; run with `-m api`)
# --------------------------------------------------------------------------- #


@pytest.mark.api
def test_a_real_chapter_produces_a_self_contained_section(
    video_meta, transcript, frame_descriptions
):
    """IMPLEMENTATION.md's first M7 criterion, against the real model.

    Deselected by default -- this one costs money. It is the only assertion that
    can show the prompt actually produces the heading format and the
    self-containment the fake tests take on trust.
    """
    client = RetryingClient(AnthropicClient())
    chapter = video_meta.chapters[1]
    section = synthesize_chapter(
        chapter,
        transcript,
        frames_for(chapter, frame_descriptions),
        video_meta,
        client=client,
        model="claude-opus-5",
    )

    assert section.splitlines()[0] == "## [00:03:04] Architecture"
    assert cross_references(section) == []


def test_a_heading_quoted_deep_in_prose_does_not_truncate_the_section():
    """Finding 11: the preamble search is bounded.

    An unbounded `find` matched the heading anywhere in the response, so a
    section whose prose quoted its own heading lost everything before the
    quotation -- silently, and only on the sections most worth keeping.
    """
    heading = "## [00:03:04] Architecture"
    body = "\n".join(
        [
            heading,
            "",
            "The speaker walks through the retry path.",
            "",
            f'They then read the slide title aloud: "{heading}".',
            "",
            "The section continues after that quotation.",
        ]
    )
    assert _ensure_heading(body, heading) == body.strip()
