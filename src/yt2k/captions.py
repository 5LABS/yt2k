"""Subtitle track -> a vocabulary list that fits whisper's prompt budget.

**This stage extracts a term list. It never flattens caption text.** Whisper's
initial prompt has a hard ceiling of 223 tokens and is silently truncated *from
the front* -- no error, no warning, no non-zero exit. Flattening a 2-hour caption
track therefore delivers roughly its last minute and discards the other 99%,
while looking exactly like it worked. Every shape decision in this module comes
out of that one fact; SPEC's "The initial-prompt budget (D5)" has the verified
mechanism and the numbers.

Three consequences worth stating at the top:

**Ordering is by frequency, not first appearance.** The budget binds long before
the material runs out -- ~150 tokens buys 30-50 comma-separated terms out of the
hundreds a real talk contains -- so the ordering *is* the selection. Ordering by
position keeps whatever the intro happened to mention.

**The budget is measured in characters, conservatively.** No tokenizer available
here agrees with whisper.cpp's: it tokenizes prompts by greedy longest-prefix
matching rather than BPE (upstream #1098), and `whisper_token_count()` exists in
the C API but `whisper-cli` does not expose it. Term lists run ~2.9 characters
per token, so `CHARS_PER_TOKEN` is 3 rather than the familiar 4 -- which
under-counts proper nouns by about a third and overflows silently.

**Track selection is ours, not yt-dlp's.** A manual track beats an
auto-generated one, and a track whose language matches the audio beats one that
does not -- a 35-term budget spent on translated vocabulary is a wholly wasted
prompt, and worse than an empty one, since it biases the decoder toward the
wrong language's spellings. So a track in another language is *rejected*, not
used as a fallback: `select_caption_track` returns `None` rather than reaching
for the 19 translations YouTube offers. That is also why the download passes
exactly one of `--write-subs` / `--write-auto-subs`: handing yt-dlp both lets it
make the manual-vs-automatic choice silently.

**What raises and what does not.** A video with no captions -- or none in the
audio's language -- returns `None`. That path runs constantly and must never
raise. `CaptionsError` is reserved for a tool that would not run or a payload
that would not parse. Callers that treat the prompt as optional (it is a bias,
not a constraint) may catch `CaptionsError` and carry on with `None`; callers
that would rather hear about it record `Stage.CAPTIONS`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from yt2k.metadata import UNKNOWN_LANGUAGE
from yt2k.types import VideoRef

__all__ = [
    "CAPTION_STEM",
    "CHARS_PER_TOKEN",
    "COMMON_WORDS",
    "DEFAULT_TOKEN_BUDGET",
    "MAX_TERM_CHARS",
    "MIN_JARGON_CHARS",
    "PREFERRED_FORMATS",
    "WHISPER_PROMPT_TOKEN_CEILING",
    "CaptionTrack",
    "CaptionsError",
    "CaptionsToolNotFound",
    "CommandRunner",
    "caption_text_from_file",
    "caption_tracks",
    "download_command",
    "extract_vocabulary",
    "fetch_caption_track",
    "max_prompt_chars",
    "parse_caption_text",
    "primary_language",
    "probe_command",
    "run_command",
    "select_caption_track",
    "vocabulary_prompt",
    "ytdlp_argv",
]


class CaptionsError(RuntimeError):
    """yt-dlp would not run, or what it produced would not parse.

    Not raised for a video that simply has no usable captions -- that is a
    `None` return, because it is the common case rather than a fault.
    """


class CaptionsToolNotFound(CaptionsError):
    """`yt-dlp` could not be executed at all.

    A subclass, so a per-video handler still catches it, and a distinct type so
    the caller can tell "this video has no captions I can use" from "this
    machine cannot fetch captions for any video".
    """


#: Conservative characters-per-token for a comma-separated term list. See the
#: module docstring: measured at ~2.9, so 3 -- never 4.
CHARS_PER_TOKEN = 3

#: SPEC's budget: ~150 of whisper's 223, leaving headroom for the rolling
#: context that `--carry-initial-prompt` re-prepends to every window.
DEFAULT_TOKEN_BUDGET = 150

#: Whisper's structural ceiling: 448 decoder positions, half reserved for prompt
#: conditioning, minus the `<|startofprev|>` marker. Cannot be raised.
WHISPER_PROMPT_TOKEN_CEILING = 223

#: A "term" longer than this is a URL, a run-together caption artefact or a
#: timestamp -- never vocabulary worth a tenth of the budget.
MAX_TERM_CHARS = 40

#: How long an uncapitalised, unknown word must be before it counts as jargon.
#: Lower and ordinary speech leaks in; higher and `codec`, `tensor`, `kernel`
#: are lost.
MIN_JARGON_CHARS = 7

#: Subtitle formats in the order we would rather have them. `json3` is
#: structured and unambiguous; the `srv*` family and `ttml` are XML; `vtt` needs
#: cue-text cleaning. `best` is not a real ext, so it is not listed.
PREFERRED_FORMATS = ("json3", "srv3", "srv2", "srv1", "ttml", "vtt")

#: The output stem the download writes under. yt-dlp appends `.<lang>.<ext>`.
CAPTION_STEM = "captions"


# --------------------------------------------------------------------------- #
# Subprocess plumbing
# --------------------------------------------------------------------------- #


class CommandRunner(Protocol):
    """How this module reaches a subprocess.

    A parameter rather than a hard `subprocess.run` so the whole of track
    selection, download-argument assembly and parsing is testable without the
    network -- which matters here more than elsewhere, because the interesting
    cases are the shapes of yt-dlp's payload, and those are captured fixtures.
    """

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]: ...


def run_command(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run `argv`, capturing both streams. Never raises on a non-zero exit.

    Deliberately not imported from `media.py`, which has a near-identical
    helper: the captions stage runs before any media is fetched, and a caption
    failure that reported itself as a *media* error would send whoever reads the
    log to the wrong stage. Fifteen duplicated lines are cheaper than that.
    """
    try:
        return subprocess.run(list(argv), capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise CaptionsToolNotFound(f"{argv[0]} is not installed or not on PATH") from exc
    except OSError as exc:  # not executable, wrong architecture, ...
        raise CaptionsToolNotFound(f"cannot run {argv[0]}: {exc}") from exc


def ytdlp_argv() -> list[str]:
    """The console script if it is on PATH, else the module.

    yt-dlp is a Python dependency of this project, so `python -m yt_dlp` always
    works even when `bin/` is not on PATH.
    """
    script = shutil.which("yt-dlp")
    return [script] if script else [sys.executable, "-m", "yt_dlp"]


def probe_command(ref: VideoRef) -> list[str]:
    """List what tracks exist. `--no-playlist` so a `&list=` URL stays one video."""
    return [*ytdlp_argv(), "--no-playlist", "--no-warnings", "--skip-download", "-J", ref.url]


def download_command(ref: VideoRef, track: CaptionTrack, *, dest: Path) -> list[str]:
    """Fetch exactly the track already chosen, into `dest`.

    One of `--write-subs` / `--write-auto-subs`, never both: with both, yt-dlp
    resolves manual-vs-automatic itself and the selection this module just made
    against the audio language would be quietly overridden.

    The URLs in yt-dlp's payload are signed and some need impersonation, so the
    fetch goes back through yt-dlp rather than through `urllib` with the URL we
    already hold.
    """
    write_flag = "--write-auto-subs" if track.automatic else "--write-subs"
    return [
        *ytdlp_argv(),
        "--no-playlist",
        "--no-progress",
        "--no-warnings",
        "--skip-download",
        write_flag,
        "--sub-langs",
        track.language,
        "--sub-format",
        f"{track.ext}/best",
        "-o",
        str(dest / f"{CAPTION_STEM}.%(ext)s"),
        ref.url,
    ]


# --------------------------------------------------------------------------- #
# Track selection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CaptionTrack:
    """One subtitle track on offer, after a format has been picked for it."""

    language: str  # yt-dlp's key: "en", "en-US", "en-orig", "zh-Hant", ...
    ext: str
    url: str
    automatic: bool
    name: str = ""

    @property
    def primary_language(self) -> str:
        return primary_language(self.language)


def primary_language(code: str) -> str:
    """The primary subtag, lowercased: `en-US` -> `en`, `en-orig` -> `en`.

    Region and script subtags are dropped rather than compared. `en-US` captions
    on `en-GB` audio are the same vocabulary; treating them as a mismatch would
    throw away the prompt on most of YouTube.

    An absent code answers `""` rather than raising: `VideoMeta.language` comes
    out of yt-dlp's payload, which does not always have one, and the caller for
    whom that is true is the one on the every-video path.
    """
    if not code:
        return ""
    return re.split(r"[-_]", code.strip().lower(), maxsplit=1)[0]


def _track_from_formats(language: str, formats: Any, *, automatic: bool) -> CaptionTrack | None:
    """Pick this language's best available format. `None` if it offers none."""
    if not isinstance(formats, list):
        return None
    by_ext: dict[str, dict[str, Any]] = {}
    for entry in formats:
        if isinstance(entry, dict) and entry.get("url"):
            by_ext.setdefault(str(entry.get("ext", "")), entry)
    for ext in PREFERRED_FORMATS:
        entry = by_ext.get(ext)
        if entry is not None:
            return CaptionTrack(
                language=language,
                ext=ext,
                url=str(entry["url"]),
                automatic=automatic,
                name=str(entry.get("name", "")),
            )
    return None


def caption_tracks(payload: dict[str, Any]) -> list[CaptionTrack]:
    """Every track in a `yt-dlp -J` payload that we know how to read."""
    tracks: list[CaptionTrack] = []
    for key, automatic in (("subtitles", False), ("automatic_captions", True)):
        section = payload.get(key)
        if not isinstance(section, dict):
            continue
        for language, formats in section.items():
            track = _track_from_formats(str(language), formats, automatic=automatic)
            if track is not None:
                tracks.append(track)
    return tracks


def _original_track(payload: dict[str, Any]) -> CaptionTrack | None:
    """The `-orig` automatic track, if the payload has one.

    YouTube publishes machine translations of the ASR track under every
    language code; the `-orig` suffix marks the one that is not a
    translation. It is therefore the only track that can be chosen without
    knowing the audio language.
    """
    originals = [
        track
        for track in caption_tracks(payload)
        if track.automatic and track.language.strip().lower().endswith("-orig")
    ]
    if not originals:
        return None
    return min(
        originals,
        key=lambda track: (
            PREFERRED_FORMATS.index(track.ext),
            track.language.strip().lower(),
        ),
    )


def select_caption_track(payload: dict[str, Any], audio_language: str) -> CaptionTrack | None:
    """The best track whose language matches the audio, or `None`.

    Preference order, most significant first:

    1. **Manual over automatic.** Human captions carry the spelling of the
       proper nouns this exists to fix; ASR captions get them wrong in exactly
       the way whisper is about to.
    2. **Exact code over primary-subtag match.** `en-US` for `en-US` audio
       before plain `en`.
    3. **`-orig` over its siblings, among automatic tracks.** YouTube publishes
       machine translations of the ASR track under every language code; the
       `-orig` suffix marks the one that is not a translation.
    4. Then by format preference, then by code, for a deterministic answer.

    **When the audio language is unknown** (`metadata` records `"und"`, which
    is common), this falls back to the `-orig` automatic track. That is a
    match, not a guess: YouTube's `-orig` suffix marks the ASR track taken
    from the audio itself rather than a machine translation of it, so it is
    in the audio's language by construction.

    Returning `None` there instead — which is what this did — meant D5
    silently switched itself off on those videos: no vocabulary prompt, no
    error, nothing in provenance saying the prompt was absent, and a whisper
    run that looks identical to a working one. `None` is still the answer
    when there is no `-orig` track either, because then any choice really
    would be a guess and an absent prompt is the better failure.
    """
    wanted = primary_language(audio_language)
    if not wanted or wanted == UNKNOWN_LANGUAGE:
        return _original_track(payload)
    exact = audio_language.strip().lower() if audio_language else ""
    candidates = [t for t in caption_tracks(payload) if t.primary_language == wanted]
    if not candidates:
        return None

    def rank(track: CaptionTrack) -> tuple[int, int, int, int, str]:
        code = track.language.strip().lower()
        return (
            0 if not track.automatic else 1,
            0 if code == exact else 1,
            0 if code.endswith("-orig") else 1,
            PREFERRED_FORMATS.index(track.ext),
            code,
        )

    return min(candidates, key=rank)


# --------------------------------------------------------------------------- #
# Caption parsing
# --------------------------------------------------------------------------- #

_VTT_TIMING = re.compile(r"-->")
_VTT_TAG = re.compile(r"<[^>]*>")
_VTT_CUE_ID = re.compile(r"^(\d+|WEBVTT.*|NOTE\b.*|STYLE|REGION|Kind:.*|Language:.*)$")


def _from_json3(raw: str) -> str:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CaptionsError(f"caption track is not valid json3: {exc}") from exc
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        return ""
    lines: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list):
            continue
        piece = "".join(
            str(seg.get("utf8", "")) for seg in segs if isinstance(seg, dict)
        ).strip()
        if piece:
            lines.append(piece)
    return _collapse(lines)


def _from_xml(raw: str) -> str:
    """srv1/srv2/srv3/ttml. All three are "text lives in the leaves" XML."""
    try:
        root = ET.fromstring(raw)  # noqa: S314 - yt-dlp output, not user input
    except ET.ParseError as exc:
        raise CaptionsError(f"caption track is not valid XML: {exc}") from exc
    lines = [text.strip() for text in root.itertext() if text and text.strip()]
    return _collapse(lines)


def _from_vtt(raw: str) -> str:
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = _VTT_TAG.sub("", line).strip()
        if not stripped or _VTT_TIMING.search(line) or _VTT_CUE_ID.match(stripped):
            continue
        lines.append(stripped)
    return _collapse(lines)


def _collapse(lines: Sequence[str]) -> str:
    """Join cues, dropping a cue that repeats the one before it.

    Rolling auto-caption formats emit each line twice as the window scrolls.
    Left in, the duplication inflates every count equally -- harmless for
    ordering -- but it also doubles the text a long track has to be scanned
    from, so it goes.
    """
    out: list[str] = []
    for line in lines:
        if not out or line != out[-1]:
            out.append(line)
    return " ".join(out)


def parse_caption_text(raw: str, ext: str) -> str:
    """Caption markup -> plain text. Unknown extensions are read as VTT-ish.

    Raises `CaptionsError` on markup that does not parse; returns `""` for a
    track that parses to no cues, which the caller reads as "no usable track".
    """
    kind = ext.lower().lstrip(".")
    if kind == "json3":
        return _from_json3(raw)
    if kind in {"srv1", "srv2", "srv3", "ttml", "xml", "dfxp"}:
        return _from_xml(raw)
    return _from_vtt(raw)


def caption_text_from_file(path: Path) -> str:
    """Read and parse a subtitle file, choosing the parser by its extension."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    return parse_caption_text(raw, path.suffix)


# --------------------------------------------------------------------------- #
# Vocabulary extraction
# --------------------------------------------------------------------------- #

# Whitespace-separated rather than a list literal so the whole filter stays
# readable and diffable; `COMMON_WORDS` below is what the module uses.
_COMMON_WORDS_TEXT = """
    a about above actually after again against ah all almost along already also although always
    am among an and another any anybody anymore anyone anything anyway are around as ask at
    away back bad basically be because become been before begin behind being below best better
    between big both but by call called can cannot come comes coming completely could couldn't
    course create day days definitely did didn't different do does doesn't doing don't done
    down during each early easy either else end enough entire especially essentially even ever
    every everybody everyone everything exactly example examples expect fact far feel few find
    fine first for form found from full further general generally get gets getting give given go
    goes going gone good got great group had half happen happens hard has have haven't having he
    her here hers herself high him himself his hmm hold home hope how however huge huh i idea if
    important in indeed inside instead interesting into is isn't it its itself just keep kind
    know known large last late later least leave less let let's like likely little long look
    looking looks lot lots made make makes making many may maybe me mean means might mind mine
    minute moment more most move much must my myself name near need needs never new next nice no
    nobody none nor not nothing now number obviously of off often oh okay old on once one only
    open or order other others ought our ours ourselves out outside over own part particular
    particularly people per perhaps person piece place please point possible pretty probably
    problem problems process put question questions quick quite rather read real really reason
    remember right run said same saw say saying says second see seem seems seen sense set
    several shall she should shouldn't show side similar simple simply since single small so
    some somebody somehow someone something sometimes somewhat somewhere soon sort sorry sound
    specific specifically speak start started still stop stuff such super suppose sure take
    taken takes talk talking tell ten than thank thanks that that's the their theirs them
    themselves then there therefore these they thing things think this those though thought
    three through throughout thus time times to today together too took top toward towards true
    try trying turn two uh um under understand until up upon us use used useful uses using
    usually very video videos want wants was wasn't watch way ways we welcome well went were
    what whatever when where whether which while who whole whom whose why will with within
    without won't word words work working works world would wouldn't yeah year years yep yes yet
    you your yours yourself
    """

#: Words that are never vocabulary. Function words, the verbs and adjectives any
#: transcript is made of, and spoken-caption filler. A filter, not a frequency
#: model: what it misses costs a slot in the prompt, not correctness. The long
#: entries earn their place -- `something` and `basically` would otherwise clear
#: `MIN_JARGON_CHARS` and outrank a proper noun mentioned twice.
COMMON_WORDS: frozenset[str] = frozenset(_COMMON_WORDS_TEXT.split())

#: Punctuation that is never part of a term at its edges. `+ # . _ - /` survive
#: *inside* one: they are load-bearing in `C++`, `C#`, `numpy.array`,
#: `snake_case` and `self-attention`. Dashes are stripped at the edges, so a
#: caption's em-dash does not emit `--max-context`-shaped vocabulary.
_EDGE_PUNCTUATION = " \t\r\n\"'`“”‘’()[]{}<>«»,;:!?…*&%$@~|\\^=-–—‒"

_SENTENCE_ENDINGS = (".", "!", "?", ":", ";", "…")

#: Possessive endings. `Google's` and `Google` are one term and one budget slot,
#: and the apostrophe form is not what whisper should be biased toward.
_POSSESSIVES = ("'s", "’s", "'S", "’")


def max_prompt_chars(token_budget: int = DEFAULT_TOKEN_BUDGET) -> int:
    """The character budget a `token_budget`-token prompt gets. See `CHARS_PER_TOKEN`."""
    _check_budget(token_budget)
    return token_budget * CHARS_PER_TOKEN


def _check_budget(token_budget: int) -> None:
    if token_budget < 1:
        raise ValueError(f"token_budget must be >= 1, got {token_budget}")
    if token_budget > WHISPER_PROMPT_TOKEN_CEILING:
        raise ValueError(
            f"token_budget must be <= {WHISPER_PROMPT_TOKEN_CEILING} "
            f"(whisper's hard prompt ceiling), got {token_budget}"
        )


def _clean(raw: str) -> str:
    token = raw.strip(_EDGE_PUNCTUATION)
    # A trailing period is sentence punctuation; an internal one is `numpy.array`.
    token = token.rstrip(".-/_")
    for possessive in _POSSESSIVES:
        if len(token) > len(possessive) and token.endswith(possessive):
            return token[: -len(possessive)]
    return token


def _scan(text: str) -> tuple[Counter[str], dict[str, Counter[str]], Counter[str]]:
    """Count occurrences, surface forms, and mid-sentence capitalisations."""
    counts: Counter[str] = Counter()
    forms: dict[str, Counter[str]] = {}
    capitalised_mid_sentence: Counter[str] = Counter()
    sentence_start = True
    for raw in text.split():
        token = _clean(raw)
        tail = raw.rstrip("\"'”’)]}")
        next_is_sentence_start = tail.endswith(_SENTENCE_ENDINGS)
        if token and any(ch.isalpha() for ch in token):
            key = token.casefold()
            counts[key] += 1
            forms.setdefault(key, Counter())[token] += 1
            if not sentence_start and token[:1].isupper():
                capitalised_mid_sentence[key] += 1
        sentence_start = next_is_sentence_start
    return counts, forms, capitalised_mid_sentence


def _casing_is_informative(forms: dict[str, Counter[str]]) -> bool:
    """False for an all-caps or all-lowercase track, where case says nothing.

    Plenty of ASR tracks are one or the other. Reading `THE` as an acronym or
    concluding a track has no proper nouns because none are capitalised are both
    silent failures, so when case carries no signal the rarity path does the
    work alone.
    """
    alphabetic = [
        form
        for counter in forms.values()
        for form in counter
        if len(form) > 1 and form.isalpha()
    ]
    if not alphabetic:
        return False
    upper = sum(1 for form in alphabetic if form.isupper())
    mixed = sum(1 for form in alphabetic if not form.islower())
    return upper / len(alphabetic) < 0.6 and mixed > 0


def _is_identifier(form: str, *, casing_is_informative: bool) -> bool:
    """Code-shaped: an identifier, version, acronym or product name.

    Deliberately case-*insensitive* checks first, so an all-caps track still
    surfaces `k8s` and `gpt-4`.
    """
    if "_" in form or "+" in form or "#" in form:
        return True
    if "." in form and all(len(part) >= 2 for part in form.split(".")):
        return True
    has_letter = any(ch.isalpha() for ch in form)
    has_digit = any(ch.isdigit() for ch in form)
    if has_letter and has_digit:
        return True
    if not casing_is_informative:
        return False
    body = form[1:]
    if any(ch.isupper() for ch in body) and not form.isupper():
        return True  # PyTorch, gRPC, JavaScript
    return form.isupper() and 2 <= len(form) <= 6 and form.casefold() not in COMMON_WORDS


def _preferred_form(counter: Counter[str]) -> str:
    """The form to emit: the commonest, preferring a capitalised one on a tie."""
    return max(counter.items(), key=lambda item: (item[1], item[0][:1].isupper(), item[0]))[0]


def _tier(form: str, key: str, *, cap_mid: int, casing_is_informative: bool) -> int | None:
    """0 identifiers, 1 proper nouns, 2 rare words. `None` for "not vocabulary".

    Tiers rather than one blended score: a proper noun said twice is worth more
    to whisper than an unusual-but-ordinary word said thirty times, and pure
    frequency ranks them the other way round.
    """
    if len(form) < 2 or len(form) > MAX_TERM_CHARS:
        return None
    if _is_identifier(form, casing_is_informative=casing_is_informative):
        return 0
    if key in COMMON_WORDS:
        return None
    if casing_is_informative and form[:1].isupper() and cap_mid > 0:
        return 1
    if len(key) >= MIN_JARGON_CHARS:
        return 2
    return None


def _ranked_terms(caption_text: str) -> list[str]:
    counts, forms, cap_mid = _scan(caption_text)
    informative = _casing_is_informative(forms)
    scored: list[tuple[int, int, int, str, str]] = []
    for key, count in counts.items():
        form = _preferred_form(forms[key])
        tier = _tier(
            form, key, cap_mid=cap_mid[key], casing_is_informative=informative
        )
        if tier is None:
            continue
        # Frequency first, then length as a rarity proxy, then the term itself so
        # the same track always produces the same prompt.
        scored.append((tier, -count, -len(form), key, form))
    scored.sort()
    return [form for *_, form in scored]


def _fit(terms: Sequence[str], max_chars: int) -> list[str]:
    """Greedily pack ranked terms into `max_chars` of `", "`-joined string.

    A term that does not fit is skipped rather than ending the fill: the budget
    is scarce enough that leaving 20 characters unused to preserve rank order is
    the worse trade. Order among the terms that do fit is unchanged.
    """
    chosen: list[str] = []
    used = 0
    for term in terms:
        cost = len(term) + (2 if chosen else 0)
        if used + cost > max_chars:
            continue
        chosen.append(term)
        used += cost
    return chosen


def extract_vocabulary(
    caption_text: str, *, token_budget: int = DEFAULT_TOKEN_BUDGET
) -> list[str]:
    """Deduplicated proper nouns, jargon and identifiers, best first.

    Ordered by frequency within tier, never by first appearance, and cut to what
    fits `token_budget` -- `", ".join(result)` is guaranteed no longer than
    `max_prompt_chars(token_budget)`.

    Deduplication is case-insensitive, keeping the commonest surface form, so
    `Kubernetes` and `kubernetes` are one term and one budget slot.
    """
    limit = max_prompt_chars(token_budget)
    return _fit(_ranked_terms(caption_text), limit)


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #


def _probe(ref: VideoRef, *, runner: CommandRunner) -> dict[str, Any]:
    result = runner(probe_command(ref))
    if result.returncode != 0:
        raise CaptionsError(_why("listing caption tracks", result))
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise CaptionsError(f"yt-dlp did not return JSON for {ref.video_id}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CaptionsError(f"yt-dlp returned a {type(payload).__name__}, not an object")
    return payload


def _why(what: str, result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout or "").strip()
    tail = "\n".join(detail.splitlines()[-8:])
    return f"{what} failed (exit {result.returncode}){': ' + tail if tail else ''}"


def _written_subtitle(dest: Path, track: CaptionTrack) -> Path | None:
    """The file yt-dlp wrote, which is named `captions.<lang>.<ext>`.

    Matched by stem rather than by reconstructing the name: yt-dlp normalises
    some language codes on the way out, and guessing wrong here would read as
    "this video has no captions".
    """
    written = sorted(p for p in dest.glob(f"{CAPTION_STEM}.*") if p.is_file())
    if not written:
        return None
    for candidate in written:
        if candidate.name.lower().endswith(f".{track.language.lower()}.{track.ext}"):
            return candidate
    return written[0]


def fetch_caption_track(
    ref: VideoRef, audio_language: str, *, runner: CommandRunner = run_command
) -> str | None:
    """The best usable caption track for `ref` as plain text, or `None`.

    `None` -- never an exception -- for a video with no captions, no captions in
    the audio's language, an unknown audio language, or a track that turns out
    to be empty. `CaptionsError` if yt-dlp could not be run or its output could
    not be parsed.

    Two invocations: one to see what exists, one to fetch the one track chosen.
    The listing duplicates the metadata stage's `-J` call; the signature
    IMPLEMENTATION.md fixes takes a `VideoRef`, not a payload, so there is
    nowhere to pass the already-fetched one through.
    """
    track = select_caption_track(_probe(ref, runner=runner), audio_language)
    if track is None:
        return None
    with tempfile.TemporaryDirectory(prefix=f"yt2k-captions-{ref.video_id}-") as raw_dir:
        dest = Path(raw_dir)
        result = runner(download_command(ref, track, dest=dest))
        if result.returncode != 0:
            raise CaptionsError(_why(f"fetching the {track.language} caption track", result))
        path = _written_subtitle(dest, track)
        if path is None:
            # Listed a moment ago, absent now: not this video's fault, and not
            # something to fail a bundle over.
            return None
        text = caption_text_from_file(path)
    return text or None


def vocabulary_prompt(
    ref: VideoRef,
    audio_language: str,
    *,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    runner: CommandRunner = run_command,
) -> str | None:
    """The `--prompt` string for whisper, or `None` if there is nothing to say.

    A comma-separated term list within `token_budget`, ready to hand to
    `transcribe(..., vocabulary_prompt=...)`. `None` rather than `""`: whisper's
    prompt handling treats an empty prompt as a prompt, and the two cases want
    different behaviour from the caller.
    """
    _check_budget(token_budget)
    caption_text = fetch_caption_track(ref, audio_language, runner=runner)
    if caption_text is None:
        return None
    terms = extract_vocabulary(caption_text, token_budget=token_budget)
    if not terms:
        return None
    return ", ".join(terms)
