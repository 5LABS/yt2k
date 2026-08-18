"""M3 — captions -> vocabulary.

The failures this file is written to catch are all silent ones:

* A flattened caption track. Whisper truncates an over-long prompt from the
  front with no diagnostic, so "we sent it the whole track" and "we sent it the
  last minute of the track" are indistinguishable from the outside.
* A budget measured at 4 characters per token. Off by a third on exactly the
  proper nouns this stage exists for, and the overflow is the truncation above.
* A track in the wrong language. Produces a full, well-formed, entirely wasted
  prompt.
* A raise on the no-captions path, which is the commonest path there is.

Nothing here touches the network: `FakeYtDlp` answers the probe from a captured
payload and writes the subtitle file the download would have written. The one
real fetch is marked `network` and deselected by default.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from yt2k.captions import (
    CHARS_PER_TOKEN,
    DEFAULT_TOKEN_BUDGET,
    MIN_JARGON_CHARS,
    WHISPER_PROMPT_TOKEN_CEILING,
    CaptionsError,
    CaptionsToolNotFound,
    CaptionTrack,
    caption_tracks,
    download_command,
    extract_vocabulary,
    fetch_caption_track,
    max_prompt_chars,
    parse_caption_text,
    primary_language,
    probe_command,
    run_command,
    select_caption_track,
    vocabulary_prompt,
)
from yt2k.types import VideoRef

# --------------------------------------------------------------------------- #
# Doubles and helpers
# --------------------------------------------------------------------------- #


def _completed(argv, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(list(argv), returncode, stdout, stderr)


class FakeYtDlp:
    """A `CommandRunner` that answers the probe and writes the subtitle file.

    Records every argv, so the "exactly one download, and only when a track was
    selected" assertions are made against invocations rather than inferred.
    """

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        *,
        subtitle: str | None = None,
        subtitle_ext: str | None = None,
        probe_returncode: int = 0,
        probe_stdout: str | None = None,
        download_returncode: int = 0,
        stderr: str = "",
        write_file: bool = True,
    ) -> None:
        self.payload = payload if payload is not None else {}
        self.subtitle = subtitle
        self.subtitle_ext = subtitle_ext
        self.probe_returncode = probe_returncode
        self.probe_stdout = probe_stdout
        self.download_returncode = download_returncode
        self.stderr = stderr
        self.write_file = write_file
        self.calls: list[list[str]] = []

    # -- introspection ----------------------------------------------------- #

    @property
    def probes(self) -> list[list[str]]:
        return [argv for argv in self.calls if "-J" in argv]

    @property
    def downloads(self) -> list[list[str]]:
        return [argv for argv in self.calls if "-J" not in argv]

    # -- the runner protocol ----------------------------------------------- #

    def __call__(self, argv) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        if "-J" in argv:
            stdout = self.probe_stdout
            if stdout is None:
                stdout = json.dumps(self.payload)
            return _completed(argv, self.probe_returncode, stdout, self.stderr)
        if self.download_returncode == 0 and self.write_file:
            self._write(argv)
        return _completed(argv, self.download_returncode, "", self.stderr)

    def _write(self, argv: list[str]) -> None:
        template = Path(argv[argv.index("-o") + 1])
        language = argv[argv.index("--sub-langs") + 1]
        ext = self.subtitle_ext or argv[argv.index("--sub-format") + 1].split("/")[0]
        body = self.subtitle if self.subtitle is not None else json3(["nothing much"])
        template.parent.mkdir(parents=True, exist_ok=True)
        (template.parent / f"captions.{language}.{ext}").write_text(body, encoding="utf-8")


def track_formats(*exts: str, name: str = "English") -> list[dict[str, str]]:
    return [{"ext": ext, "url": f"https://example.invalid/{ext}", "name": name} for ext in exts]


def payload_with(
    *, subtitles: dict[str, Any] | None = None, automatic: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "id": "vid",
        "subtitles": subtitles if subtitles is not None else {},
        "automatic_captions": automatic if automatic is not None else {},
    }


def json3(lines) -> str:
    events = [{"tStartMs": i * 1000, "segs": [{"utf8": line}]} for i, line in enumerate(lines)]
    return json.dumps({"wireMagic": "pb3", "events": events})


@pytest.fixture
def ref() -> VideoRef:
    return VideoRef(
        video_id="8aGhZQkoFbQ",
        url="https://www.youtube.com/watch?v=8aGhZQkoFbQ",
        title="A talk with captions",
        channel="Some Channel",
    )


#: Three proper nouns with hand-counted lengths, used by the budget tests.
#: `Kubernetes` 10, `Zygotron` 8, `Helmholtz` 9.
HAND_COUNTED_TEXT = (
    "We deployed Kubernetes today. Running Kubernetes here, and Kubernetes there. "
    "The Zygotron operator watched. Watching Zygotron closely. Then Helmholtz spoke."
)


# --------------------------------------------------------------------------- #
# The no-captions path — runs constantly, must never raise
# --------------------------------------------------------------------------- #


def test_video_with_no_caption_sections_returns_none(ref):
    """Not every payload even has the keys. This is the commonest path there is."""
    runner = FakeYtDlp({"id": "vid"})

    assert fetch_caption_track(ref, "en", runner=runner) is None
    assert runner.downloads == [], "nothing was selected; nothing should have been fetched"


def test_video_with_empty_caption_sections_returns_none(ref):
    runner = FakeYtDlp(payload_with())

    assert fetch_caption_track(ref, "en", runner=runner) is None
    assert vocabulary_prompt(ref, "en", runner=runner) is None


def test_track_with_no_usable_format_returns_none(ref):
    """A language key whose format list is empty, or has no URL, is not a track."""
    runner = FakeYtDlp(payload_with(subtitles={"en": [], "en-GB": [{"ext": "json3"}]}))

    assert caption_tracks(runner.payload) == []
    assert fetch_caption_track(ref, "en", runner=runner) is None


def test_empty_track_returns_none_rather_than_an_empty_prompt(ref):
    """A track that parses to no cues is not a usable track."""
    runner = FakeYtDlp(
        payload_with(subtitles={"en": track_formats("json3")}), subtitle=json3([])
    )

    assert fetch_caption_track(ref, "en", runner=runner) is None
    assert vocabulary_prompt(ref, "en", runner=runner) is None


def test_track_listed_then_absent_returns_none(ref):
    """yt-dlp exited 0 and wrote nothing. Odd, but not worth failing a bundle."""
    runner = FakeYtDlp(payload_with(subtitles={"en": track_formats("json3")}), write_file=False)

    assert fetch_caption_track(ref, "en", runner=runner) is None


def test_captions_of_only_common_words_yield_no_prompt(ref):
    """`None`, not `""`. An empty prompt is still a prompt to whisper."""
    runner = FakeYtDlp(
        payload_with(subtitles={"en": track_formats("json3")}),
        subtitle=json3(["so this is the thing that we are going to do today", "and that is it"]),
    )

    assert vocabulary_prompt(ref, "en", runner=runner) is None


# --------------------------------------------------------------------------- #
# Track selection: language and provenance
# --------------------------------------------------------------------------- #


def test_language_mismatch_is_rejected_with_19_tracks_on_offer(ytdlp_payload):
    """The whole point: a wrong-language track is worse than no prompt at all.

    The chaptered fixture offers 19 manual tracks. A `sv` video matches none of
    them, and the answer is `None` -- not "here are 35 Korean terms".
    """
    payload = ytdlp_payload("video_with_chapters")
    assert len(payload["subtitles"]) == 19

    assert select_caption_track(payload, "sv") is None
    assert select_caption_track(payload, "sv-SE") is None


def test_matching_track_is_chosen_from_among_the_mismatched_ones(ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")

    for wanted in ("ko", "de", "ja", "zh-CN"):
        track = select_caption_track(payload, wanted)
        assert track is not None
        assert track.primary_language == primary_language(wanted)


def test_manual_track_beats_automatic(ytdlp_payload):
    """`en` appears in both sections of the chaptered fixture. Manual wins."""
    payload = ytdlp_payload("video_with_chapters")
    assert "en" in payload["subtitles"]
    assert "en" in payload["automatic_captions"]

    track = select_caption_track(payload, payload["language"])  # "en-US"

    assert track is not None
    assert track.automatic is False
    assert track.language == "en"


def test_automatic_is_used_when_no_manual_track_matches(ytdlp_payload):
    """`fr` exists only in `automatic_captions` in the chapterless fixture."""
    payload = ytdlp_payload("video_no_chapters")
    assert "fr" not in payload["subtitles"]

    track = select_caption_track(payload, "fr")

    assert track is not None
    assert track.automatic is True
    assert track.language == "fr"


def test_region_and_script_subtags_still_match(ytdlp_payload):
    """`de-DE` captions on `de` audio are the same vocabulary."""
    payload = ytdlp_payload("video_no_chapters")

    assert select_caption_track(payload, "de").language == "de-DE"
    assert select_caption_track(payload, "es").language == "es-419"
    assert select_caption_track(payload, "pt-PT").language == "pt-BR"


def test_exact_code_beats_a_primary_subtag_match():
    payload = payload_with(
        subtitles={"en": track_formats("json3"), "en-US": track_formats("json3")}
    )

    assert select_caption_track(payload, "en-US").language == "en-US"
    assert select_caption_track(payload, "en").language == "en"


def test_orig_is_preferred_among_automatic_tracks():
    """`-orig` marks the ASR original; its siblings are machine translations."""
    payload = payload_with(
        automatic={"en": track_formats("json3"), "en-orig": track_formats("json3")}
    )

    assert select_caption_track(payload, "en-GB").language == "en-orig"


def test_unknown_audio_language_selects_nothing():
    """With nothing to match against, any pick is a guess that may waste the budget."""
    payload = payload_with(subtitles={"en": track_formats("json3")})

    assert select_caption_track(payload, "") is None
    assert select_caption_track(payload, "   ") is None


def test_format_preference_is_json3_first():
    payload = payload_with(subtitles={"en": track_formats("vtt", "srv1", "json3")})

    assert select_caption_track(payload, "en").ext == "json3"


def test_a_language_offering_only_vtt_is_still_usable():
    payload = payload_with(subtitles={"en": track_formats("vtt")})

    assert select_caption_track(payload, "en").ext == "vtt"


def test_selection_is_deterministic(ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")

    assert select_caption_track(payload, "en-US") == select_caption_track(payload, "en-US")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def test_probe_command_stays_on_one_video(ref):
    argv = probe_command(ref)

    assert "--no-playlist" in argv, "a `&list=` URL would enumerate the whole playlist"
    assert "-J" in argv
    assert argv[-1] == ref.url


def test_download_command_asks_for_exactly_the_chosen_kind(ref, tmp_path):
    manual = CaptionTrack(language="en", ext="json3", url="u", automatic=False)
    automatic = CaptionTrack(language="en", ext="json3", url="u", automatic=True)

    manual_argv = download_command(ref, manual, dest=tmp_path)
    automatic_argv = download_command(ref, automatic, dest=tmp_path)

    # Both flags together hands the manual-vs-automatic choice back to yt-dlp,
    # which is the decision this module just made against the audio language.
    assert "--write-subs" in manual_argv and "--write-auto-subs" not in manual_argv
    assert "--write-auto-subs" in automatic_argv and "--write-subs" not in automatic_argv
    for argv in (manual_argv, automatic_argv):
        assert argv[argv.index("--sub-langs") + 1] == "en"
        assert argv[argv.index("--sub-format") + 1] == "json3/best"
        assert "--skip-download" in argv
        assert "--no-playlist" in argv


# --------------------------------------------------------------------------- #
# Errors: what raises, what does not
# --------------------------------------------------------------------------- #


def test_probe_failure_raises_with_the_tools_own_stderr(ref):
    runner = FakeYtDlp(probe_returncode=1, stderr="ERROR: Private video")

    with pytest.raises(CaptionsError, match="Private video"):
        fetch_caption_track(ref, "en", runner=runner)


def test_unparseable_probe_output_raises(ref):
    runner = FakeYtDlp(probe_stdout="not json at all")

    with pytest.raises(CaptionsError, match="did not return JSON"):
        fetch_caption_track(ref, "en", runner=runner)


def test_probe_output_that_is_not_an_object_raises(ref):
    runner = FakeYtDlp(probe_stdout="[1, 2, 3]")

    with pytest.raises(CaptionsError, match="not an object"):
        fetch_caption_track(ref, "en", runner=runner)


def test_download_failure_raises(ref):
    runner = FakeYtDlp(
        payload_with(subtitles={"en": track_formats("json3")}),
        download_returncode=1,
        stderr="ERROR: unable to download subtitles",
    )

    with pytest.raises(CaptionsError, match="unable to download subtitles"):
        fetch_caption_track(ref, "en", runner=runner)


def test_missing_yt_dlp_is_a_distinct_error():
    """One machine-wide fault, not one broken video. `run_command` names it."""
    with pytest.raises(CaptionsToolNotFound):
        run_command(["yt2k-definitely-not-a-real-binary", "--version"])


def test_tool_not_found_is_catchable_as_a_captions_error():
    assert issubclass(CaptionsToolNotFound, CaptionsError)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def test_json3_segments_are_joined():
    raw = json.dumps(
        {
            "events": [
                {"segs": [{"utf8": "Kubernetes"}, {"utf8": " scheduling"}]},
                {"segs": [{"utf8": "\n"}]},
                {"tStartMs": 10},  # a no-segs event, which json3 really does emit
                {"segs": [{"utf8": "and Zygotron"}]},
            ]
        }
    )

    assert parse_caption_text(raw, "json3") == "Kubernetes scheduling and Zygotron"


def test_rolling_duplicate_cues_are_collapsed():
    raw = json3(["one line", "one line", "another line", "another line"])

    assert parse_caption_text(raw, "json3") == "one line another line"


def test_vtt_headers_timings_and_tags_are_stripped():
    raw = (
        "WEBVTT\n"
        "Kind: captions\n"
        "Language: en\n"
        "\n"
        "1\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "<c.colorE5E5E5>Deploying <00:00:02.000><c>Kubernetes</c>\n"
        "\n"
        "2\n"
        "00:00:04.000 --> 00:00:07.000\n"
        "with the Zygotron operator\n"
    )

    text = parse_caption_text(raw, "vtt")

    assert text == "Deploying Kubernetes with the Zygotron operator"


def test_srv1_xml_is_parsed():
    raw = (
        '<?xml version="1.0" encoding="utf-8"?><transcript>'
        '<text start="0" dur="3">Deploying Kubernetes</text>'
        '<text start="3" dur="3">with Zygotron</text>'
        "</transcript>"
    )

    assert parse_caption_text(raw, "srv1") == "Deploying Kubernetes with Zygotron"


def test_malformed_markup_raises_rather_than_returning_half_a_track():
    with pytest.raises(CaptionsError, match="json3"):
        parse_caption_text("{not json", "json3")
    with pytest.raises(CaptionsError, match="XML"):
        parse_caption_text("<transcript><text>unclosed", "srv1")


def test_unknown_extension_is_read_as_cue_text():
    assert parse_caption_text("00:00:01.000 --> 00:00:02.000\nZygotron\n", "srt") == "Zygotron"


# --------------------------------------------------------------------------- #
# The load-bearing rule: extract, never flatten
# --------------------------------------------------------------------------- #


def _long_caption_text() -> str:
    """A track long enough that flattening it would be truncated to its tail.

    `Zygotron` is named five times in the opening lines and never again; the
    filler that follows is ~2000 words. A flattened prompt keeps the last ~223
    tokens of this and loses the term entirely.
    """
    opening = "The Zygotron operator manages Zygotron clusters. " * 5
    filler = "and then we look at the next part of the thing we are building here. " * 200
    closing = "Finally the Bergamot subsystem takes over from the Wintermute layer. "
    return opening + filler + closing


def test_the_prompt_is_a_term_list_not_flattened_caption_text():
    text = _long_caption_text()

    prompt = ", ".join(extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET))

    # Flattening would keep the tail and drop the opening; extraction keeps the
    # opening's repeated proper noun *and* the closing's, and no sentence glue.
    assert "Zygotron" in prompt
    assert "Wintermute" in prompt
    assert " the " not in f" {prompt} "
    assert "and then we look" not in prompt
    assert prompt.count(",") == prompt.count(", "), "terms are separated by comma-space"


def test_a_two_hour_track_still_fits_the_budget():
    """~20,000 tokens of source. The output is bounded by the budget, not the input."""
    text = _long_caption_text() * 10

    prompt = ", ".join(extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET))

    assert 0 < len(prompt) <= max_prompt_chars(DEFAULT_TOKEN_BUDGET)


def test_ordering_is_by_frequency_not_first_appearance():
    text = (
        "Meeting Helmholtz once at the start. "
        + "We use Zygotron. Using Zygotron again, and Zygotron, and Zygotron. " * 2
    )

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert terms.index("Zygotron") < terms.index("Helmholtz")


def test_terms_are_deduplicated_case_insensitively():
    text = "Kubernetes and kubernetes and KUBERNETES with Kubernetes again in Kubernetes"

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert [t.casefold() for t in terms].count("kubernetes") == 1
    assert "Kubernetes" in terms, "the commonest surface form is the one emitted"


def test_identifiers_and_acronyms_survive_extraction():
    text = (
        "The gRPC gateway calls numpy.array in snake_case helpers. "
        "We build with C++ and GPT-4 and run on k8s. HTTP is involved. "
        "gRPC again, numpy.array again, k8s again."
    )

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    for expected in ("gRPC", "numpy.array", "snake_case", "C++", "GPT-4", "k8s", "HTTP"):
        assert expected in terms


def test_common_words_are_never_terms():
    text = (
        "So the thing is that we are going to look at something and then something "
        "else, because that is basically what people do, actually. Anyway."
    )

    assert extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET) == []


def test_an_all_caps_track_yields_terms_and_no_fake_acronyms():
    """Plenty of ASR tracks are uppercase. Case then carries no signal at all."""
    text = "TODAY WE DEPLOY KUBERNETES WITH THE ZYGOTRON OPERATOR AND POSTGRESQL ON K8S"

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert "KUBERNETES" in terms and "ZYGOTRON" in terms and "K8S" in terms
    assert "THE" not in terms and "WE" not in terms and "AND" not in terms


def test_a_lowercase_track_still_yields_terms():
    text = "today we deploy kubernetes with the zygotron operator and postgresql on k8s"

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert "kubernetes" in terms and "zygotron" in terms and "k8s" in terms
    assert "the" not in terms


def test_terms_never_contain_a_comma_or_newline():
    """A term with a comma in it would silently become two terms in the prompt."""
    text = "Hello, Zygotron, and\nHelmholtz; also (Bergamot) — \"Wintermute\"."

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert terms, "punctuation should be stripped, not fatal"
    for term in terms:
        assert "," not in term and "\n" not in term and " " not in term


def test_a_dash_artefact_does_not_become_flag_shaped_vocabulary():
    """`transcribe` passes the prompt as one argv element, so this is hygiene,

    not safety -- but `--max-context` is not vocabulary, and it costs a slot.
    """
    text = "We deployed --Kubernetes— and —Zygotron—, plus self-attention layers everywhere."

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert "Kubernetes" in terms and "Zygotron" in terms and "self-attention" in terms
    assert not [t for t in terms if t.startswith("-") or t.endswith("-")]


def test_a_possessive_is_the_same_term_and_the_same_budget_slot():
    text = (
        "Kubernetes' scheduler and Kubernetes's operator, plus Zygotron's queue. "
        "Kubernetes again, Zygotron again."
    )

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert "Kubernetes" in terms and "Zygotron" in terms
    assert not [t for t in terms if "'" in t or "’" in t]
    assert [t.casefold() for t in terms].count("kubernetes") == 1


def test_a_missing_audio_language_is_not_a_crash():
    """`VideoMeta.language` comes from a payload that does not always have one."""
    payload = payload_with(subtitles={"en": track_formats("json3")})

    assert primary_language("") == ""
    assert select_caption_track(payload, None) is None  # type: ignore[arg-type]


def test_empty_and_whitespace_caption_text_yield_no_terms():
    assert extract_vocabulary("", token_budget=DEFAULT_TOKEN_BUDGET) == []
    assert extract_vocabulary("   \n\n  ", token_budget=DEFAULT_TOKEN_BUDGET) == []


# --------------------------------------------------------------------------- #
# The budget, measured in characters, conservatively
# --------------------------------------------------------------------------- #


def test_chars_per_token_is_three_not_four():
    """Term lists run ~2.9 chars/token. At 4 the prompt overflows *silently*."""
    assert CHARS_PER_TOKEN == 3
    assert max_prompt_chars(150) == 450
    assert DEFAULT_TOKEN_BUDGET == 150
    assert WHISPER_PROMPT_TOKEN_CEILING == 223


def test_the_length_rule_against_a_hand_counted_term_list():
    """`Kubernetes` (10) + `, ` (2) + `Zygotron` (8) = 20 characters.

    The budget is 8 tokens, so 24 characters. `Helmholtz` would need 2 + 9 = 11
    more, for 31 -- over. It is therefore left out.

    At the familiar four-characters-per-token the budget would read as 32 and
    all three would be emitted, which is how a real prompt overflows: 31 > 24
    characters of true budget means whisper drops the front of the list.
    """
    terms = extract_vocabulary(HAND_COUNTED_TEXT, token_budget=8)

    assert terms == ["Kubernetes", "Zygotron"]
    joined = ", ".join(terms)
    assert len(joined) == 20
    assert len(joined) <= 8 * CHARS_PER_TOKEN == 24
    assert len(", ".join([*terms, "Helmholtz"])) == 31 > 24


def test_the_whole_hand_counted_list_fits_a_larger_budget():
    terms = extract_vocabulary(HAND_COUNTED_TEXT, token_budget=12)

    assert terms == ["Kubernetes", "Zygotron", "Helmholtz"]
    assert len(", ".join(terms)) == 31 <= 12 * CHARS_PER_TOKEN


@pytest.mark.parametrize("token_budget", [1, 2, 5, 10, 35, 100, 150, 223])
def test_the_prompt_fits_every_budget(token_budget):
    text = _long_caption_text()

    prompt = ", ".join(extract_vocabulary(text, token_budget=token_budget))

    assert len(prompt) <= max_prompt_chars(token_budget)


def test_a_budget_too_small_for_any_term_yields_nothing_rather_than_a_fragment(ref):
    runner = FakeYtDlp(
        payload_with(subtitles={"en": track_formats("json3")}),
        subtitle=json3([HAND_COUNTED_TEXT]),
    )

    assert extract_vocabulary(HAND_COUNTED_TEXT, token_budget=1) == []
    assert vocabulary_prompt(ref, "en", token_budget=1, runner=runner) is None


@pytest.mark.parametrize("bad", [0, -1, 224, 1000])
def test_an_impossible_budget_is_an_error(bad):
    with pytest.raises(ValueError):
        extract_vocabulary(HAND_COUNTED_TEXT, token_budget=bad)
    with pytest.raises(ValueError):
        max_prompt_chars(bad)


def test_jargon_shorter_than_the_floor_is_not_a_term():
    """The floor is what keeps ordinary speech out of a 35-slot budget."""
    text = "the codex and the ledger" + " ledger" * 5

    terms = extract_vocabulary(text, token_budget=DEFAULT_TOKEN_BUDGET)

    assert all(len(t) >= MIN_JARGON_CHARS or not t.isalpha() or t[:1].isupper() for t in terms)


# --------------------------------------------------------------------------- #
# End to end, still offline
# --------------------------------------------------------------------------- #


def test_fetch_reads_the_track_yt_dlp_wrote(ref, ytdlp_payload):
    payload = ytdlp_payload("video_with_chapters")
    runner = FakeYtDlp(payload, subtitle=json3(["Deploying Kubernetes", "with Zygotron"]))

    text = fetch_caption_track(ref, payload["language"], runner=runner)

    assert text == "Deploying Kubernetes with Zygotron"
    assert len(runner.probes) == 1
    assert len(runner.downloads) == 1


def test_fetch_leaves_nothing_behind(ref, ytdlp_payload):
    """The subtitle file lives in a temp directory that closes with the call."""
    runner = FakeYtDlp(
        ytdlp_payload("video_with_chapters"), subtitle=json3(["Deploying Kubernetes"])
    )

    fetch_caption_track(ref, "en-US", runner=runner)

    written = Path(runner.downloads[0][runner.downloads[0].index("-o") + 1]).parent
    assert not written.exists()


def test_vocabulary_prompt_is_a_comma_separated_list_within_budget(ref, ytdlp_payload):
    runner = FakeYtDlp(
        ytdlp_payload("video_with_chapters"), subtitle=json3([_long_caption_text()])
    )

    prompt = vocabulary_prompt(ref, "en-US", token_budget=35, runner=runner)

    assert prompt is not None
    assert len(prompt) <= max_prompt_chars(35)
    assert not prompt.endswith(",") and not prompt.startswith(",")
    assert "Zygotron" in prompt.split(", ")


def test_vocabulary_prompt_reads_a_vtt_track_too(ref):
    runner = FakeYtDlp(
        payload_with(subtitles={"en": track_formats("vtt")}),
        subtitle=(
            "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nDeploying Kubernetes\n\n"
            "00:00:04.000 --> 00:00:07.000\nwith the Zygotron operator\n"
        ),
    )

    prompt = vocabulary_prompt(ref, "en", runner=runner)

    assert prompt is not None
    assert set(prompt.split(", ")) >= {"Kubernetes", "Zygotron"}


def test_a_mismatched_language_costs_nothing(ref, ytdlp_payload):
    """No download, no prompt: the 19 translations on offer are never fetched."""
    runner = FakeYtDlp(ytdlp_payload("video_with_chapters"))

    assert vocabulary_prompt(ref, "sv", runner=runner) is None
    assert runner.downloads == []


# --------------------------------------------------------------------------- #
# The one real fetch. Deselected by default; run with `-m network`.
# --------------------------------------------------------------------------- #


@pytest.mark.network
def test_real_caption_fetch_produces_a_prompt_within_budget():
    ref = VideoRef(
        video_id="jNQXAC9IVRw",
        url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
        title="Me at the zoo",
        channel="jawed",
    )

    prompt = vocabulary_prompt(ref, "en", token_budget=DEFAULT_TOKEN_BUDGET)

    if prompt is None:
        pytest.skip("no usable English caption track for the reference video")
    assert len(prompt) <= max_prompt_chars(DEFAULT_TOKEN_BUDGET)
    assert "\n" not in prompt


# --------------------------------------------------------------------------- #
# Finding 9: an unknown audio language must not silently disable D5
# --------------------------------------------------------------------------- #


class TestUnknownAudioLanguage:
    """yt-dlp reports no `language` for most videos; `metadata` records "und".

    Returning `None` there meant no vocabulary prompt, no error, and nothing in
    provenance saying the prompt was absent — a whisper run indistinguishable
    from a working one. The `-orig` track is the one selection that can be made
    without knowing the audio language, because YouTube's suffix marks the ASR
    track taken from the audio rather than a translation of it.
    """

    def test_the_orig_track_is_chosen(self) -> None:
        payload = payload_with(
            automatic={
                "en-orig": [{"ext": "json3", "url": "http://x/en-orig"}],
                "fr": [{"ext": "json3", "url": "http://x/fr"}],
                "de": [{"ext": "json3", "url": "http://x/de"}],
            }
        )
        track = select_caption_track(payload, "und")
        assert track is not None
        assert track.language.lower() == "en-orig"

    def test_an_empty_language_behaves_the_same(self) -> None:
        payload = payload_with(
            automatic={"es-orig": [{"ext": "json3", "url": "http://x/es-orig"}]}
        )
        assert select_caption_track(payload, "").language.lower() == "es-orig"

    def test_without_an_orig_track_there_is_still_no_guess(self) -> None:
        """A translated track in an unknown language is worse than no prompt."""
        payload = payload_with(
            automatic={
                "fr": [{"ext": "json3", "url": "http://x/fr"}],
                "de": [{"ext": "json3", "url": "http://x/de"}],
            }
        )
        assert select_caption_track(payload, "und") is None

    def test_a_manual_track_is_not_mistaken_for_an_original(self) -> None:
        """`-orig` is an automatic-caption convention; manual tracks lack it."""
        payload = payload_with(
            subtitles={"en": [{"ext": "vtt", "url": "http://x/en-manual"}]}
        )
        assert select_caption_track(payload, "und") is None

    def test_a_known_language_still_wins_over_the_orig_track(self) -> None:
        """No regression: the fallback only applies when there is nothing to match."""
        payload = payload_with(
            subtitles={"de": [{"ext": "vtt", "url": "http://x/de-manual"}]},
            automatic={"en-orig": [{"ext": "json3", "url": "http://x/en-orig"}]},
        )
        track = select_caption_track(payload, "de")
        assert track.language.lower() == "de"
        assert track.automatic is False
