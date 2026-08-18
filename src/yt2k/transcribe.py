"""whisper.cpp, invoked as a binary and read as JSON.

Shelling out to `whisper-cli` rather than binding to the library (D16) buys two
things: `-oj` emits per-segment timings as structured JSON, so there is no
stdout parsing to be broken by a formatting change, and the initial-prompt flags
D5 depends on are guaranteed present rather than dependent on what a binding
version chose to expose.

Three failure modes here are silent, and each has a piece of this module built
against it:

1. **`--prompt` without `--carry-initial-prompt`.** The prompt sits at the front
   of the rolling text history and is evicted by decoded speech after roughly 80
   seconds, so it steers the opening of the video and nothing after it. On a
   40-minute talk that is indistinguishable from the flag working. `whisper_command`
   emits the two flags together or not at all.
2. **`--max-context 0`.** Whisper's whole prompt-assembly block is gated on
   `n_max_text_ctx > 0`, so this disables the initial prompt outright with no
   diagnostic. It is a commonly recommended anti-hallucination setting, which
   makes it an easy accident. `transcribe` refuses to run a command line
   containing it rather than trusting that nobody adds it later.
3. **A binary older than v1.8.1.** `--carry-initial-prompt` does not exist
   before that release, and an unknown flag degrades into failure mode 1.
   `whisper_version` is the startup check that rejects it, and it rejects rather
   than returns a verdict so that calling it and forgetting to look at the
   answer is not possible.

The version is recorded in provenance (`whisper_binary_version`) as a
recorded-only field: it *can* change transcription, but treating it as semantic
would stale the whole library on every routine upstream upgrade.

M4 also asks whether the local build has Core ML or only Metal. The answer is in
every `-oj` document, under `systeminfo` (`METAL = 1 | COREML = 0`) -- nothing
here reads it, because it belongs to a run's throughput rather than its output,
but that is where to look on a machine that has the binary.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from yt2k.types import Segment, Transcript

__all__ = [
    "CARRY_INITIAL_PROMPT_FLAG",
    "FORBIDDEN_FLAGS",
    "MINIMUM_VERSION",
    "UNVERSIONED_BUT_CAPABLE",
    "WhisperError",
    "WhisperFailed",
    "WhisperNotFound",
    "WhisperOutputError",
    "WhisperVersionError",
    "language_arg",
    "parse_output",
    "parse_version",
    "resolve_binary",
    "transcribe",
    "whisper_command",
    "whisper_version",
]


class WhisperError(RuntimeError):
    """Base for everything this module raises."""


class WhisperNotFound(WhisperError):
    """The configured binary does not exist or is not executable. Fatal."""


class WhisperVersionError(WhisperError):
    """The binary is older than v1.8.1, or its version cannot be established."""


class WhisperFailed(WhisperError):
    """whisper-cli ran and exited non-zero."""


class WhisperOutputError(WhisperError):
    """whisper-cli exited zero but its JSON is missing or not what it should be."""


#: whisper.cpp v1.8.1 (October 2025) is the first release with
#: `--carry-initial-prompt`.
MINIMUM_VERSION = (1, 8, 1)

CARRY_INITIAL_PROMPT_FLAG = "--carry-initial-prompt"

#: What `whisper_version` returns when the binary offers no version string but
#: its help output lists `--carry-initial-prompt`. Listing the flag is stronger
#: evidence than a version number -- it is the capability the version gate
#: exists to guarantee -- and provenance would rather record an honest
#: qualification than a number that was guessed.
UNVERSIONED_BUT_CAPABLE = f"unknown (supports {CARRY_INITIAL_PROMPT_FLAG})"

#: Flags that must never reach the binary, with what each one would silently do.
#: `-mc 0` disables prompt assembly, so D5 becomes a no-op that still looks like
#: it ran. `--translate` produces an English transcript from foreign audio, which
#: D7 rejects: the transcript is verbatim, in the source language.
FORBIDDEN_FLAGS: dict[str, str] = {
    "-mc": "disables initial-prompt assembly when set to 0 (D5)",
    "--max-context": "disables initial-prompt assembly when set to 0 (D5)",
    "-tr": "translates instead of transcribing (D7)",
    "--translate": "translates instead of transcribing (D7)",
}

_VERSION_RE = re.compile(r"\bv?(\d+)\.(\d+)\.(\d+)\b")

#: A version probe that has not answered in this long is a hung binary, not a
#: slow one. Transcription itself is deliberately not bounded -- a two-hour video
#: on a Metal-only build legitimately takes a long time.
_PROBE_TIMEOUT_SECONDS = 30.0


def resolve_binary(binary: Path) -> Path:
    """Absolute path to the executable, resolving a bare name against PATH.

    `Config.whisper_binary` defaults to the bare name `whisper-cli`, so the
    common case is a PATH lookup; an explicit path is used as given. Either way
    the error names what was looked for, since "no such file" against a bare
    name is not a message anyone can act on.
    """
    if binary.parent != Path("."):
        candidate = binary.expanduser()
        if not candidate.is_file():
            raise WhisperNotFound(f"no whisper-cli binary at {candidate}")
    else:
        found = shutil.which(str(binary))
        if found is None:
            raise WhisperNotFound(f"{binary} is not on PATH")
        candidate = Path(found)
    if not os.access(candidate, os.X_OK):
        raise WhisperNotFound(f"{candidate} is not executable")
    return candidate


def parse_version(text: str) -> tuple[int, int, int] | None:
    """The first `1.8.1`-shaped token in `text`, or None."""
    match = _VERSION_RE.search(text)
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def _probe(argv: list[str]) -> str:
    """Run a short informational command; return stdout and stderr together.

    Exit status is ignored on purpose. A binary that does not recognise
    `--version` prints its usage and exits non-zero, and that usage is exactly
    what the capability fallback wants to read.
    """
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except OSError as exc:  # not executable, wrong architecture, ...
        raise WhisperNotFound(f"cannot run {argv[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise WhisperError(
            f"{argv[0]} did not answer {argv[1]} within {_PROBE_TIMEOUT_SECONDS:.0f}s"
        ) from exc
    return f"{result.stdout}\n{result.stderr}"


def whisper_version(binary: Path) -> str:
    """The binary's version, verified to be at least v1.8.1. Call this at startup.

    Raises rather than returning a verdict, and raises *here* rather than at the
    first transcription: an unusable binary discovered forty minutes into a
    playlist has already cost the downloads.

    Probing order is `--version`, then the help text. Whether a given build
    answers `--version` at all is not something this can assume, so a binary
    that does not is accepted only on the evidence that matters --
    `--carry-initial-prompt` appearing in its help.
    """
    path = resolve_binary(binary)

    version = parse_version(_probe([str(path), "--version"]))
    if version is not None:
        if version < MINIMUM_VERSION:
            raise WhisperVersionError(
                f"{path} reports version {'.'.join(str(n) for n in version)}; "
                f"yt2k needs at least {'.'.join(str(n) for n in MINIMUM_VERSION)}, "
                f"the first release with {CARRY_INITIAL_PROMPT_FLAG}. Without that "
                "flag the vocabulary prompt is evicted after ~80 seconds and D5 "
                "silently does nothing."
            )
        return ".".join(str(n) for n in version)

    if CARRY_INITIAL_PROMPT_FLAG in _probe([str(path), "--help"]):
        return UNVERSIONED_BUT_CAPABLE

    raise WhisperVersionError(
        f"{path} reports no version and its help does not list "
        f"{CARRY_INITIAL_PROMPT_FLAG}, so it is either older than "
        f"{'.'.join(str(n) for n in MINIMUM_VERSION)} or not whisper-cli. "
        "Refusing to run: an ignored unknown flag would leave the vocabulary "
        "prompt steering only the first ~80 seconds, with no diagnostic."
    )


def language_arg(language: str | None) -> str:
    """The value for `-l`: a two-letter code, or `auto`.

    yt-dlp reports `en-US`; whisper wants `en`. Anything that is not a plain
    two-letter subtag after that reduction becomes `auto` rather than being
    passed through -- whisper exits on an unknown language, and refusing to
    transcribe a video because its metadata carried an unusual tag is a worse
    outcome than detecting the language from the audio.
    """
    if not language:
        return "auto"
    primary = language.strip().split("-")[0].lower()
    return primary if len(primary) == 2 and primary.isalpha() else "auto"


def whisper_command(
    audio: Path,
    model: Path,
    *,
    vocabulary_prompt: str | None,
    binary: Path,
    output_stem: Path,
    language: str | None = None,
) -> list[str]:
    """The exact argument list `transcribe` runs. Exposed so tests can assert on it.

    `--prompt` and `--carry-initial-prompt` are emitted as a pair, from one
    branch, because the pair is the whole point: the first without the second
    conditions the opening of the video and nothing else.

    `-l` is never left at whisper's default of `en`: D7 keeps the transcript in
    the source language, and forcing English onto other audio is a silent
    mistranscription. `auto` when the caller knows nothing, the video's own
    metadata language when it does -- detection reads only the first window, so
    a video that opens with music or a long silence can be detected wrongly.
    Either way the language that came back is read from the JSON, not assumed.
    """
    argv = [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(audio),
        "-l",
        language_arg(language),
        "-oj",
        "-of",
        str(output_stem),
    ]
    if vocabulary_prompt and vocabulary_prompt.strip():
        argv += ["--prompt", vocabulary_prompt, CARRY_INITIAL_PROMPT_FLAG]
    return argv


def _reject_forbidden_flags(argv: list[str]) -> None:
    """A production guard, not a test helper.

    `test_transcribe.py` asserts `whisper_command` does not emit these. This
    asserts it again at the point of execution, so a flag added later -- by a
    caller, by a config knob, by a well-meaning edit chasing hallucinations --
    fails loudly instead of quietly turning D5 off.
    """
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--prompt":
            # The next element is vocabulary, not a flag. A term list that
            # happened to contain `--translate` is not an instruction.
            index += 2
            continue
        reason = FORBIDDEN_FLAGS.get(token)
        if reason is not None:
            value = f" {argv[index + 1]}" if index + 1 < len(argv) else ""
            raise WhisperError(f"refusing to run with {token}{value}: it {reason}")
        index += 1


def parse_output(payload: object) -> Transcript:
    """whisper.cpp's `-oj` document, turned into a `Transcript`.

    The segment list lives under `transcription`, each entry carrying integer
    millisecond `offsets` alongside the formatted `timestamps` string. The
    offsets are the machine-readable half and the only half this reads.
    """
    if not isinstance(payload, dict):
        raise WhisperOutputError(
            f"whisper JSON is a {type(payload).__name__}, not an object"
        )

    entries = payload.get("transcription")
    if not isinstance(entries, list):
        raise WhisperOutputError("whisper JSON has no 'transcription' array")

    segments: list[Segment] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise WhisperOutputError(f"transcription[{index}] is not an object")
        offsets = entry.get("offsets")
        if not isinstance(offsets, dict) or "from" not in offsets or "to" not in offsets:
            raise WhisperOutputError(f"transcription[{index}] has no millisecond offsets")
        try:
            start = float(offsets["from"]) / 1000.0
            end = float(offsets["to"]) / 1000.0
        except (TypeError, ValueError) as exc:
            raise WhisperOutputError(
                f"transcription[{index}] has non-numeric offsets {offsets!r}"
            ) from exc
        text = str(entry.get("text", "")).strip()
        if not text:
            # whisper emits an entry for a silent window. It is not a segment.
            continue
        segments.append(Segment(start=start, end=end, text=text))

    return Transcript(language=_detected_language(payload), segments=segments)


def _detected_language(payload: dict) -> str:
    """What whisper decided it heard.

    `result.language` is where the detection lands; `params.language` is what was
    *asked for*, which under `-l auto` is the string "auto" and is not an answer.
    """
    for source in ("result", "params"):
        block = payload.get(source)
        if isinstance(block, dict):
            language = block.get("language")
            if isinstance(language, str) and language and language != "auto":
                return language
    raise WhisperOutputError("whisper JSON records no detected language")


def transcribe(
    audio: Path,
    model: Path,
    *,
    vocabulary_prompt: str | None,
    binary: Path,
    language: str | None = None,
) -> Transcript:
    """Transcribe `audio` with `model`, biased by `vocabulary_prompt` if there is one.

    `vocabulary_prompt` is keyword-only and has no default: passing it is a
    decision, and "I forgot" and "there were no captions" must not look the same
    at the call site. `None` (or blank) means no prompt and no carry flag.

    `language` is the one addition to IMPLEMENTATION.md's signature, and it has
    a default so the normative call still works. `VideoMeta.language` is known
    by the time this runs, and whisper detects from the first window only -- a
    talk that opens with thirty seconds of music is detected off the music. The
    transcript is still whatever whisper reports back, never this value (D7).

    The binary is expected to have been version-checked by `whisper_version` at
    startup. This does not re-check -- one probe per run, not one per video.
    """
    if not audio.is_file():
        raise WhisperError(f"no audio file at {audio}")
    if not model.is_file():
        raise WhisperError(f"no whisper model weights at {model}")

    with tempfile.TemporaryDirectory(prefix="yt2k-whisper-") as scratch:
        # The JSON is written into scratch space rather than beside the audio:
        # the audio lives in the media temp directory, which the frame stage is
        # also reading, and a stage's byproducts should not appear in it.
        stem = Path(scratch) / "transcript"
        argv = whisper_command(
            audio,
            model,
            vocabulary_prompt=vocabulary_prompt,
            binary=binary,
            output_stem=stem,
            language=language,
        )
        _reject_forbidden_flags(argv)
        try:
            result = subprocess.run(argv, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise WhisperNotFound(f"cannot run {argv[0]}: {exc}") from exc

        if result.returncode != 0:
            tail = "\n".join((result.stderr or result.stdout or "").strip().splitlines()[-8:])
            raise WhisperFailed(
                f"whisper-cli exited {result.returncode} on {audio.name}"
                f"{': ' + tail if tail else ''}"
            )

        # Never the stdout transcript, even though it is right there and looks
        # parseable: it carries no reliable segment boundaries and its layout is
        # a display concern upstream is free to change (D16).
        json_path = Path(f"{stem}.json")
        if not json_path.is_file():
            raise WhisperOutputError(
                f"whisper-cli exited 0 but wrote no JSON to {json_path.name}; "
                "was -oj dropped from the command line?"
            )
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WhisperOutputError(f"cannot read whisper JSON at {json_path}: {exc}") from exc

    return parse_output(payload)
