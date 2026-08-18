"""Tests for the whisper.cpp wrapper.

**whisper-cli is not installed on the machine this was written on.** Everything
that does not need the real binary is tested against a fake one -- a Python
script on disk, invoked as a subprocess, so argument passing, exit handling and
JSON reading are exercised end to end rather than mocked away. What that cannot
cover is whether the prompt actually biases decoding; those three tests are
written, marked `slow`, and skip until a binary and weights are present. See the
`slow` section at the bottom for exactly what is unverified.

The three assertions this file exists for, all of which pass silently when
wrong:

1. `--prompt` and `--carry-initial-prompt` are emitted together. Without the
   second, the prompt is evicted from the rolling history after ~80 seconds and
   steers only the opening of the video.
2. `--max-context` never appears. `-mc 0` disables prompt assembly outright with
   no diagnostic, and is commonly recommended as an anti-hallucination measure.
3. A binary older than v1.8.1 is rejected at startup. It does not have
   `--carry-initial-prompt`, so accepting it degrades into failure 1.

All three are assertions about the *arguments*, not about the transcript. A test
that checked the output could not tell any of these apart from success.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from fixtures import media as fixtures

from yt2k.transcribe import (
    CARRY_INITIAL_PROMPT_FLAG,
    MINIMUM_VERSION,
    UNVERSIONED_BUT_CAPABLE,
    WhisperError,
    WhisperFailed,
    WhisperNotFound,
    WhisperOutputError,
    WhisperVersionError,
    language_arg,
    parse_output,
    parse_version,
    resolve_binary,
    transcribe,
    whisper_command,
    whisper_version,
)
from yt2k.types import Transcript

# --------------------------------------------------------------------------- #
# A fake whisper-cli
# --------------------------------------------------------------------------- #

#: An excerpt of whisper-cli's real usage output, kept because
#: `whisper_version`'s fallback reads it: a build that answers no `--version`
#: is accepted only on the evidence that it lists the flag D5 depends on.
HELP_WITH_CARRY = """usage: whisper-cli [options] file0 file1 ...

options:
  -h,        --help              [default] show this help message and exit
  -mc N,     --max-context N     [-1     ] maximum number of text context tokens
  -l LANG,   --language LANG     [en     ] spoken language ('auto' for auto-detect)
  -oj,       --output-json       [false  ] output result in a JSON file
  -of FNAME, --output-file FNAME [       ] output file path (without file extension)
             --prompt PROMPT     [       ] initial prompt (max n_text_ctx/2 tokens)
             --carry-initial-prompt       [false] carry initial prompt to each window
"""

HELP_WITHOUT_CARRY = HELP_WITH_CARRY.replace(
    "             --carry-initial-prompt       [false] carry initial prompt to each window\n",
    "",
)

#: whisper.cpp's `-oj` document, in the shape it actually writes: a `result`
#: block holding the detected language, and a `transcription` array whose
#: entries carry integer millisecond `offsets` beside the formatted
#: `timestamps` string. The offsets are the half this parses.
CANNED_JSON: dict = {
    "systeminfo": "AVX = 0 | NEON = 1 | METAL = 1 | COREML = 0",
    "model": {"type": "large", "multilingual": True},
    "params": {"model": "ggml-large-v3.bin", "language": "auto", "translate": False},
    "result": {"language": "en"},
    "transcription": [
        {
            "timestamps": {"from": "00:00:00,000", "to": "00:00:06,000"},
            "offsets": {"from": 0, "to": 6000},
            "text": " Today we are looking at the Zygotron scheduler.",
        },
        {
            "timestamps": {"from": "00:03:04,000", "to": "00:03:11,000"},
            "offsets": {"from": 184000, "to": 191000},
            "text": " Here is the architecture.",
        },
        {
            "timestamps": {"from": "00:04:12,000", "to": "00:04:18,500"},
            "offsets": {"from": 252000, "to": 258500},
            "text": " The backoff doubles each attempt.",
        },
    ],
}

# The shebang is the running interpreter's absolute path rather than
# `/usr/bin/env python3`: one of the tests below replaces PATH entirely to prove
# a bare binary name is resolved against it, and an `env` lookup would fail there
# for a reason that has nothing to do with the code under test.
_SCRIPT = f'''#!{sys.executable}
"""A stand-in for whisper-cli. Behaviour is read from a sidecar JSON file."""
import json, pathlib, sys

config = json.loads(pathlib.Path(__file__ + ".config.json").read_text())
argv = sys.argv[1:]

if "--version" in argv:
    sys.stdout.write(config["version_stdout"])
    sys.exit(config["version_exit"])
if "--help" in argv or "-h" in argv:
    sys.stdout.write(config["help_stdout"])
    sys.exit(config["help_exit"])

pathlib.Path(config["argv_log"]).write_text(json.dumps(argv), encoding="utf-8")
if config["json_text"] is not None and "-of" in argv:
    stem = argv[argv.index("-of") + 1]
    pathlib.Path(stem + ".json").write_text(config["json_text"], encoding="utf-8")
sys.stdout.write(config["stdout_text"])
sys.stderr.write(config["stderr_text"])
sys.exit(config["exit"])
'''


class FakeWhisper:
    """A real executable on disk, so the subprocess boundary is real too.

    Mocking `subprocess.run` would test that this module calls a function; a
    script on disk tests that the argument list survives the exec, which is
    where a mis-quoted prompt would be lost.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def argv(self) -> list[str]:
        """What the binary was invoked with, as it saw it."""
        log = Path(f"{self.path}.argv.json")
        if not log.is_file():
            raise AssertionError("the fake binary was never invoked to transcribe")
        return json.loads(log.read_text(encoding="utf-8"))


def fake_whisper(
    tmp_path: Path,
    *,
    name: str = "whisper-cli",
    version_stdout: str = "whisper-cli version 1.9.2\n",
    version_exit: int = 0,
    help_stdout: str = HELP_WITH_CARRY,
    help_exit: int = 0,
    json_text: str | None = None,
    stdout_text: str = "",
    stderr_text: str = "",
    exit_code: int = 0,
) -> FakeWhisper:
    binary = tmp_path / "bin" / name
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(_SCRIPT, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    Path(f"{binary}.config.json").write_text(
        json.dumps(
            {
                "version_stdout": version_stdout,
                "version_exit": version_exit,
                "help_stdout": help_stdout,
                "help_exit": help_exit,
                "argv_log": f"{binary}.argv.json",
                "json_text": json.dumps(CANNED_JSON) if json_text is None else json_text,
                "stdout_text": stdout_text,
                "stderr_text": stderr_text,
                "exit": exit_code,
            }
        ),
        encoding="utf-8",
    )
    return FakeWhisper(binary)


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    """A valid 16 kHz mono WAV. The fake binary never reads it; the guard does."""
    return fixtures.tone_wav(tmp_path / "media")


@pytest.fixture
def model(tmp_path: Path) -> Path:
    """Stand-in weights. `transcribe` checks the file exists before shelling out,
    because whisper's own "failed to load model" is buried in its startup noise."""
    path = tmp_path / "models" / "ggml-large-v3.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not really a model")
    return path


VOCABULARY = "Zygotron, backoff, idempotency key, gRPC, Kubernetes"


# --------------------------------------------------------------------------- #
# Argument construction — the three silent failures
# --------------------------------------------------------------------------- #


def command(prompt: str | None, tmp_path: Path) -> list[str]:
    return whisper_command(
        tmp_path / "audio.wav",
        tmp_path / "model.bin",
        vocabulary_prompt=prompt,
        binary=tmp_path / "whisper-cli",
        output_stem=tmp_path / "out",
    )


def test_prompt_and_carry_flag_are_emitted_together(tmp_path: Path):
    """The pair is the point. `--prompt` alone steers ~80 seconds of a talk."""
    argv = command(VOCABULARY, tmp_path)
    assert argv[argv.index("--prompt") + 1] == VOCABULARY
    assert CARRY_INITIAL_PROMPT_FLAG in argv


def test_the_carry_flag_never_appears_without_a_prompt(tmp_path: Path):
    """The other half of the pairing: a carry flag with nothing to carry is a
    silent no-op that reads, in a diff, exactly like the working configuration."""
    argv = command(None, tmp_path)
    assert CARRY_INITIAL_PROMPT_FLAG not in argv
    assert "--prompt" not in argv


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_a_blank_prompt_is_no_prompt(blank: str, tmp_path: Path):
    """M3 returns None when there is no usable caption track, but a caption track
    of pure whitespace would otherwise buy a `--prompt ''` that costs a flag and
    conditions nothing."""
    argv = command(blank, tmp_path)
    assert "--prompt" not in argv
    assert CARRY_INITIAL_PROMPT_FLAG not in argv


@pytest.mark.parametrize("prompt", [VOCABULARY, None])
def test_max_context_never_appears(prompt: str | None, tmp_path: Path):
    """`-mc 0` gates off whisper's whole prompt-assembly block, with no
    diagnostic and no exit code. Asserted on the arguments because the output of
    a run with it looks entirely normal."""
    argv = command(prompt, tmp_path)
    assert "-mc" not in argv
    assert "--max-context" not in argv


@pytest.mark.parametrize("prompt", [VOCABULARY, None])
def test_translation_is_never_requested(prompt: str | None, tmp_path: Path):
    """D7: the transcript is verbatim, in the source language."""
    argv = command(prompt, tmp_path)
    assert "-tr" not in argv
    assert "--translate" not in argv


def test_output_is_json_not_stdout(tmp_path: Path):
    """D16's reason for shelling out at all: structured output with real timings."""
    argv = command(None, tmp_path)
    assert "-oj" in argv
    assert argv[argv.index("-of") + 1] == str(tmp_path / "out")


def test_language_is_auto_detected_when_nothing_is_known(tmp_path: Path):
    """whisper's default is `en`, which silently mistranscribes other languages."""
    argv = command(None, tmp_path)
    assert argv[argv.index("-l") + 1] == "auto"


def test_a_known_language_is_passed_instead_of_detecting(tmp_path: Path):
    """Detection reads the first window only, so a talk that opens with music is
    detected off the music. `VideoMeta.language` is known by the time this runs."""
    argv = whisper_command(
        tmp_path / "a.wav",
        tmp_path / "m.bin",
        vocabulary_prompt=None,
        binary=tmp_path / "whisper-cli",
        output_stem=tmp_path / "out",
        language="de",
    )
    assert argv[argv.index("-l") + 1] == "de"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("en", "en"),
        ("en-US", "en"),  # yt-dlp's shape
        ("DE", "de"),
        (" fr ", "fr"),
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("zxx", "auto"),  # "no linguistic content"; whisper would exit on it
        ("mul", "auto"),
    ],
)
def test_language_arg(given: str | None, expected: str):
    """An unusable tag becomes `auto`, not an argument whisper exits on.

    Refusing to transcribe a video because its metadata carried `zxx` would be
    the check failing, not the thing it checks.
    """
    assert language_arg(given) == expected


def test_model_and_audio_are_passed(tmp_path: Path):
    argv = command(None, tmp_path)
    assert argv[0] == str(tmp_path / "whisper-cli")
    assert argv[argv.index("-m") + 1] == str(tmp_path / "model.bin")
    assert argv[argv.index("-f") + 1] == str(tmp_path / "audio.wav")


def test_a_forbidden_flag_is_refused_at_run_time(
    tmp_path: Path, audio: Path, model: Path, monkeypatch
):
    """The guard is in production code, not only in this file.

    `whisper_command` is the thing tested above; this is what happens when a
    later edit -- a caller, a new knob, someone chasing hallucinations -- adds
    `-mc 0` anyway. It must not run.
    """
    import yt2k.transcribe as module

    original = module.whisper_command
    monkeypatch.setattr(
        module,
        "whisper_command",
        lambda *a, **k: [*original(*a, **k), "-mc", "0"],
    )
    binary = fake_whisper(tmp_path)
    with pytest.raises(WhisperError, match=r"-mc 0"):
        transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)


def test_the_guard_does_not_read_the_prompt_as_flags(
    tmp_path: Path, audio: Path, model: Path
):
    """A vocabulary term that looks like a flag is still vocabulary.

    The prompt is one argv element. A guard that scanned it would refuse to
    transcribe a video about command-line tools, which is a failure mode of the
    safety check rather than of the thing it checks.
    """
    binary = fake_whisper(tmp_path)
    result = transcribe(
        audio, model, vocabulary_prompt="--max-context, -tr, Zygotron", binary=binary.path
    )
    assert result.segments
    assert binary.argv()[binary.argv().index("--prompt") + 1] == "--max-context, -tr, Zygotron"


# --------------------------------------------------------------------------- #
# Version gating
# --------------------------------------------------------------------------- #


def test_version_is_reported(tmp_path: Path):
    binary = fake_whisper(tmp_path, version_stdout="whisper-cli version 1.9.2\n")
    assert whisper_version(binary.path) == "1.9.2"


def test_the_minimum_version_is_accepted(tmp_path: Path):
    """The boundary, spelled from the constant so it moves with it."""
    text = ".".join(str(n) for n in MINIMUM_VERSION)
    binary = fake_whisper(tmp_path, version_stdout=f"whisper.cpp v{text}\n")
    assert whisper_version(binary.path) == text


@pytest.mark.parametrize("older", ["1.8.0", "1.7.6", "0.9.9"])
def test_an_older_binary_is_rejected(older: str, tmp_path: Path):
    """At startup, not at the first transcription -- by then the download is paid
    for. The message has to say why, since `--carry-initial-prompt` missing is
    not a symptom anyone would connect to a bad transcript."""
    binary = fake_whisper(tmp_path, version_stdout=f"whisper.cpp v{older}\n")
    with pytest.raises(WhisperVersionError) as excinfo:
        whisper_version(binary.path)
    message = str(excinfo.value)
    assert older in message
    assert "1.8.1" in message
    assert CARRY_INITIAL_PROMPT_FLAG in message


def test_a_binary_with_no_version_flag_is_accepted_on_its_help(tmp_path: Path):
    """Not every build answers `--version`. Listing `--carry-initial-prompt` in
    the help is stronger evidence than a version number anyway -- it is the
    capability the version gate exists to establish."""
    binary = fake_whisper(
        tmp_path,
        version_stdout="error: unknown argument: --version\n",
        version_exit=1,
        help_stdout=HELP_WITH_CARRY,
    )
    assert whisper_version(binary.path) == UNVERSIONED_BUT_CAPABLE


def test_a_binary_with_neither_version_nor_the_flag_is_rejected(tmp_path: Path):
    """Fail toward refusing to run. Guessing here is exactly the trade that
    turns D5 into a no-op nobody notices."""
    binary = fake_whisper(
        tmp_path,
        version_stdout="error: unknown argument: --version\n",
        version_exit=1,
        help_stdout=HELP_WITHOUT_CARRY,
    )
    with pytest.raises(WhisperVersionError, match="older than"):
        whisper_version(binary.path)


def test_a_missing_binary_is_a_clear_error(tmp_path: Path):
    with pytest.raises(WhisperNotFound, match="no whisper-cli binary at"):
        whisper_version(tmp_path / "bin" / "whisper-cli")


def test_a_non_executable_binary_is_a_clear_error(tmp_path: Path):
    binary = fake_whisper(tmp_path)
    binary.path.chmod(0o644)
    with pytest.raises(WhisperNotFound, match="not executable"):
        whisper_version(binary.path)


def test_a_bare_name_is_resolved_against_path(tmp_path: Path, monkeypatch):
    """`Config.whisper_binary` defaults to the bare name `whisper-cli`."""
    binary = fake_whisper(tmp_path)
    monkeypatch.setenv("PATH", str(binary.path.parent))
    assert resolve_binary(Path("whisper-cli")) == binary.path
    assert whisper_version(Path("whisper-cli")) == "1.9.2"


def test_a_bare_name_that_is_not_on_path(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(WhisperNotFound, match="not on PATH"):
        resolve_binary(Path("whisper-cli"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("whisper-cli version 1.9.2", (1, 9, 2)),
        ("whisper.cpp v1.8.1\n", (1, 8, 1)),
        ("v10.0.11-dirty", (10, 0, 11)),
        ("no version here", None),
        ("ggml-large-v3.bin", None),
        ("threshold 0.01", None),
    ],
)
def test_parse_version(text: str, expected: tuple[int, int, int] | None):
    assert parse_version(text) == expected


# --------------------------------------------------------------------------- #
# Running it: arguments survive the exec, JSON comes back
# --------------------------------------------------------------------------- #


def test_the_binary_really_receives_the_flags(tmp_path: Path, audio: Path, model: Path):
    """The end-to-end of the argument tests above: through `subprocess`, as one
    argv element each, with the prompt's spaces and commas intact."""
    binary = fake_whisper(tmp_path)
    transcribe(audio, model, vocabulary_prompt=VOCABULARY, binary=binary.path)

    argv = binary.argv()
    assert argv[argv.index("--prompt") + 1] == VOCABULARY
    assert CARRY_INITIAL_PROMPT_FLAG in argv
    assert "-mc" not in argv and "--max-context" not in argv
    assert argv[argv.index("-m") + 1] == str(model)
    assert argv[argv.index("-f") + 1] == str(audio)


def test_transcription_does_not_re_probe_the_version(
    tmp_path: Path, audio: Path, model: Path
):
    """One probe per run, at startup -- not one per video.

    The binary here would be rejected by `whisper_version`; `transcribe` still
    runs it. Re-checking per video would put a subprocess launch in front of
    every transcription for a fact that cannot change mid-run, and would make
    the startup gate look optional.
    """
    binary = fake_whisper(tmp_path, version_stdout="whisper.cpp v1.0.0\n")
    with pytest.raises(WhisperVersionError):
        whisper_version(binary.path)
    assert transcribe(audio, model, vocabulary_prompt=None, binary=binary.path).segments


def test_transcript_is_parsed_from_the_json(tmp_path: Path, audio: Path, model: Path):
    binary = fake_whisper(tmp_path)
    result = transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)

    assert isinstance(result, Transcript)
    assert result.language == "en"
    assert [s.start for s in result.segments] == [0.0, 184.0, 252.0]
    assert [s.end for s in result.segments] == [6.0, 191.0, 258.5]
    assert result.segments[0].text == "Today we are looking at the Zygotron scheduler."


def test_stdout_text_is_never_parsed(tmp_path: Path, audio: Path, model: Path):
    """D16. The binary prints a formatted transcript to stdout and it is right
    there, but its layout is a display concern upstream can change and its
    timestamps are rounded. The JSON is the contract."""
    binary = fake_whisper(
        tmp_path,
        stdout_text="[00:00:00.000 --> 00:00:06.000]  A completely different sentence.\n",
    )
    result = transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)
    assert "different sentence" not in " ".join(s.text for s in result.segments)
    assert result.segments[0].text.startswith("Today we are looking")


def test_the_json_is_not_left_in_the_media_directory(
    tmp_path: Path, audio: Path, model: Path
):
    """The audio lives in the media temp directory, which the frame stage is also
    reading. A stage's byproducts do not belong in it."""
    binary = fake_whisper(tmp_path)
    transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)
    assert sorted(p.name for p in audio.parent.iterdir()) == [audio.name]


def test_a_non_zero_exit_is_reported_with_its_stderr(
    tmp_path: Path, audio: Path, model: Path
):
    binary = fake_whisper(
        tmp_path, exit_code=3, stderr_text="error: failed to initialize whisper context\n"
    )
    with pytest.raises(WhisperFailed, match="failed to initialize whisper context"):
        transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)


def test_missing_json_is_reported(tmp_path: Path, audio: Path, model: Path):
    """Exit 0 and no file: the shape a dropped `-oj` takes."""
    binary = fake_whisper(tmp_path, json_text="")
    Path(f"{binary.path}.config.json").write_text(
        json.dumps(
            {
                **json.loads(Path(f"{binary.path}.config.json").read_text()),
                "json_text": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(WhisperOutputError, match="-oj"):
        transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)


def test_malformed_json_is_reported(tmp_path: Path, audio: Path, model: Path):
    binary = fake_whisper(tmp_path, json_text="{not json")
    with pytest.raises(WhisperOutputError, match="cannot read whisper JSON"):
        transcribe(audio, model, vocabulary_prompt=None, binary=binary.path)


def test_missing_audio_is_reported_before_shelling_out(tmp_path: Path, model: Path):
    binary = fake_whisper(tmp_path)
    with pytest.raises(WhisperError, match="no audio file"):
        transcribe(tmp_path / "nope.wav", model, vocabulary_prompt=None, binary=binary.path)


def test_missing_model_is_reported_before_shelling_out(tmp_path: Path, audio: Path):
    binary = fake_whisper(tmp_path)
    with pytest.raises(WhisperError, match="no whisper model weights"):
        transcribe(audio, tmp_path / "nope.bin", vocabulary_prompt=None, binary=binary.path)


# --------------------------------------------------------------------------- #
# Parsing, against the document shape whisper.cpp writes
# --------------------------------------------------------------------------- #


def test_offsets_are_milliseconds():
    """`timestamps` is a formatted string and `offsets` is the machine-readable
    pair. Reading the former would need a parser and would round to 10 ms."""
    result = parse_output(CANNED_JSON)
    assert result.segments[-1].end == 258.5


def test_leading_whitespace_is_stripped():
    """whisper prefixes every segment with a space."""
    assert not any(s.text != s.text.strip() for s in parse_output(CANNED_JSON).segments)


def test_silent_windows_are_dropped():
    """An entry with no text is not a segment. Kept, it renders as an empty
    timestamped line in `transcript.md`."""
    payload = {
        **CANNED_JSON,
        "transcription": [
            {"offsets": {"from": 0, "to": 1000}, "text": "  "},
            {"offsets": {"from": 1000, "to": 2000}, "text": " Real words."},
        ],
    }
    result = parse_output(payload)
    assert [s.text for s in result.segments] == ["Real words."]


def test_an_empty_transcription_is_an_empty_transcript():
    """Silence is a valid recording, not a malformed document."""
    result = parse_output({**CANNED_JSON, "transcription": []})
    assert result.segments == []
    assert result.language == "en"


def test_the_detected_language_wins_over_the_requested_one():
    """`params.language` is `auto` under `-l auto`; `result.language` is the answer."""
    payload = {
        **CANNED_JSON,
        "params": {"language": "auto"},
        "result": {"language": "de"},
    }
    assert parse_output(payload).language == "de"


def test_the_requested_language_is_the_fallback():
    payload = {k: v for k, v in CANNED_JSON.items() if k != "result"}
    payload["params"] = {"language": "fr"}
    assert parse_output(payload).language == "fr"


def test_unicode_survives():
    payload = {
        **CANNED_JSON,
        "result": {"language": "de"},
        "transcription": [
            {"offsets": {"from": 0, "to": 1000}, "text": " Größenordnung — 日本語"}
        ],
    }
    assert parse_output(payload).segments[0].text == "Größenordnung — 日本語"


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"result": {"language": "en"}}, "no 'transcription' array"),
        ({"result": {"language": "en"}, "transcription": {}}, "no 'transcription' array"),
        ({"result": {"language": "en"}, "transcription": ["x"]}, "not an object"),
        (
            {"result": {"language": "en"}, "transcription": [{"text": "hi"}]},
            "no millisecond offsets",
        ),
        (
            {
                "result": {"language": "en"},
                "transcription": [{"offsets": {"from": "a", "to": "b"}, "text": "hi"}],
            },
            "non-numeric offsets",
        ),
        ({"transcription": []}, "no detected language"),
        ({"params": {"language": "auto"}, "transcription": []}, "no detected language"),
        ([], "not an object"),
    ],
)
def test_malformed_documents_are_rejected(payload: object, match: str):
    """Loudly, and named. A `Transcript` built out of a half-understood document
    reaches disk as `transcript.md` and is never looked at again."""
    with pytest.raises(WhisperOutputError, match=match):
        parse_output(payload)


# --------------------------------------------------------------------------- #
# slow — needs the real binary and weights
# --------------------------------------------------------------------------- #
#
# These are the tests that answer "does the vocabulary prompt do anything?" and
# "does it still do anything after 80 seconds?". Nothing above can answer either:
# both are properties of whisper's decoder, not of this module's arguments.
#
# They skip when `whisper-cli` is not on PATH or the weights are absent. Point
# them at weights with YT2K_WHISPER_MODEL if they are not in the default place.

WHISPER_MODEL_ENV_VAR = "YT2K_WHISPER_MODEL"
DEFAULT_MODEL_PATH = "~/.local/share/whisper.cpp/models/ggml-large-v3.bin"


def real_whisper() -> tuple[Path, Path]:
    binary = shutil.which("whisper-cli")
    if binary is None:
        pytest.skip("whisper-cli is not installed on this machine")
    model = Path(os.environ.get(WHISPER_MODEL_ENV_VAR, DEFAULT_MODEL_PATH)).expanduser()
    if not model.is_file():
        pytest.skip(f"no whisper weights at {model}; set {WHISPER_MODEL_ENV_VAR}")
    return Path(binary), model


def speech(dest: Path, **kwargs) -> Path:
    try:
        return fixtures.spoken_wav(dest, **kwargs)
    except fixtures.FixtureUnavailable as exc:  # pragma: no cover -- machine-dependent
        pytest.skip(str(exc))


@pytest.mark.slow
def test_real_transcription_produces_plausible_segments(tmp_path: Path):
    binary, model = real_whisper()
    result = transcribe(speech(tmp_path), model, vocabulary_prompt=None, binary=binary)
    assert result.segments, "synthesized speech must produce at least one segment"
    assert result.segments[0].end > result.segments[0].start
    assert all(
        earlier.start <= later.start
        for earlier, later in zip(result.segments, result.segments[1:], strict=False)
    )


@pytest.mark.slow
def test_the_vocabulary_prompt_changes_the_output(tmp_path: Path):
    """M4 calls this load-bearing rather than precautionary, and it is: the
    effect is a bias, weakened further by whisper.cpp's non-BPE prompt
    tokenizer, so "does this help at all?" is a real open question. If the two
    runs are identical, either the flag is not reaching the binary or D5 buys
    nothing on this material -- and those are worth telling apart before the
    captions stage is built on top of it."""
    binary, model = real_whisper()
    audio = speech(tmp_path)

    without = transcribe(audio, model, vocabulary_prompt=None, binary=binary)
    with_prompt = transcribe(
        audio,
        model,
        vocabulary_prompt=f"{fixtures.UNUSUAL_PROPER_NOUN}, scheduler, exponential backoff",
        binary=binary,
    )

    plain = " ".join(s.text for s in without.segments)
    biased = " ".join(s.text for s in with_prompt.segments)
    if fixtures.UNUSUAL_PROPER_NOUN.lower() in plain.lower():
        # Not a failure: the clip has stopped being able to measure anything.
        # Failing here would report "the prompt is broken" for a transcription
        # that was already right, which is the wrong thing to go and fix.
        pytest.skip(
            f"the model gets {fixtures.UNUSUAL_PROPER_NOUN!r} right unprompted on this "
            "clip, so it cannot measure the prompt's effect -- pick a rarer term"
        )
    assert fixtures.UNUSUAL_PROPER_NOUN.lower() in biased.lower(), (
        f"the prompt did not bias decoding: {biased!r}"
    )


@pytest.mark.slow
def test_the_prompt_still_steers_past_the_eviction_point(tmp_path: Path):
    """The assertion `--carry-initial-prompt` exists for, and the one that is
    invisible on a short clip.

    The lead-in is 90 seconds of **speech**, not silence. Whisper's initial
    prompt is evicted from the rolling text history by decoded tokens, not by
    elapsed time -- silence decodes to approximately nothing, so `prompt_past`
    never fills and nothing is trimmed. A padded-with-silence version of this
    test would pass with the flag removed, which is worse than no test, since
    this is the only assertion that proves the flag was set.

    The filler carries none of the vocabulary terms, so the only way the
    proper noun survives to the end is a prompt that is still in context when
    it is finally spoken.

    `language="en"` is passed rather than left to detection: a detection
    result taken off the filler would make a failure here ambiguous between
    "the prompt was evicted" and "whisper picked the wrong language".
    """
    binary, model = real_whisper()
    audio = speech(tmp_path, seconds_of_speech_before=90, name="late.wav")

    late = transcribe(
        audio,
        model,
        vocabulary_prompt=f"{fixtures.UNUSUAL_PROPER_NOUN}, scheduler, exponential backoff",
        binary=binary,
        language="en",
    )
    spoken = " ".join(s.text for s in late.segments)
    assert fixtures.UNUSUAL_PROPER_NOUN.lower() in spoken.lower(), (
        f"the prompt was evicted before the proper noun was spoken: {spoken!r}"
    )
