"""Configuration loading and the provenance record it produces.

Precedence, per SPEC's "Configuration" section:

    CLI flags  >  ~/.config/yt2k/config.toml  >  defaults

The config file is flat TOML keyed by `Config` field name, with one optional
sub-table:

    library_root = "~/knowledge/youtube"
    dhash_threshold = 8

    [prompt_versions]
    frame = "frame/1"

Unknown keys are an error rather than a shrug. A misspelled knob that is
silently ignored looks exactly like one that was applied and did nothing, which
is the failure class this whole project is built to avoid.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any, get_type_hints

from yt2k.types import Config

__all__ = [
    "DEFAULTS",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_LIBRARY_ROOT",
    "DEFAULT_PROMPT_VERSIONS",
    "CONFIG_PATH_ENV_VAR",
    "ConfigError",
    "load_config",
]


class ConfigError(Exception):
    """A configuration file or override that cannot be turned into a `Config`.

    Fatal per SPEC's failure taxonomy: abort the run with a clear message.
    """


CONFIG_PATH_ENV_VAR = "YT2K_CONFIG"

DEFAULT_CONFIG_PATH = Path("~/.config/yt2k/config.toml").expanduser()
DEFAULT_LIBRARY_ROOT = Path("~/knowledge/youtube").expanduser()

#: Prompt identity, not prompt text. PROMPTS.md holds the text; these strings go
#: into provenance and are semantic (D21) -- a rewrite bumps the version and
#: marks every existing bundle stale, exactly as a model swap does.
DEFAULT_PROMPT_VERSIONS: dict[str, str] = {
    "frame": "frame/1",
    "chapter": "chapter/1",
    "tldr": "tldr/1",
}

#: Every `Config` field, with the defaults DECISIONS.md and SPEC.md record.
#: Several of these are uncalibrated starting points rather than measurements --
#: `dhash_threshold`, `sample_interval_seconds`, `max_kept_frames` and
#: `transcript_window_seconds` are all open items. They are configurable for
#: that reason; do not tune them blind.
DEFAULTS: dict[str, Any] = {
    "library_root": DEFAULT_LIBRARY_ROOT,
    # Resolved from PATH when relative. The tool verifies it exists and is
    # >= v1.8.1 at startup (transcribe.whisper_version).
    "whisper_binary": Path("whisper-cli"),
    "whisper_model": "large-v3",
    "whisper_model_path": Path(
        "~/.local/share/whisper.cpp/models/ggml-large-v3.bin"
    ).expanduser(),
    "vocabulary_token_budget": 150,  # of whisper's hard 223-token ceiling (D5)
    "description_model": "claude-sonnet-5",
    "notes_model": "claude-opus-5",
    "dhash_threshold": 8,
    "sample_interval_seconds": 2,
    "max_kept_frames": 300,  # per-video spend bound (D8)
    "max_video_height": 1080,
    "transcript_window_seconds": 30,
    "frame_concurrency": 5,  # 4-6 (D20)
    # Off. A paid vision call per frame bought a prose description and a
    # type judgement for ~$0.28 and 15-55s each, most of it spent
    # transcribing text `ocr.extract` reads in 163ms for nothing. With it
    # off, frames land in notes.md as a picking list for a human.
    "interpret_frames": False,
    "description_effort": "high",
    "notes_effort": "high",
    "prompt_versions": DEFAULT_PROMPT_VERSIONS,
    # No vault by default: emitting into an Obsidian vault is opt-in
    # (config file or --vault). TOML has no null, so "off" is simply the
    # key being absent.
    "vault_root": None,
    "force": False,
    "dry_run": False,
}

#: Lower bound and, where one exists, upper bound for each numeric knob.
#: `vocabulary_token_budget`'s ceiling is whisper's own: prompts longer than 223
#: tokens are truncated from the front with no error, so a config above it does
#: not fail, it just quietly discards the vocabulary (SPEC, "The initial-prompt
#: budget"). `dhash_threshold`'s is the 64-bit hash width -- a larger Hamming
#: distance is unreachable, so it would keep exactly one frame per video.
_BOUNDS: dict[str, tuple[int, int | None]] = {
    "vocabulary_token_budget": (1, 223),
    "dhash_threshold": (0, 64),
    "sample_interval_seconds": (1, None),
    "max_kept_frames": (1, None),
    "max_video_height": (1, None),
    "transcript_window_seconds": (1, None),
    "frame_concurrency": (1, None),
}


def _field_hints() -> dict[str, Any]:
    return get_type_hints(Config)


def _coerce(name: str, value: Any, hint: Any, base: Any = None) -> Any:
    """Turn one TOML/CLI value into the type `Config` declares for it.

    `base` is the value this layer is overriding -- the accumulated result of
    every lower-precedence layer. It matters only for table-valued settings:
    a partial override has to merge over what is already there, not over the
    module defaults, or setting one key silently reverts the rest.
    """
    if hint == (Path | None):
        if value is None:
            return None
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{name}: expected a path, got {type(value).__name__}")
        return Path(value).expanduser()
    if hint is Path:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{name}: expected a path, got {type(value).__name__}")
        return Path(value).expanduser()
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{name}: expected true or false, got {value!r}")
        return value
    if hint is int:
        # bool is a subclass of int; `dhash_threshold = true` is a mistake.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{name}: expected an integer, got {value!r}")
        low, high = _BOUNDS.get(name, (None, None))
        if low is not None and value < low:
            raise ConfigError(f"{name}: must be >= {low}, got {value}")
        if high is not None and value > high:
            raise ConfigError(f"{name}: must be <= {high}, got {value}")
        return value
    if hint is str:
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{name}: expected a non-empty string, got {value!r}")
        return value
    if hint == dict[str, str]:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{name}: expected a table, got {type(value).__name__}")
        merged = dict(base) if isinstance(base, Mapping) else dict(DEFAULT_PROMPT_VERSIONS)
        for key, entry in value.items():
            if not isinstance(entry, str) or not entry:
                raise ConfigError(f"{name}.{key}: expected a non-empty string")
            merged[key] = entry
        return merged
    raise ConfigError(f"{name}: no coercion rule for {hint!r}")  # pragma: no cover


def _read_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc


def load_config(
    *,
    overrides: Mapping[str, Any] | None = None,
    config_path: Path | None = None,
) -> Config:
    """Build the effective `Config` for one invocation.

    `overrides` is keyed by `Config` field name and is where CLI flags go.
    Entries whose value is `None` are ignored, so a caller can pass the whole
    flag set through without first filtering out the ones the user did not
    supply.

    `config_path` defaults to `$YT2K_CONFIG` if set, otherwise
    `~/.config/yt2k/config.toml`. A path that does not exist is not an error --
    the defaults stand. Pass an explicit path in tests; leaving it to the
    default would make the result depend on the developer's own machine.
    """
    if config_path is None:
        env_path = os.environ.get(CONFIG_PATH_ENV_VAR)
        config_path = Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_PATH

    hints = _field_hints()
    known = Config.field_names()

    values = dict(DEFAULTS)
    values["prompt_versions"] = dict(DEFAULT_PROMPT_VERSIONS)

    file_values = _read_file(config_path)
    for name, value in file_values.items():
        if name not in known:
            raise ConfigError(
                f"{config_path}: unknown setting {name!r}. "
                f"Known settings: {', '.join(sorted(known - Config.PER_INVOCATION_FIELDS))}"
            )
        if name in Config.PER_INVOCATION_FIELDS:
            raise ConfigError(
                f"{config_path}: {name!r} is a per-invocation flag and cannot be "
                "set in the config file"
            )
        values[name] = _coerce(name, value, hints[name], values.get(name))

    for name, value in (overrides or {}).items():
        if name not in known:
            raise ConfigError(f"unknown override {name!r}")
        if value is None:
            continue
        values[name] = _coerce(name, value, hints[name], values.get(name))

    missing = known - set(values)
    if missing:  # pragma: no cover -- guards a field added without a default
        raise ConfigError(f"no default for: {', '.join(sorted(missing))}")

    return Config(**{f.name: values[f.name] for f in fields(Config)})
