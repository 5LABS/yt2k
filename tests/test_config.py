"""Tests for configuration loading and the Config <-> Provenance correspondence.

The first section is the one that matters. SPEC states a rule -- "every value
that appears in provenance must be configurable, and every configurable value
must appear in provenance" -- and a rule nobody checks is a comment. These tests
compare the two field sets programmatically, so a knob added on one side only
fails here rather than in six months when a bundle turns out not to record what
built it.

They are deliberately not written as a list of expected names. A hand-written
list rots: someone adds a field, the list is not updated, and the test that was
supposed to catch that keeps passing.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_type_hints

import pytest

from yt2k.config import (
    CONFIG_PATH_ENV_VAR,
    DEFAULT_PROMPT_VERSIONS,
    ConfigError,
    load_config,
)
from yt2k.types import Config, Provenance

# --------------------------------------------------------------------------- #
# The critical test
# --------------------------------------------------------------------------- #


def test_every_knob_has_a_provenance_counterpart_and_vice_versa():
    """SPEC's configuration rule, checked by set comparison.

    The two exemptions are the only asymmetry, and both are declared in the
    production code next to the fields they describe rather than here:

    * `Config.PER_INVOCATION_FIELDS` -- `force` and `dry_run` change what this
      run does, not what the bundle contains.
    * `Config.LOCATION_FIELDS` -- paths. They say where something lives, not
      what it does; recording them would pin a bundle's provenance to one
      machine, and `whisper_binary_version` / `whisper_model` already record
      what those paths *mean*.
    * `Provenance.DERIVED_FIELDS` -- read off the environment rather than
      configured.

    Adding a field to either exemption set is a deliberate act that has to be
    justified in a docstring. Adding a knob and forgetting provenance is not,
    which is exactly the difference this test is protecting.
    """
    knobs = Config.field_names() - Config.PER_INVOCATION_FIELDS - Config.LOCATION_FIELDS
    recorded = Provenance.field_names() - Provenance.DERIVED_FIELDS
    assert knobs == recorded, (
        "Config and Provenance have drifted apart.\n"
        f"  in Config, not in Provenance: {sorted(knobs - recorded)}\n"
        f"  in Provenance, not in Config: {sorted(recorded - knobs)}"
    )


def test_the_exemption_sets_name_fields_that_actually_exist():
    # Guards the other direction: a renamed field leaves a stale exemption
    # behind, which would silently re-open the hole the test above closes.
    assert Config.field_names() >= Config.PER_INVOCATION_FIELDS
    assert Config.field_names() >= Config.LOCATION_FIELDS
    assert Provenance.field_names() >= Provenance.DERIVED_FIELDS


def test_every_exempt_config_field_is_a_path_or_a_flag():
    # The justification for the location exemption is that these are *paths*.
    # This stops an int knob being parked in the exemption list to make the test
    # above go green.
    hints = get_type_hints(Config)
    for name in Config.LOCATION_FIELDS:
        # `Path | None` is allowed: an *optional* location (vault_root) is
        # still a location. An int or str knob still cannot hide here.
        assert hints[name] is Path or hints[name] == (Path | None), (
            f"{name} is exempt but is not a path"
        )
    for name in Config.PER_INVOCATION_FIELDS:
        assert hints[name] is bool, f"{name} is exempt but is not a flag"


def test_no_derived_provenance_field_is_semantic():
    # A field that is not configurable but does mark bundles stale would be a
    # staleness you cannot act on: `refresh-stale` would rebuild the library and
    # the bundles would come out stale again.
    assert not (Provenance.DERIVED_FIELDS & Provenance.SEMANTIC_FIELDS)


def test_provenance_carries_the_config_values_through(config: Config):
    prov = config.provenance("9.9.9", whisper_binary_version="1.9.2")
    shared = Provenance.field_names() - Provenance.DERIVED_FIELDS
    for name in shared:
        assert getattr(prov, name) == getattr(config, name), name
    assert prov.tool_version == "9.9.9"
    assert prov.whisper_binary_version == "1.9.2"


def test_provenance_copies_prompt_versions_rather_than_aliasing_them(config: Config):
    prov = config.provenance("9.9.9")
    prov.prompt_versions["frame"] = "mutated"
    assert config.prompt_versions["frame"] != "mutated"


def test_whisper_binary_version_defaults_to_a_legible_placeholder(config: Config):
    # It is recorded-only, so it never affects staleness -- but a bundle written
    # without it should say so in its own frontmatter rather than carry "".
    assert config.provenance("9.9.9").whisper_binary_version == "unknown"


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #


def test_defaults_are_the_values_spec_records(config: Config):
    assert config.whisper_model == "large-v3"
    assert config.vocabulary_token_budget == 150
    assert config.description_model == "claude-sonnet-5"
    assert config.notes_model == "claude-opus-5"
    assert config.dhash_threshold == 8
    assert config.sample_interval_seconds == 2
    assert config.max_kept_frames == 300
    assert config.max_video_height == 1080
    assert config.transcript_window_seconds == 30
    assert config.frame_concurrency == 5
    assert config.prompt_versions == DEFAULT_PROMPT_VERSIONS
    assert config.force is False
    assert config.dry_run is False


def test_a_missing_config_file_is_not_an_error(tmp_path: Path):
    assert load_config(config_path=tmp_path / "nope.toml").dhash_threshold == 8


def test_default_prompt_versions_are_the_three_prompts_that_exist():
    # PROMPTS.md has three prompts. The chapterless-video segmentation prompt is
    # a known open decision, not an oversight -- when it is written it gets a
    # fourth entry here, and every existing bundle correctly goes stale.
    assert set(DEFAULT_PROMPT_VERSIONS) == {"frame", "chapter", "tldr"}


# --------------------------------------------------------------------------- #
# Precedence
# --------------------------------------------------------------------------- #


def _write_config(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_file_overrides_defaults(tmp_path: Path):
    path = _write_config(tmp_path / "c.toml", "dhash_threshold = 12\n")
    assert load_config(config_path=path).dhash_threshold == 12


def test_flags_override_the_file(tmp_path: Path):
    path = _write_config(tmp_path / "c.toml", "dhash_threshold = 12\n")
    cfg = load_config(overrides={"dhash_threshold": 20}, config_path=path)
    assert cfg.dhash_threshold == 20


def test_the_full_precedence_chain(tmp_path: Path):
    path = _write_config(
        tmp_path / "c.toml", "dhash_threshold = 12\nmax_kept_frames = 50\n"
    )
    cfg = load_config(overrides={"dhash_threshold": 20}, config_path=path)
    assert cfg.dhash_threshold == 20  # flag
    assert cfg.max_kept_frames == 50  # file
    assert cfg.sample_interval_seconds == 2  # default


def test_none_overrides_are_ignored(tmp_path: Path):
    # Typer hands every unset flag through as None. Filtering here rather than
    # at each call site means a CLI cannot accidentally null out the config file
    # by passing its whole flag set.
    cfg = load_config(
        overrides={"dhash_threshold": None, "max_kept_frames": 7},
        config_path=tmp_path / "nope.toml",
    )
    assert cfg.dhash_threshold == 8
    assert cfg.max_kept_frames == 7


def test_the_config_path_env_var_is_honoured(tmp_path: Path, monkeypatch):
    path = _write_config(tmp_path / "c.toml", "dhash_threshold = 3\n")
    monkeypatch.setenv(CONFIG_PATH_ENV_VAR, str(path))
    assert load_config().dhash_threshold == 3


# --------------------------------------------------------------------------- #
# Rejection
# --------------------------------------------------------------------------- #


def test_an_unknown_setting_in_the_file_is_an_error(tmp_path: Path):
    # A misspelled knob that is silently ignored looks exactly like one that was
    # applied and did nothing.
    path = _write_config(tmp_path / "c.toml", "dhash_threshhold = 12\n")
    with pytest.raises(ConfigError, match="dhash_threshhold"):
        load_config(config_path=path)


def test_per_invocation_flags_cannot_be_set_in_the_file(tmp_path: Path):
    # `force = true` sitting in a config file would silently disable the D8
    # guard for every run on that machine.
    path = _write_config(tmp_path / "c.toml", "force = true\n")
    with pytest.raises(ConfigError, match="per-invocation"):
        load_config(config_path=path)


def test_an_unknown_override_is_an_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="notes_lang"):
        load_config(
            overrides={"notes_lang": "de"}, config_path=tmp_path / "nope.toml"
        )


def test_malformed_toml_is_an_error(tmp_path: Path):
    path = _write_config(tmp_path / "c.toml", "dhash_threshold = = 3\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(config_path=path)


@pytest.mark.parametrize(
    "body,message",
    [
        ("dhash_threshold = 'eight'\n", "expected an integer"),
        ("dhash_threshold = true\n", "expected an integer"),
        ("whisper_model = 42\n", "expected a non-empty string"),
        ("whisper_model = ''\n", "expected a non-empty string"),
        ("library_root = 3\n", "expected a path"),
        ("prompt_versions = 'frame/1'\n", "expected a table"),
    ],
)
def test_wrong_types_are_rejected_by_name(tmp_path: Path, body: str, message: str):
    path = _write_config(tmp_path / "c.toml", body)
    with pytest.raises(ConfigError, match=message):
        load_config(config_path=path)


@pytest.mark.parametrize(
    "body,message",
    [
        # Whisper's hard ceiling. A larger budget does not fail -- it silently
        # truncates the prompt from the front, which looks exactly like success.
        ("vocabulary_token_budget = 400\n", "must be <= 223"),
        ("vocabulary_token_budget = 0\n", "must be >= 1"),
        # dHash is 64 bits wide; a larger distance is unreachable, so this would
        # keep exactly one frame per video and look like an aggressive dedup.
        ("dhash_threshold = 65\n", "must be <= 64"),
        ("dhash_threshold = -1\n", "must be >= 0"),
        ("frame_concurrency = 0\n", "must be >= 1"),
        ("max_kept_frames = 0\n", "must be >= 1"),
        ("sample_interval_seconds = 0\n", "must be >= 1"),
        ("max_video_height = 0\n", "must be >= 1"),
        ("transcript_window_seconds = 0\n", "must be >= 1"),
    ],
)
def test_out_of_range_knobs_are_rejected(tmp_path: Path, body: str, message: str):
    path = _write_config(tmp_path / "c.toml", body)
    with pytest.raises(ConfigError, match=message):
        load_config(config_path=path)


# --------------------------------------------------------------------------- #
# Coercion
# --------------------------------------------------------------------------- #


def test_paths_are_expanded(tmp_path: Path):
    path = _write_config(tmp_path / "c.toml", 'library_root = "~/somewhere"\n')
    root = load_config(config_path=path).library_root
    assert root.is_absolute() and "~" not in str(root)


def test_prompt_versions_merge_over_the_defaults(tmp_path: Path):
    # Overriding one prompt must not silently drop the other two from
    # provenance -- a bundle missing a prompt version would read as stale
    # against every future config.
    path = _write_config(
        tmp_path / "c.toml", '[prompt_versions]\nframe = "frame/2"\n'
    )
    versions = load_config(config_path=path).prompt_versions
    assert versions == {**DEFAULT_PROMPT_VERSIONS, "frame": "frame/2"}


def test_prompt_versions_accept_a_new_prompt_name(tmp_path: Path):
    # The segmentation prompt does not exist yet (an open decision). When it
    # does, it must be settable without editing this module.
    path = _write_config(
        tmp_path / "c.toml", '[prompt_versions]\nsegmentation = "segmentation/1"\n'
    )
    assert load_config(config_path=path).prompt_versions["segmentation"] == "segmentation/1"


def test_an_empty_prompt_version_is_rejected(tmp_path: Path):
    path = _write_config(tmp_path / "c.toml", '[prompt_versions]\nframe = ""\n')
    with pytest.raises(ConfigError, match="prompt_versions.frame"):
        load_config(config_path=path)


def test_the_config_fixture_stays_inside_tmp_path(config: Config, tmp_path: Path):
    # Guards the guard: if this fixture ever pointed at the real library root, a
    # downstream module's tests would write into the developer's knowledge base.
    for path in (config.library_root, config.whisper_binary, config.whisper_model_path):
        assert tmp_path in path.parents or path == tmp_path


def test_a_partial_prompt_version_override_keeps_the_others(tmp_path):
    """Finding 11: precedence layers merge, they do not reset.

    `_coerce` used to merge every table over `DEFAULT_PROMPT_VERSIONS`, so a CLI
    flag naming one prompt version silently reverted the others to defaults --
    and since prompt versions are semantic provenance, that would mark bundles
    stale for prompts nobody touched.
    """
    config = tmp_path / "config.toml"
    config.write_text(
        "[prompt_versions]\nframe = 'frame/9'\nchapter = 'chapter/9'\ntldr = 'tldr/9'\n",
        encoding="utf-8",
    )
    from_file = load_config(config_path=config)
    assert from_file.prompt_versions["frame"] == "frame/9"
    assert from_file.prompt_versions["chapter"] == "chapter/9"

    overridden = load_config(
        config_path=config, overrides={"prompt_versions": {"frame": "frame/10"}}
    )
    assert overridden.prompt_versions["frame"] == "frame/10"
    # The file's other entries survive the partial override.
    assert overridden.prompt_versions["chapter"] == "chapter/9"
    assert overridden.prompt_versions["tldr"] == "tldr/9"
