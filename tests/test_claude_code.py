"""`ClaudeCodeClient`: the subprocess transport, without ever spawning one.

Every test here injects `runner`, so the suite never runs `claude`. That matters
for the same reason `conftest.py` points the SDK at a closed port: a test that
shells out to a signed-in CLI spends real quota, and it does so silently.

The assertions are weighted toward the argv, because that is where this client's
correctness actually lives. Two of them exist because the failure they catch is
invisible in output:

* the prompt must sit **immediately after `-p`** -- trailing it after the other
  flags makes the CLI report no input at all, with exit 1 and empty stdout;
* the flags must be **identical across calls** -- anything varying per call
  re-writes the prompt cache, which is a five-fold cost difference per call and
  shows up nowhere except the bill.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from yt2k.claude_code import ClaudeCodeClient, ClaudeCodeNotFound
from yt2k.llm import (
    Image,
    LLMClient,
    LLMRefusalError,
    LLMSchemaError,
    LLMTransportError,
    LLMTruncatedError,
    StructuredRequest,
    TextRequest,
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "on_screen_text": {"type": "string"},
        "frame_type": {"type": "string", "enum": ["slide", "code", "other"]},
    },
    "required": ["description", "on_screen_text", "frame_type"],
    "additionalProperties": False,
}

VALID = {"description": "a terminal", "on_screen_text": "npm run build", "frame_type": "code"}


def envelope(**overrides: Any) -> dict[str, Any]:
    """The shape `claude -p --output-format json` actually returns."""
    base = {
        "is_error": False,
        "subtype": "success",
        "stop_reason": "tool_use",
        "num_turns": 2,
        "api_error_status": None,
        "permission_denials": [],
        "result": json.dumps(VALID),
        "structured_output": dict(VALID),
        "usage": {
            "input_tokens": 2,
            "output_tokens": 154,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 28528,
        },
        "modelUsage": {"claude-sonnet-5": {"costUSD": 0.011}},
        "total_cost_usd": 0.011,
    }
    base.update(overrides)
    return base


class Runner:
    """Stands in for `subprocess.run`, recording every argv it is handed."""

    def __init__(self, *envelopes: dict[str, Any] | Exception, stdout: str | None = None):
        self._queue = list(envelopes)
        self._stdout = stdout
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append(list(argv))
        self.kwargs.append(kwargs)
        if self._stdout is not None:
            return subprocess.CompletedProcess(argv, 0, self._stdout, "")
        nxt = self._queue.pop(0) if self._queue else envelope()
        if isinstance(nxt, Exception):
            raise nxt
        return subprocess.CompletedProcess(argv, 0, json.dumps(nxt), "")

    @property
    def argv(self) -> list[str]:
        return self.calls[0]


def client(runner: Runner) -> ClaudeCodeClient:
    return ClaudeCodeClient(binary="claude", runner=runner)


def frame_request(**kwargs: Any) -> StructuredRequest:
    defaults = {
        "model": "claude-sonnet-5",
        "system": "You describe video frames.",
        "prompt": "Describe this frame.",
        "schema": SCHEMA,
        "effort": "low",
    }
    defaults.update(kwargs)
    return StructuredRequest(**defaults)


def chapter_request(**kwargs: Any) -> TextRequest:
    defaults = {
        "model": "claude-opus-5",
        "system": "You write sections.",
        "prompt": "Chapter: Architecture",
        "effort": "high",
    }
    defaults.update(kwargs)
    return TextRequest(**defaults)


# --------------------------------------------------------------------------- #
# The protocol, and the promise that nothing spawns
# --------------------------------------------------------------------------- #


def test_it_satisfies_the_client_protocol() -> None:
    assert isinstance(ClaudeCodeClient(), LLMClient)


def test_no_test_in_this_file_spawns_a_subprocess() -> None:
    """The injected runner is the whole safety property.

    A `ClaudeCodeClient()` with no runner would call the signed-in CLI and spend
    real quota, so every test here passes one.
    """
    runner = Runner()
    client(runner).structured(frame_request())
    assert runner.calls, "the injected runner was bypassed"


# --------------------------------------------------------------------------- #
# argv
# --------------------------------------------------------------------------- #


class TestCommandShape:
    def test_the_prompt_sits_immediately_after_dash_p(self) -> None:
        """Trailing it after the flags makes the CLI see no input at all.

        The symptom is exit 1 with empty stdout and a message about stdin --
        nothing that points at argument order.
        """
        runner = Runner()
        client(runner).structured(frame_request())
        argv = runner.argv
        assert argv[1] == "-p"
        assert "Describe this frame." in argv[2]

    def test_the_system_prompt_leads_so_the_cached_prefix_is_stable(self) -> None:
        runner = Runner()
        client(runner).structured(frame_request())
        prompt = runner.argv[2]
        assert prompt.startswith("You describe video frames.")

    def test_model_and_effort_are_passed_through(self) -> None:
        runner = Runner()
        client(runner).structured(frame_request(model="claude-opus-5", effort="xhigh"))
        argv = runner.argv
        assert argv[argv.index("--model") + 1] == "claude-opus-5"
        assert argv[argv.index("--effort") + 1] == "xhigh"

    def test_the_schema_is_sent_for_structured_calls(self) -> None:
        runner = Runner()
        client(runner).structured(frame_request())
        argv = runner.argv
        assert json.loads(argv[argv.index("--json-schema") + 1]) == SCHEMA

    def test_a_text_call_sends_no_schema(self) -> None:
        runner = Runner(envelope(result="## [00:03:04] Architecture", structured_output=None))
        client(runner).text(chapter_request())
        assert "--json-schema" not in runner.argv

    def test_mcp_is_stripped_on_every_call(self) -> None:
        """~14.5k tokens of the cached prefix, and a third of the per-call cost."""
        runner = Runner()
        client(runner).structured(frame_request())
        argv = runner.argv
        assert "--strict-mcp-config" in argv
        assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {}}

    def test_the_flags_are_identical_across_calls(self) -> None:
        """Anything varying per call re-writes the prompt cache.

        Warm is ~$0.011 and a cache write is ~$0.055, so a flag that changes per
        invocation is a five-fold cost difference that shows up nowhere except
        the bill.
        """
        runner = Runner(envelope(), envelope())
        c = client(runner)
        c.structured(frame_request(prompt="first"))
        c.structured(frame_request(prompt="second"))

        def flags_only(argv: list[str]) -> list[str]:
            return [a for i, a in enumerate(argv) if i != 2]  # drop the prompt

        assert flags_only(runner.calls[0]) == flags_only(runner.calls[1])

    def test_stdin_is_closed(self) -> None:
        """The CLI waits ~3s on stdin otherwise, on every call."""
        runner = Runner()
        client(runner).structured(frame_request())
        assert runner.kwargs[0]["stdin"] is subprocess.DEVNULL


class TestToolAccess:
    def test_a_text_call_disallows_every_tool(self) -> None:
        runner = Runner(envelope(result="text", structured_output=None))
        client(runner).text(chapter_request())
        argv = runner.argv
        disallowed = argv[argv.index("--disallowedTools") + 1]
        for tool in ("Read", "Bash", "Write", "WebFetch", "Task"):
            assert tool in disallowed
        assert "--allowedTools" not in argv

    def test_an_imageless_structured_call_disallows_every_tool(self) -> None:
        runner = Runner()
        client(runner).structured(frame_request())
        assert "--allowedTools" not in runner.argv
        assert "--disallowedTools" in runner.argv

    def test_read_is_granted_only_when_there_is_an_image(self, tmp_path: Path) -> None:
        runner = Runner()
        image = Image(data=b"\xff\xd8\xff\xe0not-a-real-jpeg", media_type="image/jpeg")
        client(runner).structured(frame_request(image=image))
        argv = runner.argv
        assert argv[argv.index("--allowedTools") + 1] == "Read"


class TestImages:
    def test_the_image_is_written_to_a_file_the_prompt_names(self) -> None:
        runner = Runner()
        image = Image(data=b"\xff\xd8\xffbytes", media_type="image/jpeg")
        client(runner).structured(frame_request(image=image))
        prompt = runner.argv[2]
        # The path appears in the prompt, because the CLI reads images off disk.
        assert "yt2k-frame-" in prompt
        assert ".jpeg" in prompt or ".jpg" in prompt

    def test_the_file_is_gone_once_the_call_returns(self) -> None:
        """It exists for one call. A frame stage would otherwise leak 300 files."""
        seen: list[Path] = []

        class Peek(Runner):
            def __call__(self, argv: list[str], **kwargs: Any):
                for token in argv[2].split():
                    if "yt2k-frame-" in token:
                        seen.append(Path(token.rstrip(".,")))
                return super().__call__(argv, **kwargs)

        runner = Peek()
        image = Image(data=b"\xff\xd8\xffbytes", media_type="image/jpeg")
        client(runner).structured(frame_request(image=image))
        assert seen, "the prompt never named a file"
        assert seen[0].exists() is False, "the temp frame outlived the call"

    def test_the_file_is_removed_even_when_the_call_fails(self) -> None:
        seen: list[Path] = []

        class Peek(Runner):
            def __call__(self, argv: list[str], **kwargs: Any):
                for token in argv[2].split():
                    if "yt2k-frame-" in token:
                        seen.append(Path(token.rstrip(".,")))
                raise subprocess.TimeoutExpired(argv, 1.0)

        runner = Peek()
        image = Image(data=b"\xff\xd8\xffbytes", media_type="image/jpeg")
        with pytest.raises(LLMTransportError):
            client(runner).structured(frame_request(image=image))
        assert seen and seen[0].exists() is False


# --------------------------------------------------------------------------- #
# Envelope -> response
# --------------------------------------------------------------------------- #


class TestResponses:
    def test_structured_output_is_used_rather_than_reparsed(self) -> None:
        runner = Runner()
        response = client(runner).structured(frame_request())
        assert response.data == VALID

    def test_usage_is_carried_through(self) -> None:
        runner = Runner()
        usage = client(runner).structured(frame_request()).usage
        assert usage.cache_read_input_tokens == 28528
        assert usage.output_tokens == 154

    def test_the_model_that_answered_is_reported(self) -> None:
        runner = Runner(envelope(modelUsage={"claude-opus-5": {}}))
        assert client(runner).structured(frame_request()).model == "claude-opus-5"

    def test_a_missing_modelusage_falls_back_to_the_requested_model(self) -> None:
        runner = Runner(envelope(modelUsage={}))
        assert client(runner).structured(frame_request()).model == "claude-sonnet-5"

    def test_text_returns_the_result_body(self) -> None:
        runner = Runner(envelope(result="## [00:03:04] Architecture\n", structured_output=None))
        assert client(runner).text(chapter_request()).text.startswith("## [00:03:04]")

    def test_on_first_token_fires_once(self) -> None:
        fired: list[int] = []
        runner = Runner()
        client(runner).structured(frame_request(), on_first_token=lambda: fired.append(1))
        assert fired == [1]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TestErrors:
    def test_max_tokens_is_truncation_and_is_not_retryable(self) -> None:
        runner = Runner(envelope(stop_reason="max_tokens"))
        with pytest.raises(LLMTruncatedError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is False

    def test_a_refusal_is_reported_with_its_category(self) -> None:
        runner = Runner(envelope(stop_reason="refusal", stop_details={"category": "cyber"}))
        with pytest.raises(LLMRefusalError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.category == "cyber"

    def test_a_rate_limit_is_retryable(self) -> None:
        runner = Runner(envelope(is_error=True, api_error_status="429", subtype="error"))
        with pytest.raises(LLMTransportError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is True

    def test_a_4xx_is_not_retryable(self) -> None:
        runner = Runner(envelope(is_error=True, api_error_status="400", subtype="error"))
        with pytest.raises(LLMTransportError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is False

    def test_a_permission_denial_is_loud_and_not_retryable(self) -> None:
        """Retrying a denial just spends the same quota to be refused again."""
        runner = Runner(envelope(permission_denials=[{"tool": "Read"}]))
        with pytest.raises(LLMTransportError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is False
        assert "denied" in str(caught.value)

    def test_a_missing_structured_output_is_a_schema_error(self) -> None:
        """Retryable: another sample usually produces one."""
        runner = Runner(envelope(structured_output=None))
        with pytest.raises(LLMSchemaError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is True

    def test_output_that_violates_the_schema_is_a_schema_error(self) -> None:
        runner = Runner(envelope(structured_output={"description": "x"}))
        with pytest.raises(LLMSchemaError):
            client(runner).structured(frame_request())

    def test_non_json_stdout_is_not_retryable(self) -> None:
        """A parse failure repeats identically; retrying only spends more."""
        runner = Runner(stdout="Usage: claude [options]")
        with pytest.raises(LLMTransportError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is False

    def test_empty_stdout_is_reported_with_the_exit_code(self) -> None:
        runner = Runner(stdout="")
        with pytest.raises(LLMTransportError):
            client(runner).structured(frame_request())

    def test_a_timeout_is_retryable(self) -> None:
        runner = Runner(subprocess.TimeoutExpired(["claude"], 1.0))
        with pytest.raises(LLMTransportError) as caught:
            client(runner).structured(frame_request())
        assert caught.value.retryable is True

    def test_a_missing_binary_says_so_plainly(self, monkeypatch) -> None:
        monkeypatch.setattr("yt2k.claude_code.shutil.which", lambda _name: None)
        with pytest.raises(ClaudeCodeNotFound) as caught:
            ClaudeCodeClient(binary="claude").structured(frame_request())
        assert caught.value.retryable is False
        assert "not on PATH" in str(caught.value)


# --------------------------------------------------------------------------- #
# Session chaining (--resume)
# --------------------------------------------------------------------------- #


class TestSessionChaining:
    """Measured: chaining is ~3.5x cheaper per call.

        no resume   create=7773 read=20758   $0.0568  $0.0578  $0.0597
        resumed     create=   0 read=28531   $0.0142
                    create= 427 read=28531   $0.0161

    A fresh session never reaches zero cache-creation, so an unchained stage
    pays ~7.7k re-written tokens on every one of its 300 calls.
    """

    def test_the_first_call_opens_a_session(self) -> None:
        runner = Runner(envelope(session_id="sess-1"))
        c = client(runner)
        c.structured(frame_request())
        assert "--resume" not in runner.argv
        assert c.session_id == "sess-1"

    def test_later_calls_chain_onto_it(self) -> None:
        runner = Runner(envelope(session_id="sess-1"), envelope(session_id="sess-1"))
        c = client(runner)
        c.structured(frame_request(prompt="frame 1"))
        c.structured(frame_request(prompt="frame 2"))
        second = runner.calls[1]
        assert second[second.index("--resume") + 1] == "sess-1"

    def test_a_failed_turn_still_advances_the_session(self) -> None:
        """The session exists whether or not the turn succeeded.

        Opening a fresh one after a failure re-pays the cold prefix, which is
        the expensive thing this exists to avoid -- and a retry is exactly when
        that would happen.
        """
        runner = Runner(
            envelope(session_id="sess-1", is_error=True, api_error_status="429"),
            envelope(session_id="sess-1"),
        )
        c = client(runner)
        with pytest.raises(LLMTransportError):
            c.structured(frame_request())
        assert c.session_id == "sess-1"
        c.structured(frame_request())
        assert "--resume" in runner.calls[1]

    def test_reset_starts_a_new_session(self) -> None:
        """Between videos. Chaining video two onto video one carries every
        frame description of the first into the second's context."""
        runner = Runner(envelope(session_id="sess-1"), envelope(session_id="sess-2"))
        c = client(runner)
        c.structured(frame_request())
        c.reset()
        assert c.session_id is None
        c.structured(frame_request())
        assert "--resume" not in runner.calls[1]

    def test_chaining_can_be_switched_off(self) -> None:
        runner = Runner(envelope(session_id="sess-1"), envelope(session_id="sess-2"))
        c = ClaudeCodeClient(binary="claude", runner=runner, resume=False)
        c.structured(frame_request())
        c.structured(frame_request())
        assert all("--resume" not in argv for argv in runner.calls)

    def test_the_resume_flag_goes_last_so_the_cached_prefix_is_unchanged(self) -> None:
        """Everything before `--resume` must be byte-identical between calls, or
        the chaining saves nothing."""
        runner = Runner(envelope(session_id="s"), envelope(session_id="s"))
        c = client(runner)
        c.structured(frame_request(prompt="a"))
        c.structured(frame_request(prompt="b"))
        first, second = runner.calls
        assert second[-2:] == ["--resume", "s"]
        # Identical but for the prompt (index 2) and the trailing resume pair.
        assert first[3:] == second[3:-2]
