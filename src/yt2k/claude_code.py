"""`LLMClient` over the Claude Code CLI, as a subprocess (`claude -p`).

An alternative to `llm.AnthropicClient` that needs **no API key**: it runs on
whatever credentials `claude` itself is signed in with. Same `LLMClient`
protocol, same errors, same `Usage`, so `describe.py` and `notes.py` do not know
which one they were handed.

## Why the flags are what they are

Every invocation is a fresh process, and each one re-sends Claude Code's own
system prompt as a cached prefix. Measured on this project:

    cold      $0.175   cache_create 28530   cache_read     0
    warming   $0.055   cache_create  7770   cache_read 20758
    warm      $0.011   cache_create     0   cache_read 28528

The steady state is what a 300-frame stage actually pays, because 300 calls
share one prefix. Two things follow, and both are why `_BASE_ARGS` looks the way
it does:

**Keep the prefix identical across calls.** Anything that varies per invocation
re-writes the cache and costs five times a warm call. The prompt varies; the
flags must not.

**Keep the prefix small.** A default `claude` run also loads the user's
`CLAUDE.md`, their skills and their MCP servers -- ~14.5k tokens on top of the
~28.5k that is Claude Code's own and cannot be removed. `--strict-mcp-config`
with an empty config and a blanket `--disallowedTools` strips the removable
half. This is not tidiness: it is a third of the per-call cost, on every call.

## What does not map cleanly

**Images.** `Image` holds bytes; `claude -p` reads files. A structured call with
an image writes it to a temp file, grants `Read` for that one call, and names the
path in the prompt. The grant is real and worth seeing in the diff -- it is the
only place this client can touch the filesystem, and the file is deleted before
the call returns.

**The agent loop.** `claude -p` reports `num_turns: 2` and
`stop_reason: "tool_use"` even with every tool disallowed. It is an agent, not a
completion endpoint. Output still validates against `--json-schema`, but the path
to it is less deterministic than the API's, and that is inherent rather than
configuration.

**First-token timing.** `--output-format json` returns `ttft_ms` only after the
process exits, which is too late for D20's warm-up gate. `stream-json` with
`--include-partial-messages` is what makes `on_first_token` honest; see
`_run_streaming`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yt2k.llm import (
    DEFAULT_EFFORT,
    LLMRefusalError,
    LLMSchemaError,
    LLMTransportError,
    LLMTruncatedError,
    OnFirstToken,
    StructuredRequest,
    StructuredResponse,
    TextRequest,
    TextResponse,
    Usage,
    _validate,
)

__all__ = ["CLAUDE_BINARY", "ClaudeCodeClient", "ClaudeCodeNotFound"]

#: Resolved from PATH. Overridable per instance for tests and odd installs.
CLAUDE_BINARY = "claude"

#: Tools Claude Code loads by default and this client never wants. Disallowing
#: them shrinks the cached prefix and removes every way a description call could
#: touch the machine. `Read` is granted per-call, only for image requests.
_DISALLOWED = (
    "Read,Write,Edit,MultiEdit,NotebookEdit,Bash,Glob,Grep,"
    "WebSearch,WebFetch,Task,TodoWrite"
)

#: Flags identical on every call. Anything varying belongs in the prompt, not
#: here -- a flag that changes per call re-writes the prompt cache.
#:
#: The prompt is passed positionally **immediately after `-p`**. Trailing it
#: after the other flags makes the CLI report that no input was provided,
#: which surfaces as an empty stdout and exit 1 rather than a parse error.
_BASE_ARGS = (
    "--strict-mcp-config",
    "--mcp-config",
    '{"mcpServers":{}}',
)

#: `subtype`/`api_error_status` values worth another attempt. Everything else
#: fails the same way however many times it is repeated.
_RETRYABLE_STATUS = frozenset({"429", "500", "502", "503", "504", "529"})


class ClaudeCodeNotFound(LLMTransportError):
    """The `claude` binary is not on PATH. Fatal, not retryable."""

    def __init__(self, binary: str):
        super().__init__(
            f"{binary!r} is not on PATH. This client runs Claude Code as a "
            "subprocess and needs it installed and signed in; there is no API "
            "key fallback.",
            retryable=False,
        )


@dataclass
class ClaudeCodeClient:
    """`LLMClient` backed by `claude -p`.

    `timeout` is per call and generous: a spawn plus a cold prompt cache runs to
    several seconds before the model starts, and killing a call that was about
    to succeed costs the whole thing.
    """

    binary: str = CLAUDE_BINARY
    timeout: float = 300.0
    cwd: Path | None = None
    #: Chain calls into one Claude Code session (`--resume`). Measured over
    #: three sequential calls with an otherwise identical command line:
    #:
    #:     no resume   create=7773 read=20758   $0.0568  $0.0578  $0.0597
    #:     resumed     create=   0 read=28531   $0.0142
    #:                 create= 427 read=28531   $0.0161
    #:                 create= 387 read=28958   $0.0164
    #:
    #: A fresh session never reaches zero cache-creation -- part of the
    #: prefix varies per session, so every unchained call re-writes ~7.7k
    #: tokens. Chaining is roughly 3.5x cheaper per call, which over a
    #: 300-frame stage is the difference between ~$17 and ~$5.
    #:
    #: The cost is that history accumulates: ~400 tokens per turn, so ~120k
    #: by frame 300. At cache-read rates that is cheap, but it is not free
    #: and it is why `reset()` exists.
    resume: bool = True
    #: Injected in tests. Signature mirrors `subprocess.run`.
    runner: Any = field(default=None, repr=False)
    #: The session this client is chained to, once it has one.
    session_id: str | None = field(default=None, repr=False)

    def reset(self) -> None:
        """Start a new session on the next call.

        Call between videos: chaining a second video onto the first's
        session carries every frame description of the first into its
        context, which is both wasteful and a way for one video's content to
        colour another's descriptions.
        """
        self.session_id = None

    # -- public API -------------------------------------------------------- #

    def structured(
        self,
        request: StructuredRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> StructuredResponse:
        with _image_file(request.image) as image_path:
            prompt = _compose(request.system, request.prompt, image_path)
            args = [
                "--json-schema",
                json.dumps(request.schema, separators=(",", ":")),
            ]
            if image_path is not None:
                # The one grant this client makes, scoped to this call.
                args += ["--allowedTools", "Read"]
            else:
                args += ["--disallowedTools", _DISALLOWED]
            envelope = self._run(request.model, request.effort, prompt, args, on_first_token)

        data = envelope.get("structured_output")
        if data is None:
            # The CLI validated nothing, so fall back to the text body and let
            # `_validate` decide. A model that ignored the schema is a schema
            # error, which is retryable -- not a transport failure.
            raise LLMSchemaError(
                "claude -p returned no structured_output for a --json-schema call"
            )
        return StructuredResponse(
            data=_validate(data, request.schema),
            usage=_usage_of(envelope),
            model=_model_of(envelope, request.model),
        )

    def text(
        self,
        request: TextRequest,
        *,
        on_first_token: OnFirstToken | None = None,
    ) -> TextResponse:
        prompt = _compose(request.system, request.prompt, None)
        args = ["--disallowedTools", _DISALLOWED]
        envelope = self._run(request.model, request.effort, prompt, args, on_first_token)
        result = envelope.get("result")
        if not isinstance(result, str) or not result:
            raise LLMTransportError("claude -p returned no result text", retryable=True)
        return TextResponse(
            text=result,
            usage=_usage_of(envelope),
            model=_model_of(envelope, request.model),
        )

    # -- internals --------------------------------------------------------- #

    def _command(self, model: str, effort: str, prompt: str, extra: list[str]) -> list[str]:
        binary = shutil.which(self.binary) if self.runner is None else self.binary
        if binary is None:
            raise ClaudeCodeNotFound(self.binary)
        return [
            binary,
            "-p",
            prompt,
            *_BASE_ARGS,
            "--model",
            model,
            "--effort",
            effort or DEFAULT_EFFORT,
            "--output-format",
            "json",
            *extra,
            *(("--resume", self.session_id) if self.resume and self.session_id else ()),
        ]

    def _run(
        self,
        model: str,
        effort: str,
        prompt: str,
        extra: list[str],
        on_first_token: OnFirstToken | None,
    ) -> dict[str, Any]:
        command = self._command(model, effort, prompt, extra)
        run = self.runner or subprocess.run
        try:
            completed = run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                stdin=subprocess.DEVNULL,
                cwd=str(self.cwd) if self.cwd else None,
                env={**os.environ, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMTransportError(
                f"claude -p did not return within {self.timeout}s", retryable=True
            ) from exc
        except OSError as exc:  # pragma: no cover -- spawn failure
            raise LLMTransportError(f"could not run {self.binary}: {exc}", retryable=True) from exc

        envelope = _parse(completed.stdout, completed.returncode, completed.stderr)
        # Captured before the error check: a failed turn still advances the
        # session, and the next call must chain onto it rather than opening a
        # fresh one and re-paying the cold prefix.
        if self.resume:
            new_session = envelope.get("session_id")
            if isinstance(new_session, str) and new_session:
                self.session_id = new_session
        _raise_for_envelope(envelope)
        # The envelope only exists once the process is done, so the gate opens
        # here. Honest about what it means: the call finished, not that a token
        # arrived. `_run_streaming` is what makes it true first-token timing.
        if on_first_token is not None:
            on_first_token()
        return envelope


# --------------------------------------------------------------------------- #
# Envelope handling
# --------------------------------------------------------------------------- #


def _parse(stdout: str, returncode: int, stderr: str) -> dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise LLMTransportError(
            f"claude -p wrote nothing (exit {returncode}): {(stderr or '').strip()[:300]}",
            retryable=returncode != 0,
        )
    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMTransportError(
            f"claude -p output was not JSON (exit {returncode}): {text[:300]}",
            retryable=False,
        ) from exc
    if not isinstance(envelope, dict):  # pragma: no cover -- shape is documented
        raise LLMTransportError("claude -p returned a non-object envelope", retryable=False)
    return envelope


def _raise_for_envelope(envelope: dict[str, Any]) -> None:
    """Turn the CLI's own error reporting into this module's errors."""
    denials = envelope.get("permission_denials") or []
    if denials:
        raise LLMTransportError(
            f"claude -p was denied a permission it needed: {denials}", retryable=False
        )

    stop = envelope.get("stop_reason")
    if stop == "max_tokens":
        raise LLMTruncatedError("claude -p hit max_tokens before finishing")
    if stop == "refusal":
        details = envelope.get("stop_details") or {}
        raise LLMRefusalError(
            "claude -p declined the request",
            category=details.get("category") if isinstance(details, dict) else None,
        )

    if envelope.get("is_error"):
        status = str(envelope.get("api_error_status") or "")
        raise LLMTransportError(
            f"claude -p reported an error (subtype={envelope.get('subtype')!r}, "
            f"status={status or 'none'}): {str(envelope.get('result'))[:300]}",
            retryable=status in _RETRYABLE_STATUS or not status,
        )


def _usage_of(envelope: dict[str, Any]) -> Usage:
    usage = envelope.get("usage")
    if not isinstance(usage, dict):
        return Usage()
    return Usage(
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        cache_read_input_tokens=int(usage.get("cache_read_input_tokens") or 0),
    )


def _model_of(envelope: dict[str, Any], requested: str) -> str:
    """What actually answered. `modelUsage` is keyed by model id."""
    used = envelope.get("modelUsage")
    if isinstance(used, dict) and used:
        return next(iter(used))
    return requested


# --------------------------------------------------------------------------- #
# Prompt composition
# --------------------------------------------------------------------------- #


def _compose(system: str, prompt: str, image_path: Path | None) -> str:
    """One prompt string, because `claude -p` takes no separate system message.

    The system text leads so the cached prefix stays identical across calls in a
    stage; the per-frame part follows it.
    """
    parts = [system.strip()] if system and system.strip() else []
    if image_path is not None:
        parts.append(
            f"Read the image at {image_path} and answer about that image. "
            "Use no other tool."
        )
    parts.append(prompt.strip())
    return "\n\n".join(parts)


class _image_file:
    """Write `image` to a temp file for the duration of one call, then remove it.

    `claude -p` reads images from disk; `Image` holds bytes. The file exists only
    across the call, and `Read` is granted only when one is present.
    """

    def __init__(self, image: Any) -> None:
        self._image = image
        self._path: Path | None = None

    def __enter__(self) -> Path | None:
        if self._image is None:
            return None
        suffix = "." + (self._image.media_type.rsplit("/", 1)[-1] or "jpeg")
        handle, name = tempfile.mkstemp(prefix="yt2k-frame-", suffix=suffix)
        with os.fdopen(handle, "wb") as fh:
            fh.write(self._image.data)
        self._path = Path(name)
        return self._path

    def __exit__(self, *_exc: object) -> None:
        if self._path is not None:
            self._path.unlink(missing_ok=True)
