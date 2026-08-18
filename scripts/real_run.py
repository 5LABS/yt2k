"""One real end-to-end ingest, with every token accounted for.

Not part of the package. This exists to answer "what does a real video actually
cost and produce", which no fixture can. It wraps the client in an accumulator,
runs the pipeline for real, and writes a usage report.

Usage:
    uv run python scripts/real_run.py <URL> [--out DIR] [--concurrency N]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yt2k import TOOL_VERSION
from yt2k.claude_code import ClaudeCodeClient
from yt2k.config import load_config
from yt2k.llm import (
    LLMClient,
    OnFirstToken,
    StructuredRequest,
    StructuredResponse,
    TextRequest,
    TextResponse,
)
from yt2k.pipeline import Runtime, ingest


class UsageAccumulator:
    """An `LLMClient` that records what every call cost, then delegates.

    Sits outside `RetryingClient` deliberately: a retried call is a call that
    was paid for, and a report that hides retries understates the bill.
    """

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    def _record(self, kind: str, model: str, usage: Any, seconds: float) -> None:
        self.calls.append(
            {
                "kind": kind,
                "model": model,
                "seconds": round(seconds, 2),
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens,
            }
        )
        done = len(self.calls)
        if done % 10 == 0 or kind == "text":
            print(f"    [{done} calls] last={kind} {seconds:.1f}s", flush=True)

    def structured(
        self, request: StructuredRequest, *, on_first_token: OnFirstToken | None = None
    ) -> StructuredResponse:
        started = time.monotonic()
        response = self.inner.structured(request, on_first_token=on_first_token)
        self._record("structured", response.model, response.usage, time.monotonic() - started)
        return response

    def text(
        self, request: TextRequest, *, on_first_token: OnFirstToken | None = None
    ) -> TextResponse:
        started = time.monotonic()
        response = self.inner.text(request, on_first_token=on_first_token)
        self._record("text", response.model, response.usage, time.monotonic() - started)
        return response

    def summary(self) -> dict[str, Any]:
        def total(field: str) -> int:
            return sum(call[field] for call in self.calls)

        by_kind: dict[str, dict[str, int]] = {}
        for call in self.calls:
            bucket = by_kind.setdefault(
                call["kind"],
                {"calls": 0, "input": 0, "output": 0, "cache_create": 0, "cache_read": 0},
            )
            bucket["calls"] += 1
            bucket["input"] += call["input_tokens"]
            bucket["output"] += call["output_tokens"]
            bucket["cache_create"] += call["cache_creation_input_tokens"]
            bucket["cache_read"] += call["cache_read_input_tokens"]

        return {
            "calls": len(self.calls),
            "totals": {
                "input_tokens": total("input_tokens"),
                "output_tokens": total("output_tokens"),
                "cache_creation_input_tokens": total("cache_creation_input_tokens"),
                "cache_read_input_tokens": total("cache_read_input_tokens"),
                "seconds": round(sum(call["seconds"] for call in self.calls), 1),
            },
            "by_kind": by_kind,
        }


def main() -> int:
    url = sys.argv[1]
    out = None
    concurrency = 1
    for index, arg in enumerate(sys.argv):
        if arg == "--out":
            out = Path(sys.argv[index + 1])
        if arg == "--concurrency":
            concurrency = int(sys.argv[index + 1])

    overrides: dict[str, Any] = {"frame_concurrency": concurrency}
    if out is not None:
        overrides["library_root"] = out
    cfg = load_config(overrides=overrides)

    # Sequential by default so the Claude Code session chain stays coherent:
    # `--resume` is inherently serial, and a shared session resumed from
    # parallel processes would interleave. One chain is ~3.5x cheaper per call
    # than unchained parallel, and time is not the constraint here.
    client = UsageAccumulator(ClaudeCodeClient())
    runtime = Runtime(client=client)

    print(f"library_root : {cfg.library_root}")
    print(f"models       : {cfg.description_model} / {cfg.notes_model}")
    print(f"concurrency  : {cfg.frame_concurrency}")
    print(f"whisper      : {cfg.whisper_binary} ({cfg.whisper_model})")
    print("running...", flush=True)

    started = time.monotonic()
    report = ingest(url, cfg, runtime=runtime)
    elapsed = time.monotonic() - started

    payload = {
        "url": url,
        "tool_version": TOOL_VERSION,
        "finished_at": datetime.now(UTC).isoformat(),
        "wall_seconds": round(elapsed, 1),
        "results": [
            {
                "video_id": result.ref.video_id,
                "title": result.ref.title,
                "bundle": str(result.bundle),
                "status": result.status.value if result.status else None,
                "failed_stage": result.failed_stage.value if result.failed_stage else None,
                "error": result.error,
                "skipped": result.skipped,
            }
            for result in report.results
        ],
        "usage": client.summary(),
        "calls": client.calls,
    }

    usage_path = Path(cfg.library_root) / ".state" / "last-run-usage.json"
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = payload["usage"]
    print()
    print(f"wall time    : {elapsed:.0f}s")
    print(f"llm calls    : {summary['calls']}")
    print(f"tokens in    : {summary['totals']['input_tokens']:,}")
    print(f"tokens out   : {summary['totals']['output_tokens']:,}")
    print(f"cache create : {summary['totals']['cache_creation_input_tokens']:,}")
    print(f"cache read   : {summary['totals']['cache_read_input_tokens']:,}")
    for result in report.results:
        print(f"  {result.ref.title[:50]}: {result.status} {result.error or ''}")
    print()
    print(f"USAGE REPORT : {usage_path}")
    return 0 if not report.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
