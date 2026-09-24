from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0

    def add(self, completion: Any) -> None:
        self.calls += 1
        self.input_tokens += int(getattr(completion, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(completion, "output_tokens", 0) or 0)
        self.latency_ms += int(getattr(completion, "latency_ms", 0) or 0)

    def add_failure(self, latency_ms: int) -> None:
        self.calls += 1
        self.latency_ms += int(latency_ms)


@dataclass
class Trace:
    case_id: str
    started_at: float = field(default_factory=time.perf_counter)
    events: list[dict[str, Any]] = field(default_factory=list)
    cloud: UsageTotals = field(default_factory=UsageTotals)
    local: UsageTotals = field(default_factory=UsageTotals)
    transmitted_to_cloud_bytes: int = 0
    received_from_cloud_bytes: int = 0
    communication_latency_ms: int = 0

    def emit(self, kind: str, **payload: Any) -> None:
        self.events.append({"event_index": len(self.events), "kind": kind, "elapsed_ms": self.elapsed_ms, **payload})

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self.started_at) * 1000)

    def metrics(self) -> dict[str, Any]:
        return {
            "cloud_calls": self.cloud.calls,
            "cloud_input_tokens": self.cloud.input_tokens,
            "cloud_output_tokens": self.cloud.output_tokens,
            "cloud_total_tokens": self.cloud.input_tokens + self.cloud.output_tokens,
            "cloud_latency_ms": self.cloud.latency_ms,
            "local_calls": self.local.calls,
            "local_input_tokens": self.local.input_tokens,
            "local_output_tokens": self.local.output_tokens,
            "local_total_tokens": self.local.input_tokens + self.local.output_tokens,
            "local_latency_ms": self.local.latency_ms,
            "elapsed_ms": self.elapsed_ms,
            "transmitted_to_cloud_bytes": self.transmitted_to_cloud_bytes,
            "received_from_cloud_bytes": self.received_from_cloud_bytes,
            "communication_latency_ms": self.communication_latency_ms,
        }

    def record_cloud(self, prompt: str, completion: Any) -> None:
        self.cloud.add(completion)
        self.transmitted_to_cloud_bytes += int(
            getattr(completion, "request_bytes", 0) or len(prompt.encode("utf-8"))
        )
        self.received_from_cloud_bytes += int(
            getattr(completion, "response_bytes", 0)
            or len(str(getattr(completion, "text", "")).encode("utf-8"))
        )
        self.communication_latency_ms += int(getattr(completion, "latency_ms", 0) or 0)

    def record_cloud_failure(self, prompt: str, latency_ms: int, error: str) -> None:
        self.cloud.add_failure(latency_ms)
        self.transmitted_to_cloud_bytes += len(prompt.encode("utf-8"))
        self.communication_latency_ms += int(latency_ms)
        self.emit("cloud_request_failed", error=error, latency_ms=int(latency_ms))


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
