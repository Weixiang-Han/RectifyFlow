from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .clients import build_clients
from .adapters.bfcl import BFCLEnvironment, action_to_call_string
from .config import load_config, require, section
from .core.executor import RectifyFlowRuntime, RuntimeAction, parse_json_object
from .core.prompts import direct_action_prompt
from .resources import ResourceSampler
from .summarize import summarize, write_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone RectifyFlow on BFCL V4 full-task.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["rectifyflow", "cloud_only", "local_only"], required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = section(config, "datasets", "bfcl")
    repository_root = Path(require(config, "datasets.bfcl.repository_root"))
    data_root = Path(dataset.get("data_root") or repository_root / "bfcl_eval" / "data")
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from edge_cloud_agent.bfcl_runtime import activate_bfcl_runtime

    runtime_info = activate_bfcl_runtime(repository_root, data_root, expected_version=str(dataset.get("version", "BFCL_v4")))
    manifest_path = Path(args.manifest or require(config, "datasets.bfcl.manifest"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = list(manifest.get("tasks") or [])
    if args.limit > 0:
        tasks = tasks[: args.limit]
    output_dir = Path(require(config, "output_root")) / "bfcl" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("records.jsonl", "steps.jsonl", "raw_events.jsonl"):
        (output_dir / name).write_text("", encoding="utf-8")

    cloud, local = build_clients(config)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        env = BFCLEnvironment(data_root, task)
        row, steps, events = _run_case(env, args.mode, cloud, local, config)
        rows.append(row)
        _append(output_dir / "records.jsonl", row)
        for step in steps:
            _append(output_dir / "steps.jsonl", {"case_id": env.entry_id, **step})
        for event in events:
            _append(output_dir / "raw_events.jsonl", {"case_id": env.entry_id, **event})
        print(json.dumps(row, ensure_ascii=False))
    summary = summarize("bfcl", args.mode, rows)
    summary["runtime"] = {
        key: runtime_info.get(key)
        for key in ("version_prefix", "schema_tool_count", "schema_warnings", "git_commit")
    }
    write_summary(output_dir, summary)


def _run_case(env: Any, mode: str, cloud: Any, local: Any, config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    started = time.perf_counter()
    method = section(config, "method")
    resource = ResourceSampler(section(config, "resources"))
    runtime: RectifyFlowRuntime | None = None
    direct_history: list[dict[str, Any]] = []
    direct_events: list[dict[str, Any]] = []
    calls: list[str] = []
    steps: list[dict[str, Any]] = []
    error = ""
    max_steps = int(section(config, "execution").get("max_steps", 32))
    infer_name = f"rectifyflow_{mode}_{_safe_id(env.entry_id)}"
    with resource:
        try:
            if mode == "rectifyflow":
                runtime = RectifyFlowRuntime(
                    goal=env.goal, tools=env.tool_schemas, initial_context=env.initial_context,
                    cloud_client=cloud, local_client=local, config=method, case_id=env.entry_id,
                )
            for index in range(max_steps):
                if runtime is not None:
                    action = runtime.next_action()
                else:
                    client = cloud if mode == "cloud_only" else local
                    prompt = direct_action_prompt(env.goal, env.tool_schemas, direct_history)
                    completion = client.complete([{"role": "user", "content": prompt}], max_tokens=int(method.get("direct_action_max_tokens", 1000)))
                    direct_events.append({
                        "event_index": len(direct_events), "kind": "direct_model_call",
                        "executor": "cloud" if mode == "cloud_only" else "local", "raw": completion.text,
                        "input_tokens": completion.input_tokens, "output_tokens": completion.output_tokens,
                        "latency_ms": completion.latency_ms, "request_bytes": completion.request_bytes,
                        "response_bytes": completion.response_bytes,
                    })
                    action = _direct_action(parse_json_object(completion.text))
                if action.action != "tool":
                    steps.append({"step_id": index + 1, "action_type": "assistant_reply", "content": action.content, "tool_call_success": True})
                    break
                call = action_to_call_string(action.tool_name, action.arguments or {})
                observation, success = env.execute(action.tool_name, action.arguments or {}, infer_name)
                calls.append(call)
                step = {
                    "step_id": index + 1, "action_type": "tool_call", "node_id": action.node_id,
                    "tool_name": action.tool_name, "tool_arguments": action.arguments or {},
                    "call": call, "observation": observation, "tool_call_success": success,
                }
                steps.append(step)
                if runtime is not None:
                    runtime.observe(action, success=success, observation=observation)
                else:
                    direct_history.append(step)
            else:
                error = "max_steps_exceeded"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            direct_events.append({"event_index": len(direct_events), "kind": "framework_exception", "error": error})
    score = env.score(calls, f"rectifyflow_score_{mode}_{_safe_id(env.entry_id)}")
    events = list(runtime.trace.events) if runtime else direct_events
    metrics = runtime.trace.metrics() if runtime else _direct_metrics(direct_events, started)
    row = {
        "dataset": "bfcl", "mode": mode, "id": env.entry_id, "category": env.category,
        "index": env.index, "model": cloud.model_name if mode == "cloud_only" else local.model_name if mode == "local_only" else f"cloud={cloud.model_name};local={local.model_name}",
        "valid": bool(score["valid"]), "score": 1.0 if score["valid"] else 0.0,
        "checker_detail": score["detail"], "tool_calls": len(calls),
        "failed_tool_calls": sum(step.get("tool_call_success") is False for step in steps),
        "rectification_count": sum(event.get("kind") == "patch_accepted" for event in events),
        "local_repair_count": sum(event.get("kind") == "local_repair" for event in events),
        "model_results": [[calls]], "error": error,
        **metrics, **resource.metrics(),
    }
    return row, steps, events


def _direct_action(payload: dict[str, Any]) -> RuntimeAction:
    action = str(payload.get("action") or "respond").lower()
    if action == "tool":
        return RuntimeAction("tool", tool_name=str(payload.get("tool_name") or ""), arguments=payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {})
    return RuntimeAction("respond", content=str(payload.get("content") or ""))


def _direct_metrics(events: list[dict[str, Any]], started: float) -> dict[str, Any]:
    cloud_events = [event for event in events if event.get("executor") == "cloud"]
    local_events = [event for event in events if event.get("executor") == "local"]
    return {
        "cloud_calls": len(cloud_events), "cloud_input_tokens": sum(int(event.get("input_tokens", 0)) for event in cloud_events),
        "cloud_output_tokens": sum(int(event.get("output_tokens", 0)) for event in cloud_events),
        "cloud_total_tokens": sum(int(event.get("input_tokens", 0)) + int(event.get("output_tokens", 0)) for event in cloud_events),
        "cloud_latency_ms": sum(int(event.get("latency_ms", 0)) for event in cloud_events),
        "local_calls": len(local_events), "local_input_tokens": sum(int(event.get("input_tokens", 0)) for event in local_events),
        "local_output_tokens": sum(int(event.get("output_tokens", 0)) for event in local_events),
        "local_total_tokens": sum(int(event.get("input_tokens", 0)) + int(event.get("output_tokens", 0)) for event in local_events),
        "local_latency_ms": sum(int(event.get("latency_ms", 0)) for event in local_events),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "transmitted_to_cloud_bytes": sum(int(event.get("request_bytes", 0)) for event in cloud_events),
        "received_from_cloud_bytes": sum(int(event.get("response_bytes", 0)) for event in cloud_events),
        "communication_latency_ms": sum(int(event.get("latency_ms", 0)) for event in cloud_events),
    }


def _safe_id(value: str) -> str:
    return "".join(character if character.isalnum() or character == "_" else "_" for character in value)


def _append(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main()
