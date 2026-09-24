from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

from .clients import build_clients
from .config import load_config, require, section
from .summarize import summarize, write_summary
from .resources import ResourceSampler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the standalone RectifyFlow ToolSandbox experiment.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["rectifyflow", "cloud_only", "local_only"], required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = section(config, "datasets", "toolsandbox")
    root = Path(require(config, "datasets.toolsandbox.repository_root"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    _install_langchain_pydantic_v1_compat()

    from openai import OpenAI
    from tool_sandbox.common.execution_context import RoleType
    from tool_sandbox.common.tool_discovery import ToolBackend
    from tool_sandbox.roles.execution_environment import ExecutionEnvironment
    from tool_sandbox.roles.openai_api_user import OpenAIAPIUser
    from tool_sandbox.scenarios import named_scenarios

    from .adapters.toolsandbox import RectifyFlowToolSandboxAgent

    manifest_path = Path(args.manifest or require(config, "datasets.toolsandbox.manifest"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenario_names = [
        str(item.get("id") or "") if isinstance(item, dict) else str(item)
        for item in manifest.get("scenarios", [])
    ]
    scenario_names = [name for name in scenario_names if name]
    if args.limit > 0:
        scenario_names = scenario_names[: args.limit]
    output_dir = Path(require(config, "output_root")) / "toolsandbox" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("records.jsonl", "steps.jsonl", "raw_events.jsonl"):
        (output_dir / filename).write_text("", encoding="utf-8")

    cloud, local = build_clients(config)
    scenarios = named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)
    user_config = section(config, "clients", "user_simulator") or section(config, "clients", "cloud")

    class ConfiguredUser(OpenAIAPIUser):
        def __init__(self) -> None:
            self.model_name = str(user_config.get("model_name") or cloud.model_name)
            env_name = str(user_config.get("api_key_env") or "")
            api_key = os.environ.get(env_name, "") if env_name else ""
            if env_name and not api_key:
                raise ValueError(f"environment variable {env_name} is not set")
            self.openai_client = OpenAI(api_key=api_key or "not-required", base_url=str(user_config.get("base_url") or "") or None)

    rows: list[dict[str, Any]] = []
    for scenario_name in scenario_names:
        started = time.perf_counter()
        agent = RectifyFlowToolSandboxAgent(
            args.mode,
            cloud,
            local,
            section(config, "method"),
            scenario_name,
        )
        user = ConfiguredUser()
        roles = {
            RoleType.USER: user,
            RoleType.EXECUTION_ENVIRONMENT: ExecutionEnvironment(),
            RoleType.AGENT: agent,
        }
        resource = ResourceSampler(section(config, "resources"))
        try:
            with resource:
                result = scenarios[scenario_name].play_and_evaluate(
                    roles=roles,
                    output_directory=output_dir / "trajectories",
                    scenario_name=scenario_name,
                )
            evaluation = result.evaluation_result
            metrics = agent.usage_metrics()
            row = {
                "dataset": "toolsandbox",
                "mode": args.mode,
                "scenario": scenario_name,
                "categories": [str(value) for value in scenarios[scenario_name].categories],
                "model": agent.model_name,
                "milestone_similarity": evaluation.milestone_similarity,
                "minefield_similarity": evaluation.minefield_similarity,
                "similarity": evaluation.similarity,
                "milestone_mapping": evaluation.milestone_mapping,
                "minefield_mapping": evaluation.minefield_mapping,
                "final_success": evaluation.similarity >= 1.0,
                "turn_count": evaluation.turn_count,
                "tool_calls": sum(record["action_type"] == "tool_call" for record in agent.step_records),
                "failed_tool_calls": sum(record.get("tool_call_success") is False for record in agent.step_records),
                "rectification_count": sum(event.get("kind") == "patch_accepted" for event in agent.raw_events),
                "local_repair_count": sum(event.get("kind") == "local_repair" for event in agent.raw_events),
                **metrics,
                **resource.metrics(),
                "exception_type": None,
            }
        except Exception as exc:
            metrics = agent.usage_metrics()
            row = {
                "dataset": "toolsandbox", "mode": args.mode, "scenario": scenario_name,
                "categories": [str(value) for value in scenarios[scenario_name].categories],
                "model": agent.model_name, "milestone_similarity": 0.0, "minefield_similarity": 0.0,
                "similarity": 0.0, "final_success": False, "turn_count": 0,
                "tool_calls": sum(record["action_type"] == "tool_call" for record in agent.step_records),
                "failed_tool_calls": sum(record.get("tool_call_success") is False for record in agent.step_records),
                "rectification_count": sum(event.get("kind") == "patch_accepted" for event in agent.raw_events),
                "local_repair_count": sum(event.get("kind") == "local_repair" for event in agent.raw_events),
                **metrics, **resource.metrics(), "exception_type": type(exc).__name__, "exception_message": str(exc),
            }
        finally:
            for role in roles.values():
                role.teardown()
        rows.append(row)
        _append(output_dir / "records.jsonl", row)
        for record in agent.step_records:
            _append(output_dir / "steps.jsonl", {"case_id": scenario_name, **record})
        for event in agent.raw_events:
            _append(output_dir / "raw_events.jsonl", {"case_id": scenario_name, **event})
        print(json.dumps(row, ensure_ascii=False))
    write_summary(output_dir, summarize("toolsandbox", args.mode, rows))


def _direct_metrics(events: list[dict[str, Any]], started: float) -> dict[str, Any]:
    cloud = [event for event in events if event.get("executor") == "cloud"]
    local = [event for event in events if event.get("executor") == "local"]
    return {
        "cloud_calls": len(cloud), "cloud_input_tokens": sum(int(item.get("input_tokens", 0)) for item in cloud),
        "cloud_output_tokens": sum(int(item.get("output_tokens", 0)) for item in cloud),
        "cloud_total_tokens": sum(int(item.get("input_tokens", 0)) + int(item.get("output_tokens", 0)) for item in cloud),
        "cloud_latency_ms": sum(int(item.get("latency_ms", 0)) for item in cloud),
        "local_calls": len(local), "local_input_tokens": sum(int(item.get("input_tokens", 0)) for item in local),
        "local_output_tokens": sum(int(item.get("output_tokens", 0)) for item in local),
        "local_total_tokens": sum(int(item.get("input_tokens", 0)) + int(item.get("output_tokens", 0)) for item in local),
        "local_latency_ms": sum(int(item.get("latency_ms", 0)) for item in local),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "transmitted_to_cloud_bytes": sum(int(item.get("request_bytes", 0)) for item in cloud),
        "received_from_cloud_bytes": sum(int(item.get("response_bytes", 0)) for item in cloud),
        "communication_latency_ms": sum(int(item.get("latency_ms", 0)) for item in cloud),
    }


def _append(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


def _install_langchain_pydantic_v1_compat() -> None:
    """Support the official ToolSandbox import on modern langchain-core releases."""
    try:
        import langchain_core.pydantic_v1  # type: ignore[import-not-found]  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    import pydantic.v1 as pydantic_v1

    module = types.ModuleType("langchain_core.pydantic_v1")
    for name in dir(pydantic_v1):
        if not name.startswith("__"):
            setattr(module, name, getattr(pydantic_v1, name))
    sys.modules["langchain_core.pydantic_v1"] = module


if __name__ == "__main__":
    main()
