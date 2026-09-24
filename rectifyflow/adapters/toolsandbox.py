from __future__ import annotations

import inspect
import json
import time
from typing import Any, Optional

from tool_sandbox.common.execution_context import RoleType, get_current_context
from tool_sandbox.common.message_conversion import Message
from tool_sandbox.roles.base_role import BaseRole

from ..clients import ChatClient
from ..core.executor import RectifyFlowRuntime, RuntimeAction, parse_json_object
from ..core.prompts import direct_action_prompt


class RectifyFlowToolSandboxAgent(BaseRole):
    role_type: RoleType = RoleType.AGENT

    def __init__(
        self,
        mode: str,
        cloud_client: ChatClient,
        local_client: ChatClient,
        method_config: dict[str, Any],
        scenario_name: str,
    ) -> None:
        self.mode = mode
        self.cloud_client = cloud_client
        self.local_client = local_client
        self.method_config = method_config
        self.scenario_name = scenario_name
        self.runtime: RectifyFlowRuntime | None = None
        self.runtime_generation = 0
        self.archived_runtime_events: list[dict[str, Any]] = []
        self.archived_runtime_metrics: list[dict[str, Any]] = []
        self.active_goal = ""
        self.pending: dict[str, Any] | None = None
        self.direct_history: list[dict[str, Any]] = []
        self.step_records: list[dict[str, Any]] = []
        self.raw_events: list[dict[str, Any]] = []
        self.started_at = time.perf_counter()

    @property
    def model_name(self) -> str:
        if self.mode == "cloud_only":
            return self.cloud_client.model_name
        if self.mode == "local_only":
            return self.local_client.model_name
        return f"cloud={self.cloud_client.model_name};local={self.local_client.model_name}"

    def respond(self, ending_index: Optional[int] = None) -> None:
        messages = self.get_messages(ending_index=ending_index)
        self.messages_validation(messages)
        messages = self.filter_messages(messages)
        if messages[-1].sender == RoleType.SYSTEM:
            return
        self._consume_pending_result(messages)
        tools = self.get_available_tools()
        schemas = [_tool_schema(name, tool) for name, tool in tools.items()]
        goal = _user_goal(messages)
        if self.mode == "rectifyflow":
            if self.runtime is None or (self.runtime.done and goal != self.active_goal):
                if self.runtime is not None:
                    self.archived_runtime_events.extend(self.runtime.trace.events)
                    self.archived_runtime_metrics.append(self.runtime.trace.metrics())
                self.runtime_generation += 1
                self.active_goal = goal
                self.runtime = RectifyFlowRuntime(
                    goal=goal,
                    tools=schemas,
                    initial_context={},
                    cloud_client=self.cloud_client,
                    local_client=self.local_client,
                    config=self.method_config,
                    case_id=f"{self.scenario_name}:turn:{self.runtime_generation}",
                )
            action = self.runtime.next_action()
        else:
            client = self.cloud_client if self.mode == "cloud_only" else self.local_client
            completion = client.complete(
                [{"role": "user", "content": direct_action_prompt(goal, schemas, self.direct_history)}],
                max_tokens=int(self.method_config.get("direct_action_max_tokens", 900)),
            )
            self.raw_events.append({
                "kind": "direct_model_call",
                "executor": "cloud" if self.mode == "cloud_only" else "local",
                "raw": completion.text,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
                "latency_ms": completion.latency_ms,
                "request_bytes": completion.request_bytes,
                "response_bytes": completion.response_bytes,
            })
            payload = parse_json_object(completion.text)
            action = RuntimeAction(
                action=str(payload.get("action") or "respond"),
                tool_name=str(payload.get("tool_name") or ""),
                arguments=payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {},
                content=str(payload.get("content") or ""),
            )
        response = self._to_message(action, tools)
        self.add_messages([response])
        record = {
            "step_id": len(self.step_records) + 1,
            "action_emitted_elapsed_ms": int((time.perf_counter() - self.started_at) * 1000),
            "mode": self.mode,
            "executor": "local" if self.mode == "rectifyflow" else self.mode.removesuffix("_only"),
            "action_type": "tool_call" if action.action == "tool" else "assistant_reply",
            "node_id": action.node_id,
            "tool_name": action.tool_name,
            "tool_arguments": action.arguments or {},
            "tool_call_id": response.openai_tool_call_id,
            "tool_call_success": None if action.action == "tool" else True,
        }
        self.step_records.append(record)
        if action.action == "tool":
            self.pending = {"action": action, "tool_call_id": response.openai_tool_call_id, "record": record}
        if self.runtime is not None:
            self.raw_events = [*self.archived_runtime_events, *self.runtime.trace.events]

    def usage_metrics(self) -> dict[str, Any]:
        if self.runtime is None:
            return _direct_usage_metrics(self.raw_events, self.started_at)
        metrics = [*self.archived_runtime_metrics, self.runtime.trace.metrics()]
        additive = {
            "cloud_calls", "cloud_input_tokens", "cloud_output_tokens", "cloud_total_tokens",
            "cloud_latency_ms", "local_calls", "local_input_tokens", "local_output_tokens",
            "local_total_tokens", "local_latency_ms", "transmitted_to_cloud_bytes",
            "received_from_cloud_bytes", "communication_latency_ms",
        }
        result = {key: sum(float(item.get(key, 0) or 0) for item in metrics) for key in additive}
        result["elapsed_ms"] = int((time.perf_counter() - self.started_at) * 1000)
        return result

    def _consume_pending_result(self, messages: list[Message]) -> None:
        if not self.pending:
            return
        call_id = self.pending["tool_call_id"]
        for message in reversed(messages):
            if message.sender != RoleType.EXECUTION_ENVIRONMENT or message.recipient != RoleType.AGENT:
                continue
            if call_id and message.openai_tool_call_id != call_id:
                continue
            success = not bool(getattr(message, "tool_call_exception", None))
            observation = str(message.content)
            self.pending["record"]["tool_call_success"] = success
            self.pending["record"]["observation"] = observation
            action = self.pending["action"]
            if self.runtime is not None:
                self.runtime.observe(action, success=success, observation=observation)
            else:
                self.direct_history.append({
                    "tool_name": action.tool_name,
                    "arguments": action.arguments,
                    "tool_call_success": success,
                    "observation": observation,
                })
            self.pending = None
            return

    def _to_message(self, action: RuntimeAction, available_tools: dict[str, Any]) -> Message:
        if action.action == "tool" and action.tool_name in available_tools:
            tool_call_id = f"call_rectifyflow_{len(self.step_records) + 1}_{int(time.time() * 1000)}"
            execution_name = get_current_context().get_execution_facing_tool_name(action.tool_name)
            arguments = action.arguments or {}
            return Message(
                sender=self.role_type,
                recipient=RoleType.EXECUTION_ENVIRONMENT,
                content=(
                    f"{tool_call_id}_parameters = {repr(arguments)}\n"
                    f"{tool_call_id}_response = {execution_name}(**{tool_call_id}_parameters)\n"
                    f"print(repr({tool_call_id}_response))"
                ),
                openai_tool_call_id=tool_call_id,
                openai_function_name=action.tool_name,
            )
        return Message(
            sender=self.role_type,
            recipient=RoleType.USER,
            content=action.content or "The task could not be completed with the available evidence.",
        )


def _tool_schema(name: str, tool: Any) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for parameter in inspect.signature(tool).parameters.values():
        if parameter.name in {"self", "kwargs"} or parameter.kind in {
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        }:
            continue
        properties[parameter.name] = {"type": _annotation_type(parameter.annotation)}
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
    return {
        "name": name,
        "description": inspect.getdoc(tool) or "",
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


def _annotation_type(annotation: Any) -> str:
    text = str(annotation).lower()
    if "bool" in text:
        return "boolean"
    if "int" in text:
        return "integer"
    if "float" in text:
        return "number"
    if "list" in text or "sequence" in text:
        return "array"
    if "dict" in text or "mapping" in text:
        return "object"
    return "string"


def _user_goal(messages: list[Message]) -> str:
    return "\n".join(
        str(message.content)
        for message in messages
        if message.sender == RoleType.USER and message.recipient == RoleType.AGENT
    )


def _direct_usage_metrics(events: list[dict[str, Any]], started_at: float) -> dict[str, Any]:
    cloud = [event for event in events if event.get("executor") == "cloud"]
    local = [event for event in events if event.get("executor") == "local"]
    result: dict[str, Any] = {"elapsed_ms": int((time.perf_counter() - started_at) * 1000)}
    for name, items in (("cloud", cloud), ("local", local)):
        result[f"{name}_calls"] = len(items)
        result[f"{name}_input_tokens"] = sum(int(item.get("input_tokens", 0)) for item in items)
        result[f"{name}_output_tokens"] = sum(int(item.get("output_tokens", 0)) for item in items)
        result[f"{name}_total_tokens"] = result[f"{name}_input_tokens"] + result[f"{name}_output_tokens"]
        result[f"{name}_latency_ms"] = sum(int(item.get("latency_ms", 0)) for item in items)
    result["transmitted_to_cloud_bytes"] = sum(int(item.get("request_bytes", 0)) for item in cloud)
    result["received_from_cloud_bytes"] = sum(int(item.get("response_bytes", 0)) for item in cloud)
    result["communication_latency_ms"] = result["cloud_latency_ms"]
    return result
