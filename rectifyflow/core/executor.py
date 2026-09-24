from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from ..clients import ChatClient
from .materialization import MaterializationError, criterion_is_satisfied, materialize
from .plan import DualViewPlan, PlanNode
from .prompts import bootstrap_prompt, final_response_prompt, local_repair_prompt, rectification_prompt
from .rectification import PatchRejected, apply_patch
from .tracing import Trace


JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = JSON_OBJECT.search(cleaned)
        if not match:
            raise ValueError("model output does not contain a JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("model output must be a JSON object")
    return value


def parse_observation(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


@dataclass
class RuntimeAction:
    action: str
    node_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] | None = None
    content: str = ""

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"action": self.action}
        if self.node_id:
            result["node_id"] = self.node_id
        if self.tool_name:
            result["tool_name"] = self.tool_name
        if self.arguments is not None:
            result["arguments"] = self.arguments
        if self.content:
            result["content"] = self.content
        return result


class RectifyFlowRuntime:
    def __init__(
        self,
        *,
        goal: str,
        tools: list[dict[str, Any]],
        initial_context: Any,
        cloud_client: ChatClient,
        local_client: ChatClient,
        config: dict[str, Any],
        case_id: str,
    ) -> None:
        self.goal = goal
        self.tools = tools
        self.initial_context = initial_context
        self.cloud_client = cloud_client
        self.local_client = local_client
        self.config = config
        self.trace = Trace(case_id)
        self.plan: DualViewPlan | None = None
        self.bindings: dict[str, Any] = {}
        self.completed: set[str] = set()
        self.skipped: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self.failure_attempts: dict[str, list[dict[str, Any]]] = {}
        self.pending_action: RuntimeAction | None = None
        self.patch_rounds = 0
        self.done = False
        self.available_tool_names = {str(item.get("name") or item.get("function", {}).get("name") or "") for item in tools}
        self.tool_map = {
            str(item.get("name") or item.get("function", {}).get("name") or ""): item
            for item in tools
        }
        self.tool_contracts = {
            name: {
                "properties": set(_tool_parameters(schema).get("properties", {})),
                "required": set(_tool_parameters(schema).get("required", [])),
            }
            for name, schema in self.tool_map.items()
        }

    def next_action(self) -> RuntimeAction:
        if self.done:
            return RuntimeAction("respond", content="")
        if self.plan is None:
            self._bootstrap()
        if self.pending_action is not None:
            action, self.pending_action = self.pending_action, None
            return action
        assert self.plan is not None
        while True:
            node = next(
                (
                    self.plan.node_map[node_id]
                    for node_id in self.plan.execution_order
                    if node_id not in self.completed and node_id not in self.skipped
                ),
                None,
            )
            if node is None:
                if not self._task_complete():
                    raise RuntimeError("plan exhausted before completion contract was satisfied")
                return self._final_response()
            unmet = set(node.depends_on) - self.completed - self.skipped
            if unmet:
                raise RuntimeError(f"node {node.id} has unmet dependencies: {sorted(unmet)}")
            try:
                if not criterion_is_satisfied(node.criterion, self.bindings, self.initial_context):
                    if node.id in self._required_completion_ids():
                        self._rectify(
                            node,
                            "required_node_criterion_false: the completion contract requires this node, "
                            "but its planned pre-execution criterion evaluated false",
                        )
                        continue
                    self.skipped.add(node.id)
                    self.trace.emit("node_skipped", node_id=node.id, criterion=node.criterion)
                    continue
                arguments = materialize(node.arguments, self.bindings, self.initial_context)
            except MaterializationError as exc:
                self._rectify(node, f"materialization_error: {exc}")
                continue
            action = RuntimeAction("tool", node.id, node.tool_name, arguments)
            self.trace.emit("action_ready", node_id=node.id, tool_name=node.tool_name, arguments=arguments)
            return action

    def observe(self, action: RuntimeAction, *, success: bool | None, observation: Any) -> None:
        if action.action != "tool" or not action.node_id:
            return
        event = {
            "node_id": action.node_id,
            "tool_name": action.tool_name,
            "arguments": copy.deepcopy(action.arguments or {}),
            "tool_call_success": success,
            "observation": observation,
        }
        self.history.append(event)
        self.trace.emit("tool_result", **event)
        if success is True:
            self.bindings[action.node_id] = parse_observation(observation)
            self.completed.add(action.node_id)
            self.failure_attempts.pop(action.node_id, None)
            return
        if success is None:
            self.trace.emit("unknown_tool_status", node_id=action.node_id)
            return
        assert self.plan is not None
        node = self.plan.node_map[action.node_id]
        attempts = self.failure_attempts.setdefault(node.id, [])
        attempts.append(event)
        repair_budget = int(self.config.get("local_repair_attempts", 2))
        if len(attempts) <= repair_budget and self._try_local_repair(node, action.arguments or {}, str(observation), attempts):
            return
        self._rectify(node, str(observation))

    def _bootstrap(self) -> None:
        max_actions = int(self.config.get("max_plan_actions", 32))
        prompt = bootstrap_prompt(self.goal, self.tools, self.initial_context, max_actions)
        rejection = ""
        for attempt in range(int(self.config.get("planner_format_attempts", 2)) + 1):
            content = prompt + ("\nPrevious output rejection: " + rejection if rejection else "")
            completion = self._cloud_complete(content, int(self.config.get("cloud_plan_max_tokens", 4200)))
            self.trace.emit("cloud_bootstrap", attempt=attempt, raw=completion.text)
            try:
                payload = parse_json_object(completion.text)
                if payload.get("schema_version") != "rectifyflow_plan_v1" or payload.get("mode") != "act":
                    raise ValueError("invalid bootstrap envelope")
                self.plan = DualViewPlan.from_payload(payload)
                self.plan.validate(self.tool_contracts)
                self.trace.emit(
                    "plan_installed", plan_revision=self.plan.revision,
                    P_l=list(self.plan.execution_order),
                    G_l=[edge.to_dict() for edge in self.plan.edges],
                    plan=self.plan.to_payload(),
                )
                return
            except Exception as exc:
                rejection = f"{type(exc).__name__}: {exc}"
                self.trace.emit("bootstrap_rejected", reason=rejection)
        raise RuntimeError("cloud failed to produce an admissible initial plan: " + rejection)

    def _try_local_repair(
        self,
        node: PlanNode,
        arguments: dict[str, Any],
        failure: str,
        attempts: list[dict[str, Any]],
    ) -> bool:
        prompt = local_repair_prompt(
            self.goal,
            node.to_dict(),
            self.tool_map.get(node.tool_name, {}),
            arguments,
            failure,
            attempts,
        )
        completion = self.local_client.complete([{"role": "user", "content": prompt}], max_tokens=int(self.config.get("local_repair_max_tokens", 500)))
        self.trace.local.add(completion)
        try:
            payload = parse_json_object(completion.text)
        except Exception as exc:
            self.trace.emit("local_repair_rejected", node_id=node.id, reason=str(exc), raw=completion.text)
            return False
        self.trace.emit("local_repair", node_id=node.id, payload=payload)
        if payload.get("decision") != "repair" or not isinstance(payload.get("arguments"), dict):
            return False
        allowed = _tool_argument_names(self.tool_map.get(node.tool_name, {}))
        if allowed and not set(payload["arguments"]).issubset(allowed):
            self.trace.emit("local_repair_rejected", node_id=node.id, reason="unknown_argument_key")
            return False
        node.arguments = copy.deepcopy(payload["arguments"])
        node.argument_grounding = {
            key: {"source": "local_repair", "evidence": failure[:500]}
            for key in node.arguments
        }
        self.pending_action = RuntimeAction("tool", node.id, node.tool_name, copy.deepcopy(node.arguments))
        return True

    def _rectify(self, node: PlanNode, failure: str) -> None:
        assert self.plan is not None
        max_rounds = int(self.config.get("max_rectification_rounds", 4))
        if self.patch_rounds >= max_rounds:
            raise RuntimeError("rectification budget exhausted")
        interruption = {
            "id": f"failure_{len(self.history)}",
            "node_id": node.id,
            "tool_name": node.tool_name,
            "failure": failure,
            "local_recovery_attempts": copy.deepcopy(self.failure_attempts.get(node.id, [])),
        }
        self.trace.emit("interruption", xi_l=copy.deepcopy(interruption), B=copy.deepcopy(self.bindings), h=copy.deepcopy(self.history))
        rejection: dict[str, Any] | None = None
        proposal_attempts = int(self.config.get("patch_admission_attempts", 2)) + 1
        for attempt in range(proposal_attempts):
            prompt = rectification_prompt(
                self.goal,
                self.plan,
                self.bindings,
                self.history,
                interruption,
                self.tools,
                rejection,
            )
            completion = self._cloud_complete(prompt, int(self.config.get("cloud_patch_max_tokens", 4200)))
            self.trace.emit("cloud_rectification", round=self.patch_rounds + 1, attempt=attempt, raw=completion.text)
            try:
                payload = parse_json_object(completion.text)
                result = apply_patch(
                    self.plan,
                    payload,
                    node.id,
                    self.bindings,
                    self.completed,
                    self.tool_contracts,
                    max_segment_actions=int(self.config.get("segment_actions", 16)),
                )
                self.plan = result.plan
                self.patch_rounds += 1
                self.pending_action = None
                self.trace.emit(
                    "patch_accepted",
                    diagnosis=result.diagnosis,
                    D_l=copy.deepcopy(result.diagnosis.get("backward_path", [])),
                    R_l=sorted(result.affected_nodes),
                    U_l=sorted(result.modified_nodes),
                    affected_nodes=sorted(result.affected_nodes),
                    modified_nodes=sorted(result.modified_nodes),
                    B=copy.deepcopy(self.bindings),
                    preserved_result_ids=copy.deepcopy(result.resume.get("preserve_result_ids", [])),
                    resume=result.resume,
                    plan_revision=self.plan.revision,
                    P_l=list(self.plan.execution_order),
                    G_l=[edge.to_dict() for edge in self.plan.edges],
                    plan=self.plan.to_payload(),
                )
                return
            except (PatchRejected, ValueError) as exc:
                rejection = {
                    "code": getattr(exc, "code", "invalid_patch"),
                    "detail": getattr(exc, "detail", str(exc)),
                }
                self.trace.emit("patch_rejected", rejection=rejection)
        raise RuntimeError("cloud failed to produce an admissible rectification: " + json.dumps(rejection))

    def _cloud_complete(self, prompt: str, max_tokens: int) -> Any:
        started = time.perf_counter()
        try:
            completion = self.cloud_client.complete(
                [{"role": "user", "content": prompt}], max_tokens=max_tokens
            )
        except Exception as exc:
            self.trace.record_cloud_failure(
                prompt,
                int((time.perf_counter() - started) * 1000),
                f"{type(exc).__name__}: {exc}",
            )
            raise
        self.trace.record_cloud(prompt, completion)
        return completion

    def _task_complete(self) -> bool:
        assert self.plan is not None
        ids = self._required_completion_ids()
        return bool(ids) and ids.issubset(self.completed)

    def _required_completion_ids(self) -> set[str]:
        assert self.plan is not None
        required = self.plan.completion_contract.get("task_complete_requires", [])
        return {
            str(item.get("step_id") or item.get("id") or "") if isinstance(item, dict) else str(item)
            for item in required
        }

    def _final_response(self) -> RuntimeAction:
        prompt = final_response_prompt(self.goal, self.bindings, self.history)
        completion = self.local_client.complete([{"role": "user", "content": prompt}], max_tokens=int(self.config.get("final_response_max_tokens", 500)))
        self.trace.local.add(completion)
        payload = parse_json_object(completion.text)
        content = str(payload.get("final_response") or "")
        self.done = True
        self.trace.emit("final_response", content=content)
        return RuntimeAction("respond", content=content)


def _tool_argument_names(schema: dict[str, Any]) -> set[str]:
    parameters = _tool_parameters(schema)
    properties = parameters.get("properties") if isinstance(parameters.get("properties"), dict) else {}
    return set(properties)


def _tool_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    if isinstance(schema.get("function"), dict):
        schema = schema["function"]
    return schema.get("parameters") if isinstance(schema.get("parameters"), dict) else {}
