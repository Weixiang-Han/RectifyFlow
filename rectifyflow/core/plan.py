from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

from .dependency import DependencyError, topological_order


EDGE_KINDS = {"data", "state", "control"}
BOOLEAN_CALC_OPS = {"gt", "gte", "lt", "lte", "eq", "ne"}


def _reference_ids(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        if isinstance(value.get("$from"), str):
            result.add(value["$from"])
        for item in value.values():
            result.update(_reference_ids(item))
    elif isinstance(value, list):
        for item in value:
            result.update(_reference_ids(item))
    return result


def _criterion_is_structured(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return True
    if not isinstance(value, dict) or set(value) != {"$calc"}:
        return False
    spec = value.get("$calc")
    return (
        isinstance(spec, dict)
        and str(spec.get("op") or "").lower() in BOOLEAN_CALC_OPS
        and isinstance(spec.get("args"), list)
        and len(spec["args"]) == 2
    )


@dataclass(frozen=True)
class DependencyEdge:
    source: str
    target: str
    kind: str
    output_path: str | None = None
    target_argument: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DependencyEdge":
        edge = cls(
            source=str(value.get("source") or "").strip(),
            target=str(value.get("target") or "").strip(),
            kind=str(value.get("kind") or "").strip().lower(),
            output_path=str(value["output_path"]) if value.get("output_path") is not None else None,
            target_argument=str(value["target_argument"]) if value.get("target_argument") is not None else None,
        )
        if not edge.source or not edge.target:
            raise DependencyError("dependency edge requires source and target")
        if edge.kind not in EDGE_KINDS:
            raise DependencyError(f"unsupported dependency kind: {edge.kind}")
        return edge

    def to_dict(self) -> dict[str, Any]:
        result = {"source": self.source, "target": self.target, "kind": self.kind}
        if self.output_path is not None:
            result["output_path"] = self.output_path
        if self.target_argument is not None:
            result["target_argument"] = self.target_argument
        return result


@dataclass
class PlanNode:
    id: str
    objective: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    argument_grounding: dict[str, Any] = field(default_factory=dict)
    criterion: Any = None
    depends_on: list[str] = field(default_factory=list)
    rectification_kind: str = "plan"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PlanNode":
        node = cls(
            id=str(value.get("id") or "").strip(),
            objective=str(value.get("objective") or "").strip(),
            tool_name=str(value.get("tool_name") or "").strip(),
            arguments=copy.deepcopy(value.get("arguments") or {}),
            argument_grounding=copy.deepcopy(value.get("argument_grounding") or {}),
            criterion=copy.deepcopy(value.get("criterion")),
            depends_on=[str(item) for item in value.get("depends_on", [])],
            rectification_kind=str(value.get("rectification_kind") or "plan"),
        )
        if not node.id or not node.objective or not node.tool_name:
            raise ValueError("plan node requires id, objective, and tool_name")
        if not isinstance(node.arguments, dict) or not isinstance(node.argument_grounding, dict):
            raise ValueError(f"node {node.id} arguments and argument_grounding must be objects")
        return node

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "objective": self.objective,
            "tool_name": self.tool_name,
            "arguments": copy.deepcopy(self.arguments),
            "argument_grounding": copy.deepcopy(self.argument_grounding),
            "criterion": copy.deepcopy(self.criterion),
            "depends_on": list(self.depends_on),
            "rectification_kind": self.rectification_kind,
        }


@dataclass
class DualViewPlan:
    plan_id: str
    revision: int
    nodes: list[PlanNode]
    edges: list[DependencyEdge]
    execution_order: list[str]
    completion_contract: dict[str, Any]

    @classmethod
    def from_payload(cls, payload: dict[str, Any], plan_id: str = "rectifyflow-plan-1", revision: int = 1) -> "DualViewPlan":
        execution = payload.get("execution_plan")
        dependency = payload.get("dependency_view")
        if not isinstance(execution, dict) or not isinstance(dependency, dict):
            raise ValueError("payload requires execution_plan and dependency_view")
        nodes = [PlanNode.from_dict(item) for item in execution.get("nodes", []) if isinstance(item, dict)]
        edges = [DependencyEdge.from_dict(item) for item in dependency.get("edges", []) if isinstance(item, dict)]
        order = [str(item) for item in execution.get("execution_order", [])]
        plan = cls(
            plan_id=plan_id,
            revision=revision,
            nodes=nodes,
            edges=edges,
            execution_order=order,
            completion_contract=copy.deepcopy(execution.get("completion_contract") or {}),
        )
        plan.validate()
        return plan

    @property
    def node_map(self) -> dict[str, PlanNode]:
        return {node.id: node for node in self.nodes}

    def validate(self, available_tools: set[str] | Mapping[str, Any] | None = None) -> None:
        ids = [node.id for node in self.nodes]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("plan requires unique non-empty node ids")
        if available_tools is not None:
            tool_names = set(available_tools)
            unknown = sorted({node.tool_name for node in self.nodes} - tool_names)
            if unknown:
                raise ValueError("unknown tools: " + ",".join(unknown))
            if isinstance(available_tools, Mapping):
                for node in self.nodes:
                    contract = available_tools.get(node.tool_name)
                    if not isinstance(contract, Mapping):
                        continue
                    allowed = set(contract.get("properties") or [])
                    required = set(contract.get("required") or [])
                    extra = set(node.arguments) - allowed
                    missing_required = required - set(node.arguments)
                    if extra:
                        raise ValueError(f"node {node.id} has unknown tool arguments: {sorted(extra)}")
                    if missing_required:
                        raise ValueError(f"node {node.id} lacks required arguments: {sorted(missing_required)}")
        canonical = topological_order(ids, self.edges)
        if set(self.execution_order) != set(ids) or len(self.execution_order) != len(ids):
            raise ValueError("execution_order must contain every node exactly once")
        positions = {node_id: index for index, node_id in enumerate(self.execution_order)}
        for edge in self.edges:
            if positions[edge.source] >= positions[edge.target]:
                raise ValueError(f"execution_order violates dependency {edge.source}->{edge.target}")
        for node in self.nodes:
            if not _criterion_is_structured(node.criterion):
                raise ValueError(
                    f"node {node.id} criterion must be null, boolean, or a boolean $calc comparison"
                )
            missing = set(node.depends_on) - set(ids)
            if missing:
                raise ValueError(f"node {node.id} has unknown dependencies: {sorted(missing)}")
            incoming = {edge.source for edge in self.edges if edge.target == node.id}
            undeclared = set(node.depends_on) - incoming
            if undeclared:
                raise ValueError(f"node {node.id} depends_on lacks dependency edges: {sorted(undeclared)}")
            referenced = _reference_ids(node.arguments) | _reference_ids(node.criterion)
            data_sources = {
                edge.source for edge in self.edges
                if edge.target == node.id and edge.kind in {"data", "control"}
            }
            missing_reference_edges = referenced - data_sources
            if missing_reference_edges:
                raise ValueError(
                    f"node {node.id} references lack dependency edges: {sorted(missing_reference_edges)}"
                )
            ungrounded = set(node.arguments) - set(node.argument_grounding)
            if ungrounded:
                raise ValueError(f"node {node.id} has ungrounded arguments: {sorted(ungrounded)}")
        if set(canonical) != set(self.execution_order):
            raise ValueError("invalid topological execution order")
        required = self.completion_contract.get("task_complete_requires", [])
        required_ids = {
            str(item.get("step_id") or item.get("id") or "") if isinstance(item, dict) else str(item)
            for item in required
        }
        unknown_required = required_ids - set(ids)
        if not required_ids or unknown_required:
            raise ValueError(f"completion contract has invalid node ids: {sorted(unknown_required)}")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": "rectifyflow_plan_v1",
            "plan_id": self.plan_id,
            "revision": self.revision,
            "execution_plan": {
                "nodes": [node.to_dict() for node in self.nodes],
                "execution_order": list(self.execution_order),
                "completion_contract": copy.deepcopy(self.completion_contract),
            },
            "dependency_view": {"edges": [edge.to_dict() for edge in self.edges]},
        }
