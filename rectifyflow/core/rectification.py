from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping

from .dependency import backward_paths, forward_closure, topological_order
from .plan import DependencyEdge, DualViewPlan, PlanNode


class PatchRejected(ValueError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(code + (f": {detail}" if detail else ""))


@dataclass
class PatchResult:
    plan: DualViewPlan
    diagnosis: dict[str, Any]
    resume: dict[str, Any]
    affected_nodes: set[str]
    modified_nodes: set[str]


def reference_ids(value: Any) -> set[str]:
    result: set[str] = set()
    if isinstance(value, dict):
        if isinstance(value.get("$from"), str):
            result.add(value["$from"])
        for item in value.values():
            result.update(reference_ids(item))
    elif isinstance(value, list):
        for item in value:
            result.update(reference_ids(item))
    return result


def rewrite_references(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {
            key: mapping.get(item, item) if key == "$from" and isinstance(item, str) else rewrite_references(item, mapping)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rewrite_references(item, mapping) for item in value]
    return copy.deepcopy(value)


def inferred_edges(nodes: list[PlanNode]) -> list[DependencyEdge]:
    result: dict[tuple[str, str, str, str | None], DependencyEdge] = {}
    ids = {node.id for node in nodes}
    for node in nodes:
        for source in node.depends_on:
            if source in ids:
                edge = DependencyEdge(source, node.id, "control")
                result[(edge.source, edge.target, edge.kind, None)] = edge
        for argument, value in node.arguments.items():
            for source in reference_ids(value):
                if source in ids:
                    path = value.get("path") if isinstance(value, dict) and value.get("$from") == source else None
                    edge = DependencyEdge(source, node.id, "data", path, str(argument))
                    result[(edge.source, edge.target, edge.kind, edge.target_argument)] = edge
        for source in reference_ids(node.criterion):
            if source in ids:
                edge = DependencyEdge(source, node.id, "control")
                result[(edge.source, edge.target, edge.kind, None)] = edge
    return list(result.values())


def _validate_references(plan: DualViewPlan, bindings: dict[str, Any]) -> None:
    ids = set(plan.node_map)
    positions = {node_id: index for index, node_id in enumerate(plan.execution_order)}
    for node in plan.nodes:
        refs = reference_ids(node.arguments) | reference_ids(node.criterion)
        for source in refs:
            if source in bindings:
                continue
            if source not in ids:
                raise PatchRejected("dangling_reference", f"{node.id} references {source}")
            if positions[source] >= positions[node.id]:
                raise PatchRejected("forward_reference", f"{node.id} references {source}")


def _diagnosis_scope(plan: DualViewPlan, diagnosis: dict[str, Any], interrupted_node: str) -> tuple[set[str], str]:
    if str(diagnosis.get("interrupted_node") or "") != interrupted_node:
        raise PatchRejected("wrong_interrupted_node", interrupted_node)
    source = diagnosis.get("deviation_source")
    if not isinstance(source, dict):
        raise PatchRejected("missing_deviation_source")
    kind = str(source.get("kind") or "")
    source_id = str(source.get("node_id") or "")
    ids = list(plan.node_map)
    if kind == "existing":
        if source_id not in plan.node_map:
            raise PatchRejected("unknown_deviation_source", source_id)
        if not backward_paths(source_id, interrupted_node, ids, plan.edges):
            raise PatchRejected("source_does_not_reach_interruption", source_id)
        affected = forward_closure(source_id, ids, plan.edges)
    elif kind == "missing":
        source_id = ""
        affected = forward_closure(interrupted_node, ids, plan.edges)
    else:
        raise PatchRejected("invalid_deviation_source_kind", kind)
    claimed = {str(item) for item in diagnosis.get("affected_nodes", [])}
    if claimed != affected:
        raise PatchRejected("affected_scope_mismatch", f"expected={sorted(affected)} claimed={sorted(claimed)}")
    selected = {str(item) for item in diagnosis.get("selected_nodes", [])}
    if not selected or not selected.issubset(affected):
        raise PatchRejected("selected_scope_invalid", str(sorted(selected)))
    return affected, source_id


def apply_patch(
    plan: DualViewPlan,
    payload: dict[str, Any],
    interrupted_node: str,
    bindings: dict[str, Any],
    completed_ids: set[str],
    available_tools: set[str] | Mapping[str, Any],
    max_segment_actions: int | None = None,
) -> PatchResult:
    if payload.get("schema_version") != "rectifyflow_plan_v1" or payload.get("mode") != "patch":
        raise PatchRejected("invalid_patch_envelope")
    if payload.get("base_plan_id") != plan.plan_id or int(payload.get("base_plan_revision", -1)) != plan.revision:
        raise PatchRejected("stale_plan_revision")
    diagnosis = payload.get("diagnosis")
    if not isinstance(diagnosis, dict):
        raise PatchRejected("missing_diagnosis")
    affected, _ = _diagnosis_scope(plan, diagnosis, interrupted_node)
    ops = payload.get("ops")
    if not isinstance(ops, list) or not ops:
        raise PatchRejected("empty_patch_ops")

    nodes = [copy.deepcopy(node) for node in plan.nodes]
    edges = [copy.deepcopy(edge) for edge in plan.edges]
    aliases: dict[str, str] = {}
    modified: set[str] = set()
    inserted: set[str] = set()
    earliest = len(nodes)
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in {"replace", "delete"}:
            raise PatchRejected("unsupported_patch_op")
        step_id = str(op.get("step_id") or "")
        index = next((i for i, node in enumerate(nodes) if node.id == step_id), -1)
        if index < 0:
            raise PatchRejected("unknown_patch_target", step_id)
        if step_id in completed_ids:
            raise PatchRejected("cannot_modify_completed_node", step_id)
        if step_id not in affected:
            raise PatchRejected("patch_outside_affected_scope", step_id)
        modified.add(step_id)
        earliest = min(earliest, index)
        if op["op"] == "delete":
            del nodes[index]
            edges = [edge for edge in edges if edge.source != step_id and edge.target != step_id]
            continue
        raw_actions = op.get("actions")
        replacements = [PlanNode.from_dict(item) for item in raw_actions or [] if isinstance(item, dict)]
        if not replacements:
            raise PatchRejected("empty_replacement", step_id)
        if max_segment_actions is not None and max_segment_actions > 0 and len(replacements) > max_segment_actions:
            raise PatchRejected("replacement_segment_too_large", f"{len(replacements)}>{max_segment_actions}")
        replacement_ids = {node.id for node in replacements}
        if replacement_ids & ({node.id for node in nodes} - {step_id}):
            raise PatchRejected("duplicate_replacement_id")
        result_id = str(op.get("result_action_id") or replacements[-1].id)
        if result_id not in replacement_ids:
            raise PatchRejected("result_action_not_in_replacement", result_id)
        aliases[step_id] = result_id
        inserted.update(replacement_ids)
        nodes[index : index + 1] = replacements
        rewired: list[DependencyEdge] = []
        for edge in edges:
            if edge.target == step_id:
                continue
            rewired.append(
                DependencyEdge(
                    source=result_id if edge.source == step_id else edge.source,
                    target=edge.target,
                    kind=edge.kind,
                    output_path=edge.output_path,
                    target_argument=edge.target_argument,
                )
            )
        edges = rewired

    for node in nodes:
        node.arguments = rewrite_references(node.arguments, aliases)
        node.criterion = rewrite_references(node.criterion, aliases)
        node.depends_on = [aliases.get(item, item) for item in node.depends_on]

    edge_ops = payload.get("edge_ops", [])
    if not isinstance(edge_ops, list):
        raise PatchRejected("edge_ops_not_list")
    for edge_op in edge_ops:
        if not isinstance(edge_op, dict) or edge_op.get("op") not in {"add", "delete"}:
            raise PatchRejected("unsupported_edge_op")
        edge = DependencyEdge.from_dict(edge_op)
        if edge_op["op"] == "delete":
            edges = [item for item in edges if item != edge]
        elif edge not in edges:
            edges.append(edge)
    for edge in inferred_edges(nodes):
        if edge not in edges:
            edges.append(edge)

    selected = {str(item) for item in diagnosis.get("selected_nodes", [])}
    if modified != selected:
        raise PatchRejected(
            "selected_nodes_mismatch",
            f"declared={sorted(selected)} modified={sorted(modified)}",
        )

    node_ids = [node.id for node in nodes]
    order = topological_order(node_ids, edges)
    completion = copy.deepcopy(payload.get("completion_contract") or plan.completion_contract)
    completion = rewrite_references(completion, aliases)
    revised = DualViewPlan(
        plan_id=plan.plan_id,
        revision=plan.revision + 1,
        nodes=nodes,
        edges=edges,
        execution_order=order,
        completion_contract=completion,
    )
    _validate_references(revised, bindings)
    try:
        revised.validate(available_tools)
    except ValueError as exc:
        raise PatchRejected("invalid_revised_plan", str(exc)) from exc

    resume = payload.get("resume")
    if not isinstance(resume, dict):
        raise PatchRejected("missing_resume_instruction")
    expected_preserved = sorted(completed_ids & set(revised.node_map))
    claimed_preserved = sorted(str(item) for item in resume.get("preserve_result_ids", []))
    if claimed_preserved != expected_preserved:
        raise PatchRejected("preserved_results_mismatch", f"expected={expected_preserved}")
    start = str(resume.get("start_step_id") or "")
    if start not in revised.node_map or start in completed_ids:
        raise PatchRejected("invalid_resume_start", start)
    reexecute = {str(item) for item in resume.get("reexecute_step_ids", [])}
    if start not in reexecute or not reexecute.issubset(set(revised.node_map) - completed_ids):
        raise PatchRejected("invalid_reexecute_set")
    if not (modified | inserted).intersection(reexecute):
        raise PatchRejected("resume_omits_modified_nodes")
    return PatchResult(revised, copy.deepcopy(diagnosis), copy.deepcopy(resume), affected, modified | inserted)
