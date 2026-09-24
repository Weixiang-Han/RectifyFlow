from __future__ import annotations

import json
from typing import Any

from .plan import DualViewPlan


POLICY = """You are the cloud planner in RectifyFlow. Return JSON only.
Use only visible tools and exact schema argument names. Never invent identifiers, values, dates, paths, state, or tool outputs.
Represent data, state, and control dependencies explicitly. The execution order must be a topological ordering of the dependency view.
Each node requires a semantic objective, selected tool, argument-grounding specification, execution criterion, and depends_on list.
Use {"$from":"node_id","path":"$.field"} for future outputs and $calc for supported arithmetic. A missing criterion input is an interruption, not false.
criterion is evaluated before its node executes. It must be null, a JSON boolean, or a boolean comparison encoded as {"$calc":{"op":"gt|gte|lt|lte|eq|ne","args":[...]}}. Never put natural-language success expectations in criterion.
Post-call success expectations belong in objective or completion_contract and are determined from executor feedback, not pre-execution criterion.
The completion contract must identify the node or nodes whose success completes the entire user task."""


RECTIFICATION_POLICY = """Perform dependency-aware plan rectification, not full replanning.
1. Start at the interrupted node and trace predecessor paths in the supplied dependency graph.
2. Select the earliest deviation source directly supported by bindings, execution history, interruption evidence, or tool contracts.
3. A missing prerequisite may be introduced as a new predecessor, but unsupported facts must never be guessed.
4. Compute the complete forward closure of the deviation source and return it exactly as affected_nodes.
5. Select only nodes that require changes. Do not optimize for the fewest actions; include every grounded prerequisite, state transition, recovery action, and target retry needed for a valid continuation.
6. Add state-recovery or rollback actions only for side effects recorded in execution_history.
7. Update output references, grounding, criteria, and dependency edges consistently.
8. Preserve successful valid nodes, their bindings, and unaffected suffix nodes. Never rewrite the accepted prefix.
9. result_action_id names the replacement producer whose output inherits outgoing dependencies from the replaced node.
10. Return a resume instruction that preserves all successful unaffected results and re-executes every modified affected node needed for continuation."""


def bootstrap_prompt(goal: str, tools: list[dict[str, Any]], initial_context: Any, max_actions: int) -> str:
    schema = {
        "schema_version": "rectifyflow_plan_v1",
        "mode": "act",
        "execution_plan": {
            "nodes": [{
                "id": "p1",
                "objective": "semantic objective",
                "tool_name": "visible tool",
                "arguments": {"argument": "literal|$from|$calc"},
                "argument_grounding": {"argument": {"source": "user|initial|tool_result|derived|state"}},
                "criterion": None,
                "depends_on": [],
            }],
            "execution_order": ["p1"],
            "completion_contract": {"task_complete_requires": ["final_node_id"]},
        },
        "dependency_view": {
            "edges": [{
                "source": "p1", "target": "p2", "kind": "data|state|control",
                "output_path": "$.field", "target_argument": "argument",
            }]
        },
    }
    context = {
        "goal": goal,
        "initial_context": initial_context,
        "available_tools": tools,
        "max_actions": max_actions,
    }
    return POLICY + "\nReturn this schema:\n" + _compact(schema) + "\nContext:\n" + _compact(context)


def rectification_prompt(
    goal: str,
    plan: DualViewPlan,
    bindings: dict[str, Any],
    execution_history: list[dict[str, Any]],
    interruption: dict[str, Any],
    tools: list[dict[str, Any]],
    rejection: dict[str, Any] | None = None,
) -> str:
    schema = {
        "schema_version": "rectifyflow_plan_v1",
        "mode": "patch",
        "base_plan_id": plan.plan_id,
        "base_plan_revision": plan.revision,
        "diagnosis": {
            "interrupted_node": interruption.get("node_id"),
            "deviation_source": {"kind": "existing|missing", "node_id": "p1|null", "evidence_refs": ["failure_1"]},
            "backward_path": ["p1", "p2"],
            "affected_nodes": ["p1", "p2"],
            "selected_nodes": ["p1"],
            "preserved_nodes": ["p0"],
        },
        "ops": [{
            "op": "replace|delete",
            "step_id": "existing_node_id",
            "result_action_id": "replacement_output_node",
            "actions": [{
                "id": "replacement_id", "objective": "...", "tool_name": "...",
                "arguments": {}, "argument_grounding": {}, "criterion": None,
                "depends_on": [], "rectification_kind": "plan|state_recovery",
            }],
        }],
        "edge_ops": [{"op": "add|delete", "source": "p1", "target": "p2", "kind": "data|state|control"}],
        "resume": {
            "start_step_id": "replacement_id",
            "preserve_result_ids": ["successful_node_id"],
            "reexecute_step_ids": ["replacement_id"],
        },
    }
    context = {
        "goal": goal,
        "current_dual_view_plan": plan.to_payload(),
        "bindings": bindings,
        "execution_history": execution_history,
        "interruption": interruption,
        "available_tools": tools,
        "previous_patch_rejection": rejection or {},
    }
    return POLICY + "\n" + RECTIFICATION_POLICY + "\nReturn this schema:\n" + _compact(schema) + "\nRevision context chi:\n" + _compact(context)


def local_repair_prompt(
    goal: str,
    node: dict[str, Any],
    tool_schema: dict[str, Any],
    arguments: dict[str, Any],
    failure: str,
    prior_attempts: list[dict[str, Any]],
) -> str:
    context = {
        "goal": goal,
        "node": node,
        "tool_schema": tool_schema,
        "failed_arguments": arguments,
        "executor_failure": failure,
        "prior_local_attempts": prior_attempts,
    }
    return (
        "You are the edge local recovery model. Return JSON only. Repair only formatting, type, enum, or computation errors "
        "that are directly supported by the goal, node grounding, tool schema, and executor failure. Do not add tools, guess values, "
        "or change user-provided facts. If the failure reveals a missing or incorrect plan node or state prerequisite, return plan_defect.\n"
        "Schema: {\"decision\":\"repair|plan_defect|cannot_repair\",\"arguments\":{},\"reason\":\"brief evidence\"}\nContext:\n"
        + _compact(context)
    )


def final_response_prompt(goal: str, bindings: dict[str, Any], history: list[dict[str, Any]]) -> str:
    return (
        "Return JSON only as {\"final_response\":\"...\"}. Answer the user using only successful tool evidence.\n"
        + _compact({"goal": goal, "bindings": bindings, "execution_history": history})
    )


def direct_action_prompt(goal: str, tools: list[dict[str, Any]], history: list[dict[str, Any]]) -> str:
    schema = {"action": "tool|respond", "tool_name": "visible tool", "arguments": {}, "content": "final answer"}
    return (
        "Return JSON only. Choose exactly one next tool action, or respond only when the task is complete. "
        "Use exact visible tool and argument names and do not invent values.\nSchema:\n"
        + _compact(schema)
        + "\nContext:\n"
        + _compact({"goal": goal, "available_tools": tools, "history": history})
    )


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
