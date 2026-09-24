from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any


CLASS_DOC_FILE = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}
TOOL_ALIASES = {
    "add_stock_to_watchlist": "add_to_watchlist",
    "authenticate": "authenticate_travel",
    "view_messages_received": "view_messages_sent",
}
GORILLA_TYPES = {
    "integer": "integer", "int": "integer", "number": "number", "float": "number",
    "double": "number", "string": "string", "String": "string", "char": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
    "tuple": "array", "Array": "array", "ArrayList": "array", "Queue": "array",
    "Stack": "array", "dict": "object", "object": "object", "HashMap": "object",
    "Hashtable": "object", "byte": "integer", "short": "integer", "long": "integer",
    "Bigint": "integer", "Any": "string", "any": "string",
}


class BFCLEnvironment:
    """Small BFCL full-task wrapper around the benchmark's official executor/checker."""

    def __init__(self, data_root: Path, task: dict[str, Any]) -> None:
        self.root = data_root.resolve()
        self.task = dict(task)
        self.entry_id = str(task["id"])
        self.filename = str(task["file"])
        self.category = str(task.get("category") or re.sub(r"^BFCL_v\d+_|\.json$", "", self.filename))
        self.index = int(task.get("index", 0))
        self.entry = self._load_jsonl_entry(self.root / self.filename, self.entry_id)
        self.answer = self._load_jsonl_entry(self.root / "possible_answer" / self.filename, self.entry_id)
        self.raw_ground_truth = list(self.answer.get("ground_truth") or [])
        self.tools = self._load_task_tools()
        self.tool_schemas = [official_openai_tool_schema(doc) for doc in self.tools.values()]
        self.goal = self._full_task_goal()
        self.initial_context = copy.deepcopy(self.entry.get("initial_config") or {})

    @staticmethod
    def _load_jsonl_entry(path: Path, entry_id: str) -> dict[str, Any]:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    value = json.loads(line)
                    if str(value.get("id") or "") == entry_id:
                        return value
        raise ValueError(f"BFCL entry {entry_id!r} is absent from {path}")

    def _load_task_tools(self) -> dict[str, dict[str, Any]]:
        docs: dict[str, dict[str, Any]] = {}
        for filename in CLASS_DOC_FILE.values():
            path = self.root / "multi_turn_func_doc" / filename
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        doc = json.loads(line)
                        docs[str(doc.get("name") or "")] = doc
        selected: list[str] = []
        for raw in self.entry.get("path") or []:
            name = canonical_tool_name(str(raw).rsplit(".", 1)[-1])
            if name in docs and name not in selected:
                selected.append(name)
        if not selected:
            for class_name in self.entry.get("involved_classes") or []:
                filename = CLASS_DOC_FILE.get(str(class_name))
                if not filename:
                    continue
                path = self.root / "multi_turn_func_doc" / filename
                if not path.exists():
                    continue
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            name = str(json.loads(line).get("name") or "")
                            if name in docs and name not in selected:
                                selected.append(name)
        return {name: docs[name] for name in selected}

    def _full_task_goal(self) -> str:
        lines = ["Complete all user turns below in their original order."]
        for index, turn in enumerate(self.entry.get("question") or []):
            texts = [
                str(message.get("content") or "").strip()
                for message in turn
                if isinstance(message, dict) and message.get("role") == "user" and str(message.get("content") or "").strip()
            ] if isinstance(turn, list) else []
            lines.append(f"Turn {index}: " + (" ".join(texts) if texts else "[no new user message]"))
        return "\n".join(lines)

    @property
    def flattened_ground_truth(self) -> list[str]:
        result: list[str] = []
        for turn in self.raw_ground_truth:
            if not isinstance(turn, list):
                continue
            for item in turn:
                if isinstance(item, str):
                    result.append(item)
                elif isinstance(item, list):
                    result.extend(str(call) for call in item if isinstance(call, str))
        return result

    def execute(self, tool_name: str, arguments: dict[str, Any], model_name: str) -> tuple[str, bool]:
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

        call = action_to_call_string(canonical_tool_name(tool_name), arguments)
        observations, _ = execute_multi_turn_func_call(
            func_call_list=[call],
            initial_config=copy.deepcopy(self.entry.get("initial_config") or {}),
            involved_classes=list(self.entry.get("involved_classes") or []),
            model_name=model_name,
            test_entry_id=self.entry_id,
            long_context="long_context" in self.category,
            is_evaL_run=False,
        )
        observation = str(observations[0]) if observations else ""
        return observation, bool(observations) and not is_execution_failure(observation)

    def score(self, calls: list[str], model_name: str) -> dict[str, Any]:
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

        model_results = [[calls]]
        ground_truth = [self.flattened_ground_truth]
        score_entry = copy.deepcopy(self.entry)
        score_entry["question"] = [[{"role": "user", "content": self.goal}]]
        if score_entry.get("missed_function"):
            score_entry["original_missed_function"] = score_entry["missed_function"]
        score_entry["missed_function"] = {}
        try:
            result = multi_turn_checker(model_results, ground_truth, score_entry, self.category, model_name)
            return {"valid": bool(result.get("valid")), "detail": result}
        except Exception as exc:
            return {
                "valid": False,
                "detail": {"error_type": "multi_turn:checker_exception", "error_message": f"{type(exc).__name__}: {exc}"},
            }


def canonical_tool_name(name: str) -> str:
    value = str(name or "").strip()
    return TOOL_ALIASES.get(value, value)


def action_to_call_string(name: str, arguments: dict[str, Any]) -> str:
    body = ",".join(f"{key}={repr(value)}" for key, value in sorted(arguments.items()))
    return f"{name}({body})"


def is_execution_failure(observation: str) -> bool:
    text = str(observation or "").strip()
    if not text:
        return False
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        return any(str(key).strip().lower() == "error" for key in value)
    return text.lower().startswith("error")


def official_openai_tool_schema(doc: dict[str, Any]) -> dict[str, Any]:
    function = copy.deepcopy(doc)
    function["name"] = re.sub(r"\.", "_", str(function.get("name") or ""))
    parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
    parameters["type"] = "object"
    parameters["properties"] = {
        str(key): _cast_schema(value if isinstance(value, dict) else {})
        for key, value in (parameters.get("properties") or {}).items()
    }
    function["parameters"] = parameters
    return {"type": "function", "function": function}


def _cast_schema(schema: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(schema)
    raw_type = str(result.get("type", "string"))
    result["type"] = GORILLA_TYPES.get(raw_type, "string")
    if raw_type == "float":
        result["format"] = "float"
        result["description"] = (str(result.get("description") or "") + " This is a float type value.").strip()
    if isinstance(result.get("properties"), dict):
        result["properties"] = {str(key): _cast_schema(value) for key, value in result["properties"].items()}
    if isinstance(result.get("items"), dict):
        result["items"] = _cast_schema(result["items"])
    return result
