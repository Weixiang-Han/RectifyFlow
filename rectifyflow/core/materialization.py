from __future__ import annotations

from typing import Any


class MaterializationError(ValueError):
    pass


def json_path(value: Any, path: str) -> Any:
    if path in {"", "$"}:
        return value
    if not path.startswith("$."):
        raise MaterializationError(f"unsupported JSON path: {path}")
    current = value
    for part in path[2:].split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise MaterializationError(f"path not found: {path}")
    return current


def materialize(value: Any, bindings: dict[str, Any], initial_state: Any = None) -> Any:
    if isinstance(value, list):
        return [materialize(item, bindings, initial_state) for item in value]
    if not isinstance(value, dict):
        return value
    if "$from" in value:
        source = str(value["$from"])
        if source not in bindings:
            raise MaterializationError(f"missing binding: {source}")
        return json_path(bindings[source], str(value.get("path") or "$"))
    if "$initial" in value:
        return json_path(initial_state, str(value["$initial"]))
    if "$calc" in value:
        return _calculate(value["$calc"], bindings, initial_state)
    return {key: materialize(item, bindings, initial_state) for key, item in value.items()}


def _calculate(spec: Any, bindings: dict[str, Any], initial_state: Any) -> Any:
    if not isinstance(spec, dict):
        raise MaterializationError("$calc must be an object")
    op = str(spec.get("op") or "").lower()
    args = [materialize(item, bindings, initial_state) for item in spec.get("args", [])]
    if op == "if" and len(args) == 3:
        return args[1] if args[0] else args[2]
    if len(args) != 2:
        raise MaterializationError(f"operator {op} requires two arguments")
    left, right = args
    operators = {
        "add": lambda: left + right,
        "sub": lambda: left - right,
        "mul": lambda: left * right,
        "div": lambda: left / right,
        "gt": lambda: left > right,
        "gte": lambda: left >= right,
        "lt": lambda: left < right,
        "lte": lambda: left <= right,
        "eq": lambda: left == right,
        "ne": lambda: left != right,
    }
    if op not in operators:
        raise MaterializationError(f"unsupported calculation operator: {op}")
    return operators[op]()


def criterion_is_satisfied(criterion: Any, bindings: dict[str, Any], initial_state: Any = None) -> bool:
    if criterion is None:
        return True
    result = materialize(criterion, bindings, initial_state)
    if not isinstance(result, bool):
        raise MaterializationError("criterion did not materialize to boolean")
    return result
