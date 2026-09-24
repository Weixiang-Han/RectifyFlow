from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(dataset: str, mode: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    success_key = "valid" if dataset == "bfcl" else "final_success"
    score_key = "score" if dataset == "bfcl" else "similarity"
    summary: dict[str, Any] = {
        "dataset": dataset,
        "mode": mode,
        "cases": len(rows),
        "successes": sum(bool(row.get(success_key)) for row in rows),
        "success_rate": mean(bool(row.get(success_key)) for row in rows) if rows else 0.0,
        "mean_score": mean(float(row.get(score_key, 0) or 0) for row in rows) if rows else 0.0,
    }
    numeric = [
        "cloud_calls", "cloud_input_tokens", "cloud_output_tokens", "cloud_total_tokens", "cloud_latency_ms",
        "local_calls", "local_input_tokens", "local_output_tokens", "local_total_tokens", "local_latency_ms",
        "elapsed_ms", "tool_calls", "failed_tool_calls", "rectification_count", "local_repair_count",
        "transmitted_to_cloud_bytes", "received_from_cloud_bytes", "communication_latency_ms",
        "peak_gpu_memory_mib", "peak_ram_mib", "peak_cpu_percent",
        "mean_gpu_memory_mib", "mean_ram_mib", "mean_cpu_percent", "peak_gpu_power_w",
        "mean_gpu_power_w", "peak_gpu_temperature_c", "estimated_gpu_energy_j", "resource_samples",
    ]
    for key in numeric:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        summary[f"total_{key}"] = sum(values)
        summary[f"mean_{key}"] = mean(values) if values else 0.0
        if key in {"elapsed_ms", "cloud_latency_ms", "local_latency_ms", "communication_latency_ms"}:
            summary[f"p50_{key}"] = _percentile(values, 0.50)
            summary[f"p95_{key}"] = _percentile(values, 0.95)
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        raw = row.get("categories") or [row.get("category")]
        for category in raw if isinstance(raw, list) else [raw]:
            if category:
                categories[str(category)].append(row)
    summary["categories"] = {
        category: {
            "cases": len(items),
            "success_rate": mean(bool(item.get(success_key)) for item in items),
            "mean_score": mean(float(item.get(score_key, 0) or 0) for item in items),
        }
        for category, items in sorted(categories.items())
    }
    if dataset == "toolsandbox":
        summary["mean_milestone_similarity"] = mean(float(row.get("milestone_similarity", 0) or 0) for row in rows) if rows else 0.0
        summary["mean_minefield_similarity"] = mean(float(row.get("minefield_similarity", 0) or 0) for row in rows) if rows else 0.0
    return summary


def write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# {summary['dataset']} / {summary['mode']}",
        "",
        f"- Cases: **{summary['cases']}**",
        f"- Successes: **{summary['successes']}**",
        f"- Success rate: **{summary['success_rate']:.4f}**",
        f"- Mean score: **{summary['mean_score']:.4f}**",
        f"- Cloud input/output tokens: **{summary['total_cloud_input_tokens']:.0f} / {summary['total_cloud_output_tokens']:.0f}**",
        f"- Local input/output tokens: **{summary['total_local_input_tokens']:.0f} / {summary['total_local_output_tokens']:.0f}**",
        f"- Mean wall latency: **{summary['mean_elapsed_ms']:.2f} ms**",
        f"- Wall latency P50/P95: **{summary['p50_elapsed_ms']:.2f} / {summary['p95_elapsed_ms']:.2f} ms**",
        f"- Mean cloud communication latency: **{summary['mean_communication_latency_ms']:.2f} ms**",
        f"- Mean transmitted/received bytes: **{summary['mean_transmitted_to_cloud_bytes']:.2f} / {summary['mean_received_from_cloud_bytes']:.2f}**",
        f"- Mean per-case peak GPU/RAM: **{summary['mean_peak_gpu_memory_mib']:.2f} / {summary['mean_peak_ram_mib']:.2f} MiB**",
        f"- Mean CPU / GPU power: **{summary['mean_mean_cpu_percent']:.2f}% / {summary['mean_mean_gpu_power_w']:.2f} W**",
        "",
        "## Categories",
        "",
        "| Category | Cases | Success rate | Mean score |",
        "|---|---:|---:|---:|",
    ]
    for category, values in summary["categories"].items():
        lines.append(f"| `{category}` | {values['cases']} | {values['success_rate']:.4f} | {values['mean_score']:.4f} |")
    (output_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows), encoding="utf-8")
