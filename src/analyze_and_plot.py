"""Reusable analysis and optimization trajectory plotting for LLM Continual Learning Autoresearch."""

import json
import sys
from pathlib import Path
from typing import Dict, List


def load_results(json_path: str) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def sanity_check_results(results: List[Dict]) -> List[str]:
    """Enforce autoresearch Sanity Check before trusting metrics."""
    warnings = []
    for r in results:
        rid = r.get("run_id", "unknown")
        if r.get("nan_detected"):
            warnings.append(f"[{rid}] CRITICAL: NaN/Inf detected during training.")
        losses = r.get("task_losses", {})
        for tname, pair in losses.items():
            if len(pair) == 2 and pair[1] > pair[0] * 1.1:
                warnings.append(f"[{rid}] Loss did not decrease on {tname}: {pair[0]} -> {pair[1]}")
        if r.get("method") == "seq_lora":
            bwt = r.get("metrics", {}).get("BWT", 0.0)
            if bwt > -2.0:
                warnings.append(f"[{rid}] Baseline forgetting signal weak (BWT={bwt}%). Consider more epochs or sharper domain shift.")
    return warnings


def format_markdown_summary(results: List[Dict]) -> str:
    lines = [
        "| Run ID | Method | OP (%) | BWT (%) | FWT (%) | Held-Out Ret (%) | CCS | Spurious Gap | Gate Ratio | Time (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        gate = r.get("avg_agso_conflict_gate_ratio")
        gate_str = f"{gate:.3f}" if gate is not None else "—"
        lines.append(
            f"| `{r['run_id']}` | `{r['method']}` | {m['OP']:.2f} | {m['BWT']:.2f} | {m['FWT']:.2f} | "
            f"{m['HeldOut_Retention']:.2f} | **{m['CCS']:.2f}** | {r.get('spurious_gap_final', 0.0):.2f} | "
            f"{gate_str} | {r.get('wall_time_min', 0.0):.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/analyze_and_plot.py <results_json>")
        sys.exit(1)
    data = load_results(sys.argv[1])
    warns = sanity_check_results(data)
    print("=== SANITY CHECKS ===")
    print("PASSED (0 warnings)" if not warns else "\n".join(warns))
    print("\n=== SUMMARY TABLE ===")
    print(format_markdown_summary(data))
