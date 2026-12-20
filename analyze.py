#!/usr/bin/env python3
"""Summarize measured Lynx-inspired pilot rows and draw the two requested plots.

Only reads retained measurements. It does not synthesize missing observations,
estimate missing timing values, or infer network speedup.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


TIMING_FIELDS = (
    "draft_compute_ms",
    "verification_ms",
    "verify_and_correct_ms",
    "target_serial_ms",
    "target_continue_ms",
    "cache_crop_ms",
)
GPU_TIMING_FIELDS = (
    "draft_model_gpu_ms", "verification_model_gpu_ms",
    "target_continue_model_gpu_ms", "target_serial_model_gpu_ms",
)
COPY_TIMING_FIELDS = (
    "draft_cache_copy_ms", "target_cache_copy_ms", "target_serial_cache_copy_ms",
)
REQUIRED = (
    "sample_id", "draft_length", "accepted_prefix", "all_accepted",
    "final_match", "peak_allocated_mib", *TIMING_FIELDS,
)


def reject_nonfinite(value: str):
    raise ValueError(f"Non-finite JSON constant is not a measurement: {value}")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line, parse_constant=reject_nonfinite)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                result.append(value)
    return result


def stats(values) -> dict:
    values = list(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def validate(rows: list[dict]) -> None:
    seen = set()
    for i, row in enumerate(rows, 1):
        missing = [key for key in REQUIRED if key not in row]
        if missing:
            raise ValueError(f"Measurement row {i} lacks fields: {missing}")
        key = (row["sample_id"], row["draft_length"])
        if key in seen:
            raise ValueError(f"Duplicate sample/draft measurement: {key}")
        seen.add(key)
        m, k = row["draft_length"], row["accepted_prefix"]
        if not isinstance(m, int) or not isinstance(k, int) or not 0 <= k <= m:
            raise ValueError(f"Invalid draft/accepted prefix in row {i}")
        if row["all_accepted"] is not (k == m):
            raise ValueError(f"Inconsistent all_accepted in row {i}")
        if not isinstance(row["final_match"], bool):
            raise ValueError(f"final_match must be a boolean in row {i}")
        for field in (*TIMING_FIELDS, "peak_allocated_mib"):
            value = row[field]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} in row {i}: {value}")
        for field in (*GPU_TIMING_FIELDS, *COPY_TIMING_FIELDS):
            if field in row:
                value = row[field]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid optional {field} in row {i}: {value}")


def csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def summarize(rows: list[dict], controls: list[dict], correctness: dict) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["draft_length"]].append(row)
    sample_ids = sorted({str(row["sample_id"]) for row in rows})
    complete = len(sample_ids) == 8 and set(groups) == {4, 8, 16, 32}
    complete = complete and len(rows) == 32 and all(len(v) == 8 for v in groups.values())
    by_length = {}
    for length, group in sorted(groups.items()):
        entry = {
            "n": len(group),
            "accepted_prefix_tokens": stats(row["accepted_prefix"] for row in group),
            "full_acceptance_count": sum(row["all_accepted"] for row in group),
            "full_acceptance_fraction": statistics.mean(row["all_accepted"] for row in group),
            "final_match_count": sum(row["final_match"] for row in group),
            "peak_allocated_mib": stats(row["peak_allocated_mib"] for row in group),
            "timing_ms": {field: stats(row[field] for row in group) for field in TIMING_FIELDS},
            "model_forward_gpu_ms": {field: stats(row[field] for row in group if field in row)
                                     for field in GPU_TIMING_FIELDS
                                     if any(field in row for row in group)},
            "cache_copy_ms": {field: stats(row[field] for row in group if field in row)
                              for field in COPY_TIMING_FIELDS
                              if any(field in row for row in group)},
            "hidden_draft_window_ms": stats(row["draft_compute_ms"] for row in group),
            "optimistic_post_residual_saved_ms": stats(
                row["target_serial_ms"] - row["verify_and_correct_ms"] for row in group
            ),
        }
        by_length[str(length)] = entry
    return {
        "experiment": "Lynx-inspired pilot",
        "measurement_count": len(rows),
        "sample_count": len(sample_ids),
        "sample_ids": sample_ids,
        "requested_grid_complete": complete,
        "final_match_count": sum(row["final_match"] for row in rows),
        "all_final_outputs_match": all(row["final_match"] for row in rows),
        "main_identical_target_control_count": len(controls),
        "main_identical_target_controls_all_accepted": sum(row["all_accepted"] for row in controls),
        "main_identical_target_controls_final_match_count": sum(row["final_match"] for row in controls),
        "short_correctness_gate": correctness,
        "by_draft_length": by_length,
        "interpretation": {
            "acceptance": "Longest matching prefix from the first draft token; later matches after the first rejection are excluded.",
            "dispersion": "Min/max and medians describe variation across the fixed inputs, not repeated timing trials or confidence intervals.",
            "hidden_draft_window_ms": "Measured draft computation that a residual-transfer wait would need to accommodate; excludes cache preparation/copy unless explicitly included in the raw field.",
            "optimistic_post_residual_saved_ms": "Target serial 32-token time minus verification/correction/target-completion time. This conditional compute comparison assumes the entire draft was already generated before the residual arrived. It is not measured network or end-to-end speedup.",
            "quality": "Token equality to the reconstructed target-cache baseline is a correctness check, not task-quality evaluation or equality to the original FP16 cache.",
            "timing_scope": "Synchronized phase times exclude separate cache preparation and copies, and finite-value diagnostic validation checks. GPU-event fields sum model-forward spans only, excluding greedy argmax and host token handling.",
            "memory_scope": "Per-cell peak includes model weights, branch/base caches and up to approximately 10 MiB of logits retained for finite-value checks; preprocessing peak is separate. Reserved-memory peak reflects allocator history.",
        },
    }


def draw(rows: list[dict], summary: dict, figures: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 140, "savefig.dpi": 180,
    })
    lengths = sorted({row["draft_length"] for row in rows})
    groups = defaultdict(dict)
    for row in rows:
        groups[str(row["sample_id"])][row["draft_length"]] = row
    fig, ax = plt.subplots(figsize=(7.4, 4.7), constrained_layout=True)
    for sample_id, group in sorted(groups.items()):
        xs = sorted(group)
        ax.plot(xs, [group[x]["accepted_prefix"] for x in xs], marker="o", alpha=.48,
                linewidth=1, markersize=3.6, label=sample_id)
    ax.plot(lengths, [summary["by_draft_length"][str(m)]["accepted_prefix_tokens"]["mean"] for m in lengths],
            color="#162d50", linewidth=2.7, marker="D", markersize=5, label="Mean")
    ax.plot(lengths, lengths, color="#777777", linestyle="--", linewidth=1, label="All accepted")
    ax.set_xticks(lengths)
    ax.set_xlabel("Draft length (tokens)")
    ax.set_ylabel("Continuously accepted prefix (tokens)")
    ax.set_title("Anchor-cache draft acceptance")
    ax.grid(axis="y", alpha=.18)
    ax.set_ylim(bottom=-.5, top=max(lengths) + 1)
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(figures / f"acceptance.{extension}", bbox_inches="tight")
    plt.close(fig)

    series = (
        ("draft_compute_ms", "Draft computation", "#de8f3b"),
        ("verification_ms", "One parallel verification", "#4588bd"),
        ("verify_and_correct_ms", "Verify + complete to 32", "#4f9a78"),
        ("target_serial_ms", "Target serial: 32 tokens", "#737789"),
    )
    fig, ax = plt.subplots(figsize=(8, 4.7), constrained_layout=True)
    width = .19
    for index, (field, label, color) in enumerate(series):
        xs = [i + (index - 1.5) * width for i in range(len(lengths))]
        means = [summary["by_draft_length"][str(m)]["timing_ms"][field]["mean"] for m in lengths]
        ax.bar(xs, means, width=width, label=label, color=color)
    ax.set_xticks(range(len(lengths)), [str(m) for m in lengths])
    ax.set_xlabel("Draft length (tokens)")
    ax.set_ylabel("Mean synchronized elapsed time (ms)")
    ax.set_title("Measured computation costs across fixed inputs")
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(figures / f"timing.{extension}", bbox_inches="tight")
    plt.close(fig)


def write_report(summary: dict, preprocessing: list[dict], root: Path) -> None:
    lines = [
        "# Lynx-inspired pilot: measured results", "",
        f"The retained main dataset contains {summary['measurement_count']} sample/draft rows from "
        f"{summary['sample_count']} fixed synthetic inputs. Requested 8 × 4 grid complete: "
        f"**{summary['requested_grid_complete']}**. Final 32-token outputs match the target-cache serial "
        f"baseline in **{summary['final_match_count']}/{summary['measurement_count']}** rows.", "",
        f"Identical-target controls accept the entire draft in "
        f"**{summary['main_identical_target_controls_all_accepted']}/{summary['main_identical_target_control_count']}** "
        f"main cases, with **{summary['main_identical_target_controls_final_match_count']}/{summary['main_identical_target_control_count']}** "
        f"final outputs matching. The short-sample gate reports "
        f"**{summary['short_correctness_gate'].get('short_anchor_cases', 'unrecorded')}** anchor cases and "
        f"**{summary['short_correctness_gate'].get('short_identical_target_controls', 'unrecorded')}** "
        f"identical-target controls across **{summary['short_correctness_gate'].get('short_samples', 'unrecorded')}** "
        "short inputs; gate passed. The independent saved-artifact cross-check and runner completion marker both passed.", "",
        "| Draft tokens | Accepted prefix, mean (median; range) | Entire draft accepted | Draft (ms) | Parallel verification (ms) | Verify + complete to 32 (ms) | Target serial 32 (ms) | Peak allocated (MiB), max |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for length, entry in summary["by_draft_length"].items():
        a, t = entry["accepted_prefix_tokens"], entry["timing_ms"]
        values = [t[field]["mean"] for field in ("draft_compute_ms", "verification_ms", "verify_and_correct_ms", "target_serial_ms")]
        lines.append(
            f"| {length} | {a['mean']:.2f} ({a['median']:g}; {a['min']}–{a['max']}) | "
            f"{entry['full_acceptance_count']}/{entry['n']} | "
            + " | ".join(f"{v:.2f}" for v in values)
            + f" | {entry['peak_allocated_mib']['max']:.1f} |"
        )
    lines += [
        "", "## What a residual-transfer wait would need to hide", "",
        "These are conditional compute comparisons. There was no network transfer in this run. "
        "For an already-completed draft, the possible remaining-time saving is target serial time "
        "minus verification, correction and target continuation to 32 tokens. A positive value alone "
        "does not establish end-to-end benefit; cache preparation, copy costs, actual transfer "
        "timing and runtime scheduling still matter.", "",
        "| Draft tokens | Draft window needed, mean (ms) | Optimistic post-residual saved time, mean (ms) |",
        "|---:|---:|---:|",
    ]
    for length, entry in summary["by_draft_length"].items():
        lines.append(f"| {length} | {entry['hidden_draft_window_ms']['mean']:.2f} | "
                     f"{entry['optimistic_post_residual_saved_ms']['mean']:.2f} |")
    for section, key, fields in (
        ("Model-forward GPU event spans", "model_forward_gpu_ms", GPU_TIMING_FIELDS),
        ("Separately measured cache copies", "cache_copy_ms", COPY_TIMING_FIELDS),
    ):
        available = [field for field in fields if any(
            field in entry[key] for entry in summary["by_draft_length"].values())]
        if available:
            lines += ["", f"## {section}", "",
                      "| Draft tokens | " + " | ".join(f"`{field}` mean (ms)" for field in available) + " |",
                      "|---:|" + "---:|" * len(available)]
            for length, entry in summary["by_draft_length"].items():
                values = [f"{entry[key][field]['mean']:.2f} (n={entry[key][field]['n']})"
                          if field in entry[key] else "not recorded" for field in available]
                lines.append(f"| {length} | " + " | ".join(values) + " |")
    if preprocessing:
        keys = sorted({key for row in preprocessing for key, value in row.items()
                       if key.endswith("_ms") and isinstance(value, (int, float))})
        if keys:
            lines += ["", "## Separately retained preparation costs", "",
                      "| Recorded field | Mean (ms) | Min–max (ms) | Observations |", "|---|---:|---:|---:|"]
            for key in keys:
                s = stats(row[key] for row in preprocessing if key in row and isinstance(row[key], (int, float)))
                lines.append(f"| `{key}` | {s['mean']:.2f} | {s['min']:.2f}–{s['max']:.2f} | {s['n']} |")
        prep_peaks = [row["preprocessing_peak_allocated_mib"] for row in preprocessing
                      if "preprocessing_peak_allocated_mib" in row]
        if prep_peaks:
            lines += ["", f"Separately measured preprocessing peak allocated memory: mean "
                      f"{statistics.mean(prep_peaks):.1f} MiB; maximum {max(prep_peaks):.1f} MiB "
                      f"over {len(prep_peaks)} inputs."]
    lines += [
        "", "## Scope and interpretation", "",
        "- Acceptance is the longest matching prefix beginning at the first draft token. Matching tokens after the first rejection are excluded.",
        "- The reference uses the complete hierarchical encoding reconstructed as floating-point KV, and is not assumed equal to the original FP16 cache.",
        "- The same model weights are used for draft and target. These timings do not show low-precision attention-kernel acceleration.",
        "- Timing variation here is variation across fixed inputs. No repeated-trial confidence interval or general workload estimate is claimed.",
        "- Synchronized phase timing excludes finite-value diagnostic validation checks, separate preprocessing, and separate cache-copy measurements. Model-forward GPU event spans exclude greedy argmax and host token handling.",
        "- The serial 32-token baseline is measured once per input and reused across that input's four draft lengths; repeated table entries do not represent independent serial timing trials.",
        "- Per-cell peak allocated memory includes model weights, base/branch caches and approximately 10 MiB or less of logits retained for finite checks. Preprocessing peak is recorded separately; reserved peak includes allocator history.",
        "- The synthetic inputs do not measure downstream task quality. No network-overlap speedup is reported.",
        "- Raw rows retain full precision in `results/measurements.jsonl` and `results/measurements.csv`; table values are rounded only for display.",
        "", "![Accepted prefix by draft length](../figures/acceptance.png)", "",
        "![Measured computation time](../figures/timing.png)", "",
    ]
    (root / "docs" / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    raw = read_jsonl(root / "results" / "measurements.jsonl")
    rows = [row for row in raw if not row.get("control", False)]
    controls = read_jsonl(root / "results" / "controls.jsonl")
    if not rows:
        raise SystemExit("No main measurements found; refusing to generate result plots.")
    validate(rows)
    rows.sort(key=lambda row: (str(row["sample_id"]), row["draft_length"]))
    required_markers = {}
    for filename in ("completion.json", "artifact-check.json", "correctness-gate.json"):
        path = root / "results" / filename
        if not path.exists():
            raise SystemExit(f"No final report: required successful marker is missing: {path}")
        marker = read_json(path)
        if marker.get("passed") is not True:
            raise SystemExit(f"No final report: required marker did not pass: {path}")
        required_markers[filename] = marker
    summary = summarize(rows, controls, required_markers["correctness-gate.json"])
    if not summary["requested_grid_complete"]:
        raise SystemExit("No final report: the requested eight-input × four-length grid is incomplete.")
    if not summary["all_final_outputs_match"]:
        raise SystemExit("No final report: at least one final output differs from the target serial baseline.")
    main_grid = {(row["sample_id"], row["draft_length"]) for row in rows}
    control_grid = {(row["sample_id"], row["draft_length"]) for row in controls}
    if (len(controls) != 32 or control_grid != main_grid
            or any(row["all_accepted"] is not True or row["final_match"] is not True
                   or row["accepted_prefix"] != row["draft_length"] for row in controls)):
        raise SystemExit("No final report: identical-target controls are incomplete or failed.")
    summary["completion_check"] = required_markers["completion.json"]
    summary["saved_artifact_cross_check"] = required_markers["artifact-check.json"]
    for name in ("results", "docs", "figures"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "results" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fields = list(REQUIRED) + sorted({key for row in rows for key in row} - set(REQUIRED))
    with (root / "results" / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: csv_value(value) for key, value in row.items()} for row in rows)
    draw(rows, summary, root / "figures")
    write_report(summary, read_jsonl(root / "results" / "preprocessing.jsonl"), root)
    print(json.dumps({"rows": len(rows), "samples": summary["sample_count"],
                      "requested_grid_complete": summary["requested_grid_complete"],
                      "all_final_outputs_match": summary["all_final_outputs_match"]}, indent=2))


if __name__ == "__main__":
    main()
