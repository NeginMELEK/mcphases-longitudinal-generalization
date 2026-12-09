#!/usr/bin/env python3
"""Correct undefined constant-predictor calibration in aggregate reporting views.

Reads only two explicitly named, completed aggregate CSV files. No raw data,
model imports, fitting, inference, bootstrap recomputation or network operations.
Original analysis scripts and result files are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCES = (
    "frozen_analysis_20261008_192018/08_secondary_metrics.csv",
    "revision_sensitivity_20261209_165933/13_R2_HR_only_and_baseline_metrics.csv",
)
REASON = "undefined: globally constant Round 2 predictions"


def finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def globally_constant_r2(row: dict[str, str]) -> bool:
    # These two source files contain Round 2 test metrics only. In particular,
    # DO NOT apply this rule to pooled Round 1 OOF metrics: fold-specific
    # training constants can differ across held-out folds.
    return row.get("estimator") in {"constant_median", "intercept_only_log"} or (
        row.get("estimator") == "ridge"
        and row.get("variant") == "missingness_only"
    )


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(results: Path, output: Path) -> dict:
    results, output = results.resolve(), output.resolve()
    if output == results or results in output.parents:
        raise ValueError("Output must be outside the archived results directory.")
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing files are not overwritten.")
    # Read/validate both completed aggregates before creating any outputs.
    loaded = []
    for name in SOURCES:
        source = results / name
        raw = source.read_bytes()
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = list(reader.fieldnames or [])
        required = {"experiment", "target", "estimator", "metric", "value",
                    "CI_low", "CI_high", "valid_bootstrap_draws"}
        if not required.issubset(fields):
            raise ValueError("Unexpected aggregate metric schema.")
        if "stage" in fields and any(row["stage"] != "R2_frozen_test" for row in rows):
            raise ValueError("This utility supports Round 2 metrics only.")
        loaded.append((name, source, raw, fields, rows))

    changes, sources = [], []
    for name, source, raw, fields, rows in loaded:
        amended = []
        for line_number, row in enumerate(rows, start=2):
            updated = dict(row)
            constant_calibration = (
                row["metric"] in {"calibration_intercept", "calibration_slope"}
                and globally_constant_r2(row)
            )
            updated["reporting_status"] = REASON if constant_calibration else "retained"
            if constant_calibration:
                replacement = {"value": "", "CI_low": "", "CI_high": "",
                               "valid_bootstrap_draws": "0"}
                anomalous = any(finite(row.get(key, "")) for key in ("value", "CI_low", "CI_high"))
                anomalous |= finite(row.get("valid_bootstrap_draws", "")) and float(row["valid_bootstrap_draws"]) != 0
                if anomalous:
                    changes.append({
                        "source": name, "source_csv_line": line_number,
                        "experiment": row["experiment"], "target": row["target"],
                        "estimator": row["estimator"], "variant": row.get("variant", ""),
                        "metric": row["metric"], "previous_value": row["value"],
                        "previous_CI_low": row["CI_low"], "previous_CI_high": row["CI_high"],
                        "previous_valid_bootstrap_draws": row["valid_bootstrap_draws"],
                        "corrected_value": "", "corrected_CI_low": "", "corrected_CI_high": "",
                        "corrected_valid_bootstrap_draws": "0", "reason": REASON,
                    })
                updated.update(replacement)
            amended.append(updated)
        destination = output / name
        write_csv(destination, fields + ["reporting_status"], amended)
        # The original completed aggregate must be byte-identical after the operation.
        if source.read_bytes() != raw:
            raise RuntimeError("An archived source changed during reporting-view construction.")
        sources.append({"source": name, "source_sha256": hashlib.sha256(raw).hexdigest(),
                        "view_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                        "rows": len(rows)})
    change_fields = ["source", "source_csv_line", "experiment", "target", "estimator", "variant",
                     "metric", "previous_value", "previous_CI_low", "previous_CI_high",
                     "previous_valid_bootstrap_draws", "corrected_value", "corrected_CI_low",
                     "corrected_CI_high", "corrected_valid_bootstrap_draws", "reason"]
    write_csv(output / "reporting_corrections.csv", change_fields, changes)
    manifest = {
        "purpose": "aggregate reporting correction only",
        "models_run": False, "raw_data_accessed": False, "resampling_performed": False,
        "original_files_modified": False, "affected_calibration_rows": len(changes),
        "rule": REASON,
        "scope": "Round 2 calibration only; Round 1 OOF fold-constant metrics are retained",
        "explanation": "Raw-moment variance cancellation gave finite bootstrap calibration statistics for constant predictions. Such regressions are unidentified; mask those reporting cells, without changing MAE, comparisons, predictions or original archives.",
        "sources": sources,
        "utility_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "reporting_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside results")
    args = parser.parse_args()
    result = build(args.results, args.output)
    print(f"Aggregate reporting views saved; {result['affected_calibration_rows']} undefined calibration rows corrected. No model or raw data was accessed.")


if __name__ == "__main__":
    main()
