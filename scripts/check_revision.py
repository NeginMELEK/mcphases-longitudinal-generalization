"""Read-only checks of archived results. No raw records, model imports or fitting."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "paired_replay"


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def check_hash(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path.name)


def table(prefix, fields):
    (path,) = sorted(S1.glob(prefix + "_*.csv"))
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in fields.split())
            require(key not in rows, ("duplicate", path.name, key))
            rows[key] = row
    return rows


def main():
    meta = json.loads((S1 / "run_manifest.json").read_text(encoding="utf-8"))
    sources = meta["source_code_sha256"]
    require(set(sources) == {"mcphases_frozen_analysis.py", "mcphases_posthoc_robustness_checked.py"},
            "unexpected source files")
    for name, expected in sources.items():
        for directory in (ROOT, S1 / "reference"):
            check_hash(directory / name, expected)
    check_hash(S1 / "mcphases_paired_replay.py", meta["script_sha256"])
    check_hash(S1 / "frozen_replay_spec.json", meta["spec_sha256"])
    require(meta["original_results_modified"] is False, "unexpected manifest status")
    gates = table("06", "experiment target estimator metric")
    scores = table("07", "experiment target estimator metric")
    pairs = table("08", "experiment target reference candidate")
    require(len(gates) == 112 and len(pairs) == 56 and len(scores) == 196, "row counts")
    for key, row in gates.items():
        old, replayed = float(row["archived_value"]), float(row["reproduced_value"])
        require(row["gate"] == "PASS", key)
        tol = meta["reproduction_atol"] + meta["reproduction_rtol"] * abs(old)
        require(abs(old - replayed) <= tol, ("replay", key))
        require(abs(replayed - float(scores[key]["value"])) <= 1e-7, ("metrics", key))

    def mae(design, target, model):
        return float(scores[design, target, model, "PB_MAE"]["value"])

    for (design, target, ref, candidate), row in pairs.items():
        expected = mae(design, target, ref) - mae(design, target, candidate)
        require(abs(expected - float(row["improvement"])) <= 1e-6,
                ("reference minus candidate", design, target, ref, candidate))
        require(row["comparison"] == "reference_minus_candidate_PB_MAE", "sign convention")
        require(float(row["CI_level"]) == 0.95 and
                float(row["CI_low"]) <= float(row["CI_high"]), "descriptive interval")
        require(int(row["test_participants"]) == 20 and int(row["test_days"]) == 1677,
                ("test set", design, target))
    decision, = (ROOT / "results").glob("frozen_analysis_*/06_*decision.json")
    supported = json.loads(decision.read_text(encoding="utf-8"))["joint_primary_supported"]
    require(supported is False, "archived joint decision changed")
    print("PASS: source/spec fingerprints, 112 saved checks, 56 paired differences.")
    print("Archived joint decision unchanged. No study records read; no models fitted.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as problem:
        sys.exit(f"CHECK FAILED: {problem}")
