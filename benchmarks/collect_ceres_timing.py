#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time the native InsightAT Ceres replay on a reproducible subset of CUDA benchmark cases."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


def select_cases(report, per_kind, scale_by):
    groups = defaultdict(list)
    for row in report["cases"]:
        if row.get("timing") and row.get("initial"):
            groups[row["kind"]].append(row)
    selected = []
    fields = [scale_by, *(key for key in ("poses", "points", "observations") if key != scale_by)]
    for kind in sorted(groups):
        rows = sorted(groups[kind], key=lambda r: (
            *(r["capabilities"][key] for key in fields), r["run_id"], r["id"]))
        if not per_kind or len(rows) <= per_kind:
            selected.extend(rows)
        elif per_kind == 1:
            selected.append(rows[len(rows) // 2])
        else:
            selected.extend(rows[round(i * (len(rows) - 1) / (per_kind - 1))]
                            for i in range(per_kind))
    return selected


def read_replay_log(path):
    """Yield (case id, measurement/error) in the order of the native replay."""
    patterns = {
        "ceres_version": r"^Solver Summary \(v (.+)\)$",
        "total_s": r"^Total\s+([0-9.eE+-]+)\s*$",
        "initial_cost": r"^Initial\s+([0-9.eE+-]+)\s*$",
        "linear_solver": r"^Linear solver\s+\S+\s+(\S+)\s*$",
        "library": r"^(?:Dense|Sparse) linear algebra library\s+(\S+)(?:\s+\+\s+(\S+))?\s*$",
        "threads": r"^Threads\s+\d+\s+(\d+)\s*$",
        "iterations": r"^Minimizer iterations\s+(\d+)\s*$",
    }
    patterns = {field: re.compile(pattern) for field, pattern in patterns.items()}
    success = re.compile(r"^snapshot=(\S+) backend=ceres rmse_px=(\S+) "
                         r"reference_rmse_px=\S+ residuals=(\d+)\s*$")
    failure = re.compile(r"^BA replay (?:failed|changed a fixed pose or point):\s*(\S+)\s*$")
    measurement = {}
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            match = success.match(line)
            if match:
                case_id, rms, residuals = match.groups()
                if {"total_s", "initial_cost", "ceres_version", "linear_solver", "threads"} <= measurement.keys():
                    measurement.update(objective_rms=float(rms), residuals=int(residuals))
                    yield case_id, measurement
                else:
                    yield case_id, {"error": "missing Ceres timing or solver metadata in native replay log"}
                measurement = {}
                continue
            match = failure.match(line)
            if match:
                yield match[1], {"error": line.strip()}
                measurement = {}
                continue
            if line.startswith("Cannot read BA snapshot:"):
                yield None, {"error": line.strip()}
                measurement = {}
                continue
            for field, pattern in patterns.items():
                match = pattern.match(line)
                if match:
                    if field == "ceres_version":
                        measurement = {}
                    convert = float if field in ("initial_cost", "total_s") else (
                        int if field in ("iterations", "threads") else str)
                    measurement[field] = convert(match[1])
                    if field == "library" and match[2]:
                        measurement["linear_ordering"] = match[2]
                    break


def evaluate_case(case, trials, warmup, reference_tolerance, required_backend=None):
    row = {k: case[k] for k in ("id", "run_id", "kind", "file")}
    errors = [trial["error"] for trial in trials if "error" in trial]
    if errors:
        row.update(status="replay_failure", messages=sorted(set(errors)))
        return row
    actual_backends = {f"{trial['linear_solver']}:{trial.get('library', '?')}" for trial in trials}
    if required_backend and actual_backends != {required_backend}:
        row.update(status="backend_mismatch",
                   messages=[f"expected {required_backend}, observed {', '.join(sorted(actual_backends))}"])
        return row
    trials = trials[warmup:]
    row["samples"] = trials
    values = [trial["total_s"] * 1000 for trial in trials]
    row.update(median_ms=median(values), min_ms=min(values), max_ms=max(values))
    reference = case.get("reference", {})
    for trial in trials:
        initial = case["initial"]
        if (trial["residuals"] != initial["residuals"] or
                not math.isclose(trial["initial_cost"], initial["objective"], rel_tol=2e-6, abs_tol=1e-8)):
            row.update(status="objective_mismatch", messages=["initial cost or residual count differs from snapshot"])
            return row
        if ("objective_rms" in reference and trial["objective_rms"] ** 2 >
                reference["objective_rms"] ** 2 * (1 + reference_tolerance) + 1e-9):
            row.update(status="quality_failure", messages=["Ceres objective exceeds saved reference tolerance"])
            return row
    row["status"] = "passed"
    return row


def run_replay(executable, root, steps, log_path, refresh=False):
    command = ["stdbuf", "-oL", "-eL", str(executable.resolve(strict=True)),
               "--snapshot-root", str(root), "--max-iterations", str(steps), "--log-level", "info"]
    if refresh:
        command.append("--refresh-reference")
    with log_path.open("w") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-report", required=True, type=Path)
    parser.add_argument("--ceres-replay", required=True, type=Path, help="path to InsightAT's isat_ba_replay")
    parser.add_argument("--output", required=True, type=Path, help="JSON output; native log uses the same stem")
    parser.add_argument("--per-kind", type=int, default=12, help="sample count per BA type; 0 uses all cases")
    parser.add_argument("--case-id", action="append", default=[], metavar="ID",
                        help="replay this exact snapshot ID; repeat to select multiple IDs instead of sampling")
    parser.add_argument("--require-backend", metavar="SOLVER:LIBRARY",
                        help="require this logged backend in every replay, including warmup")
    parser.add_argument("--scale-by", choices=("poses", "points", "observations"), default="poses",
                        help="primary sort key for stratified sampling")
    parser.add_argument("--steps", type=int, help="iteration ceiling, defaults to the CUDA report's setting")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    report = json.loads(args.cuda_report.read_text())
    options = report.get("options", {})
    steps = options.get("steps", 50) if args.steps is None else args.steps
    if min(args.per_kind, args.warmup) < 0 or min(args.repeats, steps) < 1:
        parser.error("expected positive steps/repeats and nonnegative sample count/warmup")
    if options.get("focal_prior", "keep") != "keep":
        parser.error("native Ceres replay requires a CUDA report with the original snapshot objective")
    selected_ids = set(args.case_id)
    if selected_ids:
        requested = [row for row in report["cases"] if row["id"] in selected_ids]
        selected = select_cases({"cases": requested}, 0, args.scale_by)
        if selected_ids != {row["id"] for row in selected}:
            parser.error("every --case-id must identify a timed CUDA snapshot")
    else:
        selected = select_cases(report, args.per_kind, args.scale_by)
    if not selected:
        parser.error("no timed CUDA cases to replay")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".log")
    source_paths = {p.resolve() for p in [args.cuda_report, args.ceres_replay,
                                          *(Path(row["file"]) for row in selected)]}
    if args.output.suffix != ".json" or source_paths.intersection({args.output.resolve(), log_path.resolve()}):
        parser.error("expected a separate .json output and .log path")
    trial_count = args.warmup + args.repeats
    with TemporaryDirectory(prefix="cba-ceres-replay-") as directory:
        root = Path(directory)
        for i, case in enumerate(selected):
            source = Path(case["file"]).resolve(strict=True)
            for j in range(trial_count):
                case_dir = root / f"{i:09d}" / f"{j:09d}"
                case_dir.mkdir(parents=True)
                (case_dir / "problem.isat_ba").symlink_to(source)
        print(f"Replaying {len(selected)} cases with InsightAT Ceres; native log: {log_path}", flush=True)
        replay_code = run_replay(args.ceres_replay, root, steps, log_path)

    measurements = list(read_replay_log(log_path))
    if len(measurements) != len(selected) * trial_count:
        parser.exit(1, f"Expected {len(selected) * trial_count} replay results, found "
                    f"{len(measurements)}. Inspect {log_path}.\n")
    results = []
    for i, case in enumerate(selected):
        group = measurements[i * trial_count:(i + 1) * trial_count]
        if any(case_id is not None and case_id != case["id"] for case_id, _ in group):
            parser.exit(1, f"Replay log order differs from staged order at {case['id']}. Inspect {log_path}.\n")
        results.append(evaluate_case(case, [trial for _, trial in group], args.warmup,
                                     options.get("max_reference_excess", 0.01), args.require_backend))
    output = {"report_version": 1, "mode": "insightat_ceres", "input": report["input"],
              "cuda_report": str(args.cuda_report), "ceres_replay": str(args.ceres_replay),
              "timing_scope": "ceres::Solver::Summary::total_time_in_seconds",
              "log": str(log_path), "steps": steps, "warmup": args.warmup, "repeats": args.repeats,
              "per_kind": args.per_kind, "scale_by": args.scale_by,
              "replay_exit_code": replay_code, "cases": results}
    if selected_ids:
        output["selected_ids"] = sorted(selected_ids)
    if args.require_backend:
        output["required_backend"] = args.require_backend
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    passed = sum(row["status"] == "passed" for row in results)
    print(f"Ceres comparison {passed}/{len(results)} passed; JSON: {args.output}")
    return int(replay_code != 0 or passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
