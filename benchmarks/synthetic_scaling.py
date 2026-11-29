#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run a fixed Brown BA scale sweep with explicit CUDA and Ceres solver configs."""

import argparse
import json
import math
from pathlib import Path
import subprocess


CUDA_SOLVERS = ("cuda_joint_schur", "cuda_joint_full")
CERES_CONFIGS = (
    "sparse-schur-cudss",
    "dense-schur-cuda",
    "sparse-schur-suitesparse",
    "iterative-schur-jacobi",
)
CERES_SOLVERS = tuple(f"ceres_{config}" for config in CERES_CONFIGS)
ALL_SOLVERS = (*CUDA_SOLVERS, *CERES_SOLVERS)


def tier(value):
    try:
        cameras, points = (int(x) for x in value.split(":"))
        if cameras >= 8 and points > 0:
            return cameras, points
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected CAMERAS:POINTS with at least eight cameras")


def read_log(log, expected):
    size = {}
    rows = {}
    for line in log.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        name, *fields = words
        kv = dict(field.split("=", 1) for field in fields if "=" in field)
        if name == "brown" and "observations" in kv:
            size = {key: int(kv[key]) for key in ("cameras", "points", "observations", "groups")}
        elif name in expected and "median_ms" in kv:
            row = {key: float(kv[key]) for key in ("median_ms", "min_ms", "max_ms", "rmse_px")}
            row["accepted_lm"] = int(kv["accepted_lm"])
            if name in CUDA_SOLVERS:
                row["cg_iterations"] = int(kv["cg_iterations"])
                row["device_buffers_mib"] = float(kv.get("device_buffers_mib", 0))
            else:
                row["cg_iterations"] = int(kv.get("cg_iterations", 0))
            if not all(math.isfinite(v) for v in row.values()) or row["median_ms"] <= 0:
                raise ValueError(f"invalid {name} measurement in {log}")
            rows[name] = row
    return size, rows


def run(executable, args, options, log, expected, timeout_seconds):
    command = [str(executable), *options, *args]
    try:
        with log.open("w") as stream:
            completed = subprocess.run(["stdbuf", "-oL", *command], stdout=stream,
                                       stderr=subprocess.STDOUT, check=False,
                                       timeout=timeout_seconds if timeout_seconds > 0 else None)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        code = 124
    size, measurements = read_log(log, expected)
    errors = [line for line in log.read_text().splitlines() if "failed" in line.lower() or "error" in line.lower()]
    if code == 124:
        errors.append(f"timed out after {timeout_seconds:g} seconds")
    return code, size, measurements, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path, help="compiled Ceres-enabled cba_benchmark")
    parser.add_argument("--output", required=True, type=Path, help="JSON report")
    parser.add_argument("--tier", action="append", type=tier, help="repeat CAMERAS:POINTS to set the sweep")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8, help="explicit Ceres CPU thread count")
    parser.add_argument("--ceres-config", choices=CERES_CONFIGS, action="append",
                        help="select Ceres presets; repeat to select multiple, default: all four")
    parser.add_argument("--timeout-seconds", type=float, default=0,
                        help="per executable timeout; 0 means no timeout")
    parser.add_argument("--without-ceres", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.threads) < 1 or args.warmup < 0 or args.timeout_seconds < 0:
        parser.error("expected positive steps, repeats and threads, nonnegative warmup and timeout")
    if args.output.suffix != ".json":
        parser.error("--output must be a JSON path")
    tiers = args.tier or [(n, n * 100) for n in (300, 600, 1200, 2400, 4800)]
    if len(tiers) != len(set(tiers)):
        parser.error("duplicate tiers")
    executable = args.benchmark.resolve(strict=True)
    configs = () if args.without_ceres else tuple(args.ceres_config or CERES_CONFIGS)
    if len(configs) != len(set(configs)):
        parser.error("duplicate Ceres configurations")
    selected_ceres = tuple(f"ceres_{config}" for config in configs)
    solvers = (*CUDA_SOLVERS, *selected_ceres)
    common = ["--scene", "brown", "--track", "8", "--noise", "0.2", "--seed", "7",
              "--steps", str(args.steps), "--warmup", str(args.warmup), "--repeats", str(args.repeats),
              "--precision", "fp32", "--cg-control", "graph", "--linear", "both",
              "--threads", str(args.threads)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"report_version": 2, "mode": "synthetic_scaling", "benchmark": str(executable),
              "options": common, "expected_solvers": solvers, "cases": []}
    for cameras, points in tiers:
        prefix = f"{args.output.stem}-{cameras}-{points}"
        measurements, logs, error_messages, returncodes = {}, [], [], []
        cuda_log = args.output.with_name(f"{prefix}-cuda.log")
        print(f"{cameras} images / {points} points: {cuda_log}", flush=True)
        code, size, values, errors = run(executable,
            ["--solver", "joint", "--cameras", str(cameras), "--points", str(points)],
            common, cuda_log, CUDA_SOLVERS, args.timeout_seconds)
        for measurement in values.values():
            measurement["timing_samples"] = args.repeats
        measurements.update(values)
        logs.append(str(cuda_log))
        returncodes.append(code)
        error_messages.extend(errors)
        for config in configs:
            log = args.output.with_name(f"{prefix}-{config}.log")
            solver = f"ceres_{config}"
            print(f"  {solver}: {log}", flush=True)
            code, current_size, values, errors = run(executable,
                ["--solver", "ceres", "--ceres-config", config,
                 "--cameras", str(cameras), "--points", str(points)],
                common, log, (solver,), args.timeout_seconds)
            if current_size and size and current_size != size:
                raise ValueError(f"synthetic inputs differ across solver runs: {current_size} != {size}")
            for measurement in values.values():
                measurement["timing_samples"] = args.repeats
            measurements.update(values)
            logs.append(str(log))
            returncodes.append(code)
            error_messages.extend(errors)
        row = {"cameras": cameras, "points": points, **size, "logs": logs,
               "returncodes": returncodes, "errors": error_messages, "solvers": measurements}
        if "cuda_joint_schur" in measurements:
            reference = measurements["cuda_joint_schur"]["rmse_px"]
            for measurement in measurements.values():
                measurement["rmse_delta_pct"] = 100 * (measurement["rmse_px"] / reference - 1) if reference else None
        missing = [solver for solver in solvers if solver not in measurements]
        comparable = all(measurements[name].get("rmse_delta_pct") is not None and
                         abs(measurements[name]["rmse_delta_pct"]) <= 1
                         for name in solvers if name in measurements)
        row["status"] = "incomplete" if any(returncodes) or missing else ("passed" if comparable else "quality_failure")
        report["cases"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        times = ", ".join(f"{name} {r['median_ms']:.2f} ms" for name, r in measurements.items())
        print(f"  {row['status']}: {times}; missing={missing}", flush=True)
    return int(any(row["status"] != "passed" for row in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
