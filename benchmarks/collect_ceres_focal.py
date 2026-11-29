#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reoptimize private copies of matched InsightAT snapshots with and without the focal prior."""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from collect_ceres_timing import read_replay_log, run_replay


HEADER = struct.Struct("<4sIQ")


def read_descriptor(file):
    magic, version, size = HEADER.unpack(file.read(HEADER.size))
    if (magic, version) != (b"ISAT", 1) or not 0 < size <= 16 * 1024 * 1024:
        raise ValueError("invalid InsightAT container")
    descriptor = json.loads(file.read(size))
    if (descriptor["format"], descriptor["schema_version"]) != ("isat_ba_problem", 2):
        raise ValueError("expected InsightAT BA schema v2")
    file.seek(-(HEADER.size + size) % 8, 1)
    return descriptor


def without_focal_prior(source, destination, expected, fixed_fx=None):
    with source.open("rb") as original:
        descriptor = read_descriptor(original)
        factors = descriptor["factors"]["focal_prior"]
        if factors["count"] != expected:
            raise ValueError("snapshot focal prior count differs from the CUDA report")
        factors["count"] = 0
        descriptor["reference_present"] = False
        descriptor["reference_is_ceres"] = False
        descriptor.pop("reference", None)
        descriptor["blobs"] = [b for b in descriptor["blobs"] if not b["name"].startswith("reference/")]
        for blob in descriptor["blobs"]:
            if blob["name"].startswith("factors/focal_prior/"):
                blob["shape"][0] = 0
                blob["size"] = 0
        metadata = json.dumps(descriptor, separators=(",", ":")).encode()
        with destination.open("x+b") as updated:
            updated.write(HEADER.pack(b"ISAT", 1, len(metadata)))
            updated.write(metadata)
            updated.write(bytes(-(HEADER.size + len(metadata)) % 8))
            payload = updated.tell()
            shutil.copyfileobj(original, updated)
            if fixed_fx:
                group, fx = fixed_fx
                blobs = {b["name"]: b for b in descriptor["blobs"]}
                mask = payload + blobs["variables/intrinsics/fixed_mask"]["offset"] + 4 * group
                updated.seek(mask)
                flags, = struct.unpack("<I", updated.read(4))
                if flags & 1:
                    raise ValueError("profile requires free fx in the original snapshot")
                updated.seek(mask)
                updated.write(struct.pack("<I", flags | 1))
                updated.seek(payload + blobs["variables/intrinsics/values"]["offset"] + 72 * group)
                updated.write(struct.pack("<d", fx))


def focal_result(path, row, native):
    if "error" in native:
        raise ValueError(native["error"])
    with path.open("rb") as file:
        descriptor = read_descriptor(file)
        payload = file.tell()
        ref = descriptor["reference"]
        blobs = {b["name"]: b for b in descriptor["blobs"]}
        focal = blobs["reference/intrinsics/values"]
        if focal["dtype"] != "float64" or focal["shape"][1] != 9:
            raise ValueError("invalid Ceres reference intrinsic block")
        file.seek(payload + focal["offset"])
        fx = [values[0] for values in struct.iter_unpack("<9d", file.read(focal["size"]))]
    rms, dim = ref["rmse_px"], ref["num_residuals"]
    if native["residuals"] != dim or (row and (dim != row["initial"]["residuals"] or not math.isclose(
            row["initial"]["objective"], native["initial_cost"], rel_tol=2e-6, abs_tol=1e-8))):
        raise ValueError("Ceres and CUDA used different initial costs or residual counts")
    return {"objective": 0.5 * rms * rms * dim, "objective_rms": rms, "residuals": dim,
            "fx_px": fx, "iterations": native.get("iterations"), "solver": native["linear_solver"],
            "library": native.get("library"), "threads": native["threads"], "version": native["ceres_version"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", required=True, type=Path, help="CUDA --focal-prior keep JSON")
    parser.add_argument("--off", required=True, type=Path, help="CUDA --focal-prior off JSON")
    parser.add_argument("--ceres-replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", action="append", default=[], metavar="CASE_ID",
                        help="also fix fx at several values and reoptimize the other parameters")
    args = parser.parse_args()
    keep, off = (json.loads(path.read_text()) for path in (args.keep, args.off))
    steps = keep["options"]["steps"]
    if (keep["options"]["focal_prior"], off["options"]["focal_prior"], off["options"]["steps"]) != ("keep", "off", steps):
        parser.error("expected matching step limits and keep/off focal priors")
    kept = {(r["run_id"], r["id"]): r for r in keep["cases"]}
    selected = [row for row in off["cases"] if row.get("removed_focal_priors")]
    if not selected:
        parser.error("no cases removed a focal prior")
    if set(args.profile) - {row["id"] for row in selected}:
        parser.error("profile case is outside the selected focal ablation cases")
    log_path = args.output.with_suffix(".log")
    inputs = {p.resolve() for p in [args.keep, args.off, args.ceres_replay, *(Path(row["file"]) for row in selected)]}
    if args.output.suffix != ".json" or inputs.intersection({args.output.resolve(), log_path.resolve()}):
        parser.error("expected a separate .json output and .log path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output, profiles = [], []
    with TemporaryDirectory(prefix="cba-ceres-focal-") as directory:
        root = Path(directory)
        trials = []
        for i, row in enumerate(selected):
            original = kept[row["run_id"], row["id"]]
            source = Path(row["file"]).resolve(strict=True)
            result = {key: row[key] for key in ("id", "run_id", "kind", "file")}
            output.append(result)
            for mode, metrics in (("keep", original), ("off", row)):
                destination = root / f"{i:09d}" / ("0" if mode == "keep" else "1") / "problem.isat_ba"
                destination.parent.mkdir(parents=True)
                if mode == "keep":
                    shutil.copyfile(source, destination)
                else:
                    without_focal_prior(source, destination, row["removed_focal_priors"])
                trials.append((result, mode, metrics, destination))
        for case_index, row in enumerate(selected, start=len(selected)):
            if row["id"] not in args.profile:
                continue
            free = [group for group in row["focal_lengths"] if group["free"]]
            if len(free) != 1:
                parser.error("profiling requires exactly one free focal length in the selected case")
            group, fx0 = free[0]["group"], free[0]["initial_fx_px"]
            profile = {"id": row["id"], "run_id": row["run_id"], "group": group, "initial_fx_px": fx0,
                       "samples": []}
            profiles.append(profile)
            for i, delta in enumerate((-10, -5, 0, 3, 5, 8, 10, 12, 15, 20)):
                dest = root / f"{case_index:09d}" / f"{i:09d}" / "problem.isat_ba"
                dest.parent.mkdir(parents=True)
                fx = fx0 * (1 + delta / 100)
                without_focal_prior(Path(row["file"]), dest, row["removed_focal_priors"], (group, fx))
                sample = {"id": row["id"], "fixed_fx_px": fx, "delta_percent": delta}
                profile["samples"].append(sample)
                trials.append((sample, "result", None, dest))
        print(f"Ceres focal ablation on {len(selected)} cases, max {steps} steps. Native log: {log_path}", flush=True)
        code = run_replay(args.ceres_replay, root, steps, log_path, refresh=True)
        native = list(read_replay_log(log_path))
        if len(native) != len(trials):
            parser.exit(1, f"Expected {len(trials)} Ceres results, found {len(native)}. Inspect {log_path}.\n")
        for (result, mode, metrics, destination), (case_id, measurement) in zip(trials, native):
            if case_id is not None and case_id != result["id"]:
                parser.exit(1, f"Ceres log order differs at {result['id']}. Inspect {log_path}.\n")
            try:
                result[mode] = focal_result(destination, metrics, measurement)
            except (KeyError, ValueError) as error:
                result[mode] = {"error": str(error)}

    report = {"report_version": 1, "mode": "ceres_focal", "steps": steps,
              "log": str(log_path), "ceres_replay": str(args.ceres_replay), "cases": output, "profiles": profiles}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    passed = sum(all("objective" in row[mode] for mode in ("keep", "off")) for row in output)
    profile_errors = sum("error" in sample["result"] for p in profiles for sample in p["samples"])
    print(f"Ceres focal comparisons {passed}/{len(output)} passed; JSON: {args.output}")
    return int(code != 0 or passed != len(output) or profile_errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
