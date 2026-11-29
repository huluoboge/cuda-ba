#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a local InsightAT replay that selects the native sparse Schur branch."""

import argparse
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--insight-build", required=True, type=Path,
                        help="existing InsightAT Unix Makefiles build containing isat_ba_replay")
    parser.add_argument("--output", required=True, type=Path, help="path for the new executable")
    args = parser.parse_args()
    build = args.insight_build.resolve(strict=True)
    output = args.output.resolve()
    if output == build / "isat_ba_replay":
        parser.error("choose a separate output for the sparse replay executable")

    cache = (build / "CMakeCache.txt").read_text().splitlines()
    source_root = Path(next(line.split("=", 1)[1] for line in cache
                            if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL=")))
    workdir = build / "src/cli"
    target = workdir / "CMakeFiles/isat_ba_replay.dir"
    link = shlex.split((target / "link.txt").read_text())
    flags = {}
    for line in (target / "flags.make").read_text().splitlines():
        name, sep, value = line.partition(" =")
        if sep:
            flags[name] = shlex.split(value)
    source = (source_root / "src/cli/isat_ba_replay.cpp").read_text()
    anchor = "    apply_ba_problem(problem, &input);"
    if source.count(anchor) != 1:
        parser.error("the InsightAT replay source changed around the BA input setup")
    source = source.replace(anchor, anchor + "\n    input.solver_dense_schur_max_variable_cams = 1;")
    objects = [i for i, arg in enumerate(link) if arg.endswith("/isat_ba_replay.cpp.o")]
    if len(objects) != 1:
        parser.error("expected to find the replay object in the InsightAT link command")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="insight-sparse-", dir=output.parent) as tmp:
        new_source = Path(tmp) / "isat_ba_replay.cpp"
        new_object = new_source.with_suffix(".cpp.o")
        new_binary = Path(tmp) / "isat_ba_replay"
        new_source.write_text(source)
        subprocess.run([link[0], *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"],
                        "-c", str(new_source), "-o", str(new_object)], cwd=workdir, check=True)
        link[objects[0]] = str(new_object)
        link[link.index("-o") + 1] = str(new_binary)
        subprocess.run(link, cwd=workdir, check=True)
        new_binary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
