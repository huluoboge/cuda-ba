#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
results_dir="benchmarks/results/209town"
focal_args=()
ceres_focal_args=()
tuning_args=()

for report in "$results_dir"/209town-focal-*.json; do
    focal_args+=(--focal-report "$report")
done
for report in "$results_dir"/209town-ceres-focal-*.json; do
    ceres_focal_args+=(--ceres-focal-report "$report")
done
for report in "$results_dir"/209town-tune-*.json; do
    tuning_args+=(--tuning-report "$report")
done

python3 benchmarks/snapshot_report.py \
    --cuda-report "$results_dir/209town-fp32-graph.json" \
    --cuda-report "$results_dir/209town-fp32-host.json" \
    --cuda-report "$results_dir/209town-fp64-graph.json" \
    --cuda-report "$results_dir/209town-fp64-host.json" \
    "${focal_args[@]}" \
    "${ceres_focal_args[@]}" \
    "${tuning_args[@]}" \
    --ceres-report "$results_dir/209town-ceres-all.json" \
    --ceres-sparse-report "$results_dir/209town-ceres-sparse.json" \
    --scaling-report "$results_dir/synthetic.json" \
    --output benchmarks/reports/209town.md
