# 209town benchmark results

This directory stores the machine-readable results and raw logs used to
generate the published technical report. The source BA snapshots are
distributed separately; see the [209town data README](../../data/209town/README.md)
for the GitHub Release download and extraction instructions.

The data includes four CUDA Schur reports (FP32/FP64 × Host/Graph), focal-prior ablations, Ceres comparisons, PCG tuning reports, the synthetic scale sweep, and the corresponding raw console logs. InsightAT's `isat_ba_replay` executable is not included; its version, selected solver backend, and thread count are recorded in the Ceres results and logs. The 4,800-camera SuiteSparse result is intentionally recorded as incomplete in `synthetic.json`; its run log contains no completed solver result because the run was stopped under host memory pressure.

Regenerate the Markdown and all charts from these checked-in result files with:

```sh
./benchmarks/regenerate_209town_report.sh
```

The report is [`benchmarks/reports/209town.md`](../../reports/209town.md); its
chart assets are in `benchmarks/reports/209town-assets/`. Build products remain
under `build/` and are not report inputs.
