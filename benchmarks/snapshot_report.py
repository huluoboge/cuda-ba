#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render InsightAT BA benchmark JSON reports as Markdown with distribution charts."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np


KIND = {"two_view": "两视图", "global": "全局", "local": "局部", "fixed_pose_points": "固定相机逐点精化"}
KIND_DESCRIPTION = {
    "two_view": "重建初始化时，用候选的两张影像调整相对位姿和共同观测的三维点。",
    "global": "对当前已加入重建的场景做整体调整，优化可动位姿、三维点和允许变化的内参。",
    "local": "只调整局部窗口内的可动相机和相关三维点，窗口内的其他相机提供固定约束。",
    "fixed_pose_points": "固定所有相机位姿和内参，只优化三维点坐标。",
}
COLORS = ("#1666a1", "#bf5b18", "#28846f", "#7c568b")
CERES_COLOR = "#504c49"
SCALING_SOLVERS = {
    "cuda_joint_schur": ("CUDA Schur FP32 Graph", COLORS[0]),
    "cuda_joint_full": ("CUDA Full FP32 Graph", COLORS[1]),
    "ceres_cudss_joint": ("Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS)", CERES_COLOR),
    "ceres_sparse-schur-cudss": ("Ceres SPARSE_SCHUR + CUDA_SPARSE (cuDSS)", CERES_COLOR),
    "ceres_dense-schur-cuda": ("Ceres DENSE_SCHUR + CUDA dense Cholesky", "#c69214"),
    "ceres_sparse-schur-suitesparse": ("Ceres SPARSE_SCHUR + SuiteSparse Cholesky", "#a4475c"),
    "ceres_iterative-schur-jacobi": ("Ceres ITERATIVE_SCHUR + SCHUR_JACOBI PCG", "#4e78a0"),
}


def load(path):
    with path.open() as file:
        return json.load(file)


def case_key(row):
    return row.get("run_id", ""), row["id"]


def link(path, output, label=None):
    return f"[{label or path.name}]({quote(os.path.relpath(path, output.parent))})"


def cuda_label(report):
    options = report["options"]
    linear = "Schur" if options["linear"] == "schur" else "Full"
    return f"CUDA {linear} {options['precision'].upper()} {options['cg_control'].title()}"


def timed_cases(report):
    return [row for row in report["cases"]
            if row.get("timing") and row["timing"]["median_ms"] > 0]


def latency(row):
    return row["timing"]["median_ms"]


def spearman_rho(left, right):
    """Spearman rank correlation with average ranks for tied values."""
    if len(left) != len(right) or len(left) < 2:
        return None

    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        output = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            rank = (start + end - 1) / 2
            for position in range(start, end):
                output[order[position]] = rank
            start = end
        return output

    a, b = ranks(left), ranks(right)
    correlation = np.corrcoef(a, b)[0, 1]
    return float(correlation) if np.isfinite(correlation) else None


def comparison(ceres, cuda):
    return [(row, ceres[case_key(row)]) for row in cuda
            if row["status"] == "passed" and case_key(row) in ceres]


def cuda_pair_comparison(left, right):
    right_by_key = {case_key(row): row for row in right["cases"]
                    if row.get("status") == "passed" and row.get("timing")}
    return [(row, right_by_key[case_key(row)]) for row in left["cases"]
            if row.get("status") == "passed" and row.get("timing")
            and case_key(row) in right_by_key]


def cuda_pair_rows(left, right):
    pairs = cuda_pair_comparison(left, right)
    if not pairs:
        return []
    rows = []
    for kind in ["全部", *(kind for kind in KIND if any(a["kind"] == kind for a, _ in pairs))]:
        group = pairs if kind == "全部" else [(a, b) for a, b in pairs if a["kind"] == kind]
        left_ms, right_ms = [latency(a) for a, _ in group], [latency(b) for _, b in group]
        ratios = [a / b for a, b in zip(left_ms, right_ms)]
        objective_deltas = [100 * (b["final"]["objective"] / a["final"]["objective"] - 1)
                            for a, b in group if a.get("final", {}).get("objective", 0) > 0]
        rows.append([KIND.get(kind, "全部"), str(len(group)), f"{median(left_ms):.2f}",
                     f"{median(right_ms):.2f}", f"{median(ratios):.3f}×",
                     f"{np.percentile(objective_deltas, 50):+.6f}%" if objective_deltas else "—"])
    return rows


def ceres_configuration(row):
    return "、".join(sorted({f"{trial['linear_solver']} / {trial.get('library', '未记录')} / "
                             f"{trial['threads']} CPU 线程" for trial in row["samples"]}))


def describe(values):
    p50, p90, p95 = np.percentile(values, [50, 90, 95])
    return f"P50 **{p50:.2f}**、P90 **{p90:.2f}**、P95 **{p95:.2f}**"


def markdown_table(headers, rows):
    def cells(values):
        return "| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in values) + " |"

    return [cells(headers), cells(["---"] * len(headers)), *(cells(row) for row in rows)]


def timing_figure(reports, ceres, path):
    fig, grid = plt.subplots(2, 2, figsize=(12, 8.0), layout="constrained")
    images, points, histogram, matched = grid.flat
    distributions, matched_distributions = [], []
    for i, report in enumerate(reports):
        color = COLORS[i % len(COLORS)]
        rows = timed_cases(report)
        label = cuda_label(report)
        times = [latency(r) for r in rows]
        for ax, key in ((images, "poses"), (points, "points")):
            ax.scatter([r["capabilities"][key] for r in rows], times, s=14, alpha=.52, color=color,
                       edgecolors="none", label=f"{label} (n={len(rows)})")
        if times:
            distributions.append((times, label, color))

    if ceres:
        common = set(ceres)
        for report in reports:
            common.intersection_update(case_key(r) for r in timed_cases(report) if r["status"] == "passed")
        for i, report in enumerate(reports):
            rows = [r for r in timed_cases(report) if case_key(r) in common]
            if rows:
                matched_distributions.append(([latency(r) for r in rows], cuda_label(report), COLORS[i % len(COLORS)]))
        dimensions = {case_key(r): r["capabilities"] for report in reports for r in timed_cases(report)}
        plotted_ceres = [row for key, row in ceres.items() if key in dimensions]
        for ax, name in ((images, "poses"), (points, "points")):
            ax.scatter([dimensions[case_key(row)][name] for row in plotted_ceres],
                       [row["median_ms"] for row in plotted_ceres], s=25, marker="D",
                       facecolors="none", edgecolors=CERES_COLOR, label=f"InsightAT Ceres (n={len(plotted_ceres)})")
        if common:
            matched_distributions.append(([ceres[key]["median_ms"] for key in common], "InsightAT Ceres", CERES_COLOR))

    for ax, title, xlabel in ((images, "Latency by image count", "Images (poses in snapshot)"),
                               (points, "Latency by point count", "3D points in snapshot")):
        ax.set(title=title, xlabel=xlabel, ylabel="Snapshot median (ms)", xscale="log", yscale="log")
        ax.grid(alpha=.18, which="major")
        ax.legend(fontsize=8)
    for ax, data, title in ((histogram, distributions, "CUDA latency · all timed snapshots"),
                             (matched, matched_distributions, "Latency · same snapshots on both solvers")):
        if not data:
            ax.remove()
            continue
        values = [v for times, _, _ in data for v in times]
        lower, upper = min(values) * .95, max(values) * 1.05
        bins = np.geomspace(lower, upper, 24)
        for times, label, color in data:
            ax.hist(times, bins=bins, weights=np.full(len(times), 100 / len(times)),
                    histtype="step", linewidth=1.9, color=color, label=f"{label} (n={len(times)})")
        ax.set(title=title, xlabel="Snapshot median (ms)", ylabel="Snapshots per bin (%)", xscale="log")
        ax.grid(axis="y", alpha=.18)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def size_groups(rows):
    rows = sorted(rows, key=lambda r: (r["capabilities"]["observations"], case_key(r)))
    return [rows[i * len(rows) // 4:(i + 1) * len(rows) // 4] for i in range(4)]


def global_image_scaling(result, report, ceres, sparse, assets, output):
    rows = [row for row in timed_cases(report) if row["kind"] == "global" and row["status"] == "passed"]
    if not rows:
        return
    rows.sort(key=lambda row: (row["capabilities"]["poses"], case_key(row)))
    image_counts = [row["capabilities"]["poses"] for row in rows]
    pairs = comparison(ceres, rows)
    sparse_pairs = comparison(sparse, rows)
    path = assets / "global_by_images.png"
    fig, axes = plt.subplots(1, 2 if pairs else 1, figsize=(11 if pairs else 6, 4.2),
                             layout="constrained", squeeze=False)
    time_ax = axes[0, 0]
    time_ax.scatter(image_counts, [latency(row) for row in rows], s=19, alpha=.65,
                    color=COLORS[0], label=cuda_label(report))
    if pairs:
        paired_images = [row["capabilities"]["poses"] for row, _ in pairs]
        time_ax.scatter(paired_images, [ref["median_ms"] for _, ref in pairs], s=22,
                        marker="D", facecolors="none", edgecolors=CERES_COLOR, alpha=.65, label="Default InsightAT Ceres")
        ratio_ax = axes[0, 1]
        ratio_ax.scatter(paired_images, [ref["median_ms"] / latency(row) for row, ref in pairs],
                         color=COLORS[2], s=19, alpha=.65, label="Default InsightAT Ceres")
        if sparse_pairs:
            sparse_images = [row["capabilities"]["poses"] for row, _ in sparse_pairs]
            sparse_times = [ref["median_ms"] for _, ref in sparse_pairs]
            label = "InsightAT Ceres Sparse Schur + cuDSS"
            time_ax.scatter(sparse_images, sparse_times, s=26, marker="^", color=COLORS[1], alpha=.75, label=label)
            ratio_ax.scatter(sparse_images, [ms / latency(row) for ms, (row, _) in zip(sparse_times, sparse_pairs)],
                             color=COLORS[1], s=26, marker="^", alpha=.75, label=label)
            ratio_ax.legend(fontsize=8)
        ratio_ax.axhline(1, color="#777777", linewidth=.8)
        ratio_ax.set(title="Matched global BA", xlabel="Images per snapshot", ylabel="Ceres / cuda-ba time (×)", yscale="log")
        ratio_ax.grid(alpha=.2)
    time_ax.set(title="Global BA latency", xlabel="Images per snapshot", ylabel="Median solve time (ms)", yscale="log")
    ticks = [value for value in (10, 30, 50, 80, 100, 140, 180, 209)
             if image_counts[0] <= value <= image_counts[-1]]
    if ticks:
        for ax in axes.flat:
            ax.set_xticks(ticks)
    time_ax.grid(alpha=.2)
    time_ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)

    # Image count alone hides variation in the number of tracks, observations,
    # initialization quality, and accepted/rejected LM steps. Keep every call
    # visible, then overlay equal-population medians to show the broad trend.
    observation_path = assets / "global_by_observations.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    time_ax, ratio_ax = axes
    ordered_pairs = sorted(pairs, key=lambda item: item[0]["capabilities"]["observations"])
    bin_indices = np.array_split(np.arange(len(ordered_pairs)), min(8, len(ordered_pairs)))
    bins = [[ordered_pairs[index] for index in indices] for indices in bin_indices if len(indices)]

    def band(ax, x_values, samples, color, label):
        if not samples:
            return
        order = np.argsort(x_values)
        x_values = np.asarray(x_values)[order]
        values = [samples[i] for i in order]
        p10 = [np.percentile(group, 10) for group in values]
        p50 = [np.percentile(group, 50) for group in values]
        p90 = [np.percentile(group, 90) for group in values]
        ax.plot(x_values, p50, "o-", color=color, linewidth=1.5, markersize=4,
                label=f"{label} binned P50")
        ax.fill_between(x_values, p10, p90, color=color, alpha=.12, linewidth=0)

    cuda_x = [row["capabilities"]["observations"] for row, _ in pairs]
    cuda_y = [latency(row) for row, _ in pairs]
    ceres_y = [ref["median_ms"] for _, ref in pairs]
    time_ax.scatter(cuda_x, cuda_y, s=16, alpha=.30, color=COLORS[0], label=cuda_label(report))
    time_ax.scatter(cuda_x, ceres_y, s=18, alpha=.30, marker="D", color=CERES_COLOR,
                    label="Default InsightAT Ceres")
    bin_x = [median(row["capabilities"]["observations"] for row, _ in group) for group in bins]
    band(time_ax, bin_x, [[latency(row) for row, _ in group] for group in bins],
         COLORS[0], "cuda-ba")
    band(time_ax, bin_x, [[ref["median_ms"] for _, ref in group] for group in bins],
         CERES_COLOR, "Ceres")

    default_ratios = [ref["median_ms"] / latency(row) for row, ref in pairs]
    ratio_ax.scatter(cuda_x, default_ratios, s=16, alpha=.30, color=COLORS[2],
                     label="Default InsightAT Ceres")
    band(ratio_ax, bin_x, [[ref["median_ms"] / latency(row) for row, ref in group]
                           for group in bins], COLORS[2], "Default Ceres / CUDA")
    sparse_x = [row["capabilities"]["observations"] for row, _ in sparse_pairs]
    sparse_ratios = [ref["median_ms"] / latency(row) for row, ref in sparse_pairs]
    if sparse_pairs:
        ratio_ax.scatter(sparse_x, sparse_ratios, s=25, alpha=.75, marker="^", color=COLORS[1],
                         label="Sparse Ceres/cuDSS (paired subset)")
        time_ax.scatter(sparse_x, [ref["median_ms"] for _, ref in sparse_pairs], s=25,
                        alpha=.75, marker="^", color=COLORS[1], label="Sparse Ceres/cuDSS")
    ratio_ax.axhline(1, color="#777777", linewidth=.8)
    time_ax.set(title="Global BA latency by observations", xlabel="Observations per snapshot",
                ylabel="Median solve time (ms)", xscale="log", yscale="log")
    ratio_ax.set(title="Per-snapshot matched time ratio", xlabel="Observations per snapshot",
                 ylabel="Ceres / cuda-ba time (×)", xscale="log", yscale="log")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(observation_path, dpi=160)
    plt.close(fig)

    result.extend(["", "### 全局 BA 按影像数分档", "",
                   f"纳入 {len(rows)} 个成功完成的全局 BA 快照，覆盖 {len(set(image_counts))} 种影像规模"
                   f"（{image_counts[0]}–{image_counts[-1]} 张）。图上每个点对应一次 BA 调用。"
                   "同一影像数可能对应多次调用，各次调用的初值、点数、观测和收敛步数可以不同。", "",
                   f"![全局 BA 按影像数的耗时分布]({quote(os.path.relpath(path, output.parent))})", "",
                   "表中的点数和观测数是各档快照的中位数。两边耗时列使用同一批成功完成的快照，Ceres 列取默认回放的结果。"
                   "样本较少时，P90 主要反映这几次调用的耗时范围。", ""])
    headers = ["影像数区间", "全局 BA 快照数", "三维点中位数", "观测中位数",
               "双方均完成的快照数", "cuda-ba P50 / P90 (ms)", "Ceres P50 / P90 (ms)", "逐快照 Ceres / cuda-ba 耗时比 P50"]
    table_rows = []
    bounds = [1, 10, 20, 30, 50, 80, 100, 140, 180, 200, 209, 210]
    if image_counts[-1] >= bounds[-1]:
        bounds.append(image_counts[-1] + 1)
    for lo, hi in zip(bounds, bounds[1:]):
        if lo > image_counts[-1]:
            break
        group = [row for row in rows if lo <= row["capabilities"]["poses"] < hi]
        label = f"{lo}–{hi - 1}" if hi - lo > 1 else str(lo)
        if not group:
            table_rows.append([label, 0, "—", "—", 0, "—", "—", "—"])
            continue
        matched = comparison(ceres, group)
        present_sizes = sorted({row["capabilities"]["poses"] for row in group})
        if len(present_sizes) == 1 and hi - lo > 1:
            label += f"（实际均为 {present_sizes[0]}）"
        points = median(row["capabilities"]["points"] for row in group)
        observations = median(row["capabilities"]["observations"] for row in group)
        cuda_times = [latency(row) for row, _ in matched] if ceres else [latency(row) for row in group]
        ref_times = [ref["median_ms"] for _, ref in matched]
        cuda_stats = " / ".join(f"{value:,.2f}" for value in np.percentile(cuda_times, [50, 90])) if cuda_times else "—"
        ref_stats = " / ".join(f"{value:,.2f}" for value in np.percentile(ref_times, [50, 90])) if ref_times else "—"
        speed = f"{median(ref / cuda for ref, cuda in zip(ref_times, cuda_times)):.2f}×" if matched else "—"
        table_rows.append([label, len(group), f"{points:,.0f}", f"{observations:,.0f}",
                           len(matched), cuda_stats, ref_stats, speed])
    result.extend(markdown_table(headers, table_rows))

    result.extend(["", "#### 全局 BA：每次调用的观测规模与耗时", "",
                   f"![全局 BA 按观测数的逐例耗时与加速比]({quote(os.path.relpath(observation_path, output.parent))})", "",
                   "左图每个散点是一条双方都完成的全局 BA 快照；实线按观测数排序后分成 8 个等样本组，"
                   "标出组内 P50，阴影为 P10–P90。右图是同一快照的 Ceres / cuda-ba 耗时比。"
                   "三角点只覆盖成功完成稀疏后端回放的配对子集。", ""])
    quantile_rows = []
    for index, group in enumerate(bins, 1):
        obs = [row["capabilities"]["observations"] for row, _ in group]
        cuda_times = [latency(row) for row, _ in group]
        ceres_times = [ref["median_ms"] for _, ref in group]
        ratios = [ref["median_ms"] / latency(row) for row, ref in group]
        quantile_rows.append([
            f"Q{index}: {min(obs):,}–{max(obs):,}", len(group),
            f"{median(row['capabilities']['poses'] for row, _ in group):,.0f}",
            f"{median(row['capabilities']['points'] for row, _ in group):,.0f}",
            " / ".join(f"{value:,.2f}" for value in np.percentile(cuda_times, [50, 90])),
            " / ".join(f"{value:,.2f}" for value in np.percentile(ceres_times, [50, 90])),
            f"{median(ratios):.2f}×",
        ])
    result.extend(markdown_table(["观测数等样本分组", "快照数", "影像数 P50", "点数 P50",
                                  "cuda-ba P50 / P90 (ms)", "Ceres P50 / P90 (ms)",
                                  "逐快照 Ceres / cuda-ba 比值 P50"], quantile_rows))
    all_ratios = [ref["median_ms"] / latency(row) for row, ref in pairs]
    bucket_ratios = [median(ref["median_ms"] / latency(row) for row, ref in group)
                     for group in bins]
    result.extend(["", f"全部 {len(pairs)} 个配对全局快照的逐例 Ceres / cuda-ba 比值 P50 为 "
                   f"**{median(all_ratios):.2f}×**（P10–P90："
                   f"{np.percentile(all_ratios, 10):.2f}–{np.percentile(all_ratios, 90):.2f}×）。"
                   f"按观测数分组的 P50 比值为 {min(bucket_ratios):.2f}–{max(bucket_ratios):.2f}×，"
                   "并不随观测数单调增长。", "",
                   "同一观测规模内仍有明显离散，说明观测数不是完整的复杂度刻画。"
                   "快照记录了初始残差、LM 步数和 PCG 次数，可用于进一步解释难例；"
                   "当前快照指标没有直接给出独立的外点计数，因此不能把耗时离散单独归因于外点。", ""])
    feature_rows = [
        ("影像数", [row["capabilities"]["poses"] for row, _ in pairs]),
        ("三维点数", [row["capabilities"]["points"] for row, _ in pairs]),
        ("观测数", [row["capabilities"]["observations"] for row, _ in pairs]),
        ("初始像素 RMSE", [row["initial"]["pixel_rmse"] for row, _ in pairs]),
        ("CUDA LM 尝试步数", [row["solver"]["attempted_steps"] for row, _ in pairs]),
        ("CUDA 累计 PCG 迭代数", [row["solver"]["cg_iterations"] for row, _ in pairs]),
        ("Ceres LM 迭代数", [median(sample["iterations"] for sample in ref["samples"])
                            for _, ref in pairs]),
    ]
    cuda_times = [latency(row) for row, _ in pairs]
    ceres_times = [ref["median_ms"] for _, ref in pairs]
    ratio_values = [ref / cuda for ref, cuda in zip(ceres_times, cuda_times)]
    correlation_rows = []
    for label, values in feature_rows:
        columns = [spearman_rho(values, cuda_times), spearman_rho(values, ceres_times),
                   spearman_rho(values, ratio_values)]
        correlation_rows.append([label] + [f"{value:+.2f}" if value is not None else "—"
                                           for value in columns])
    result.extend(["", "#### 速度差异与问题规模 / 求解工作量的关系", "",
                   "下表给出 248 个配对全局快照的 Spearman 秩相关系数 ρ。正值表示指标越大，耗时或耗时比通常越大；"
                   "这是相关性描述，不代表该指标单独造成了耗时变化。", ""])
    result.extend(markdown_table(["快照指标", "与 CUDA 耗时 ρ", "与 Ceres 耗时 ρ",
                                  "与 Ceres / CUDA 比值 ρ"], correlation_rows))
    result.extend(["", "CUDA 耗时与累计 PCG 次数的相关性高于与影像数或观测数的相关性，"
                   "说明求解工作量是这批真实任务速度离散的重要解释变量。初始像素 RMSE 只能部分描述初值难度，"
                   "不能替代外点数量或几何可观测性分析。", ""])

    if sparse_pairs:
        result.extend(["", "### 原生 Ceres 稠密与稀疏后端对照", "",
                       "两次回放调用同一个 InsightAT BA 求解库，使用同一个快照和相同的计时设置。"
                       "稀疏版将切换门限设为 1，让全局 BA 进入 InsightAT 的 `SPARSE_SCHUR` 路径。"
                       "只有日志在每次运行都确认 `SPARSE_SCHUR / CUDA_SPARSE` 的快照才进入这张表。"
                       "比值定义为同一快照的默认 Ceres 耗时 / 稀疏 Ceres 耗时；大于 1 表示稀疏路径较快，小于 1 表示默认路径较快。", ""])
        table_rows = []
        cost_differences = []
        for lo, hi in zip(bounds, bounds[1:]):
            group = [(row, ceres[case_key(row)], ref) for row, ref in sparse_pairs
                     if lo <= row["capabilities"]["poses"] < hi and case_key(row) in ceres]
            if not group:
                continue
            for _, dense, ref in group:
                dense_rms = median(trial["objective_rms"] for trial in dense["samples"])
                sparse_rms = median(trial["objective_rms"] for trial in ref["samples"])
                if dense_rms > 0:
                    cost_differences.append(100 * ((sparse_rms / dense_rms) ** 2 - 1))
            label = f"{lo}–{hi - 1}" if hi - lo > 1 else str(lo)
            table_rows.append([label, len(group), f"{median(latency(row) for row, _, _ in group):,.2f}",
                               f"{median(dense['median_ms'] for _, dense, _ in group):,.2f}",
                               f"{median(ref['median_ms'] for _, _, ref in group):,.2f}",
                               f"{median(dense['median_ms'] / ref['median_ms'] for _, dense, ref in group):.2f}×"])
        result.extend(markdown_table(["影像数区间", "三方均完成的快照数", "cuda-ba P50 (ms)",
                                      "默认 Ceres P50 (ms)", "稀疏 Ceres/cuDSS P50 (ms)",
                                      "逐快照默认 Ceres / 稀疏 Ceres 耗时比 P50"], table_rows))
        if cost_differences:
            if max(abs(difference) for difference in cost_differences) == 0:
                result.extend(["", "同一输入上的稀疏与默认路径达到相同的最终目标函数值，比较精度以 Ceres 日志为准。"])
            else:
                result.extend(["", f"从 Ceres 日志换算，稀疏路径的最终目标函数相对默认路径的差在 "
                               f"{min(cost_differences):+.4f}% 到 {max(cost_differences):+.4f}% 之间。"])

    late = [row for row in rows if row["capabilities"]["poses"] >= 200]
    if not late:
        return
    free_poses = {row["capabilities"]["poses"] - row["capabilities"]["fixed_poses"] for row in late}
    free_pose_note = f"每次有 {next(iter(free_poses)):,} 个可调整的相机位姿。" if len(free_poses) == 1 else ""
    result.extend(["", "### 200 张影像及以上的全局 BA 明细", "",
                   f"本段共 {len(late)} 次全局 BA 调用。{free_pose_note}"
                   "表中记录每个快照的实际规模与 Ceres 日志中的后端。", ""])
    table_rows = []
    for row in late:
        sizes = row["capabilities"]
        ref = ceres.get(case_key(row))
        sparse_ref = sparse.get(case_key(row))
        values = [f"`{row['id']}`", f"{sizes['poses']:,}", f"{sizes['points']:,}", f"{sizes['observations']:,}",
                  f"{latency(row):,.2f}", f"{ref['median_ms']:,.2f}" if ref else "—"]
        if sparse:
            values.append(f"{sparse_ref['median_ms']:,.2f}" if sparse_ref else "—")
        values.append(ceres_configuration(ref) if ref else "—")
        table_rows.append(values)
    headers = ["快照编号", "影像数", "三维点数", "观测数", "cuda-ba (ms)", "默认 Ceres (ms)"]
    if sparse:
        headers.append("稀疏 Ceres/cuDSS (ms)")
    result.extend(markdown_table([*headers, "默认 Ceres 实际配置"], table_rows))
    if len(late) > 1:
        fastest = min(late, key=latency)
        slowest = max(late, key=latency)
        a, b = fastest["solver"], slowest["solver"]
        if fastest["capabilities"]["poses"] == slowest["capabilities"]["poses"]:
            lm_limit = report["options"]["steps"]
            at_limit = sum(row["solver"]["attempted_steps"] >= lm_limit for row in late)
            result.extend(["", f"同为 {fastest['capabilities']['poses']} 张影像，cuda-ba 耗时从 "
                           f"{latency(fastest):.2f} ms（`{fastest['id']}`）到 {latency(slowest):.2f} ms（`{slowest['id']}`）。"
                           f"这两次求解分别尝试 {a['attempted_steps']} 和 {b['attempted_steps']} 个 LM 步，"
                           f"累计执行 {a['cg_iterations']} 和 {b['cg_iterations']} 次 PCG。"
                           f"这组快照中有 {at_limit} 次 cuda-ba 求解用满 {lm_limit} 步预算。"])


def real_scaling(result, report, ceres, sparse, assets, output):
    by_kind = defaultdict(list)
    for row in timed_cases(report):
        if row["status"] == "passed":
            by_kind[row["kind"]].append(row)
    groups = [(kind, size_groups(by_kind[kind])) for kind in KIND if len(by_kind[kind]) >= 4]
    if not groups:
        return
    path = assets / "scaling_real.png"
    fig, axes = plt.subplots(1, len(groups), figsize=(4.7 * len(groups), 4.4), layout="constrained", squeeze=False)
    result.extend(["", "## 5. 209town 真实快照的规模分布", "",
                   f"以下两种分档使用 **{cuda_label(report)}** 和 InsightAT 原生 Ceres 的回放结果。"])
    global_image_scaling(result, report, ceres, sparse, assets, output)
    result.extend(["", "### 各类任务按观测数分档", "",
                   "每种 BA 任务按观测数分为四个快照数接近的档。表中影像数、点数和观测数是每档的中位规模。"
                   "CUDA 耗时分位数按该档所有成功完成的快照统计。Ceres 耗时使用双方都完成的快照。", "",
                   f"![真实快照的规模与耗时]({quote(os.path.relpath(path, output.parent))})", ""])
    labels = {"global": "Global BA", "local": "Local BA", "fixed_pose_points": "Fixed-camera point refinement"}
    for ax, (kind, bins) in zip(axes.flat, groups):
        x = [median(r["capabilities"]["observations"] for r in b) for b in bins]
        p50 = [median(latency(r) for r in b) for b in bins]
        p90 = [float(np.percentile([latency(r) for r in b], 90)) for b in bins]
        ax.plot(x, p50, "o-", color=COLORS[0], label="CUDA P50 · all")
        ax.plot(x, p90, "o--", color=COLORS[0], alpha=.66, label="CUDA P90 · all")
        paired_bins = [comparison(ceres, b) for b in bins]
        matched = [(median(r["capabilities"]["observations"] for r, _ in b),
                    median(latency(r) for r, _ in b), median(c["median_ms"] for _, c in b))
                   for b in paired_bins if b]
        if matched:
            px, gpu, ref = zip(*matched)
            ax.plot(px, gpu, "s:", color=COLORS[2], label="CUDA P50 · paired")
            ax.plot(px, ref, "D:", color=CERES_COLOR, label="Ceres P50 · paired")
        ax.set(title=labels.get(kind, kind), xlabel="Observations per snapshot", ylabel="Latency (ms)",
               xscale="log", yscale="log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

        result.extend([f"#### {KIND.get(kind, kind)}", ""])
        table_rows = []
        for b, obs, med, tail, pairs in zip(bins, x, p50, p90, paired_bins):
            memory = median(r["solver"]["device_buffer_bytes"] / 2**20 for r in b)
            poses = median(r["capabilities"]["poses"] for r in b)
            points_count = median(r["capabilities"]["points"] for r in b)
            cg = median(r["solver"]["cg_iterations"] for r in b)
            table_rows.append([
                f"{obs:,.0f}", str(len(b)), f"{poses:,.0f} / {points_count:,.0f}",
                f"{med:.2f} / {tail:.2f}", f"{memory:.2f}", f"{cg:.0f}",
                f"{len(pairs)} / {median(c['median_ms'] for _, c in pairs):.2f}" if pairs else "0 / —",
            ])
        result.extend(markdown_table(
            ["档内观测中位数", "BA 快照数", "影像 / 点中位数", "CUDA P50 / P90 (ms)",
             "设备缓冲 P50 (MiB)", "PCG 次数 P50", "Ceres 快照数 / P50 (ms)"], table_rows))
        result.append("")
        result.extend(["", f"从最小档到最大档，观测数中位数增至 **{x[-1] / x[0]:.2f}×**，"
                       f"CUDA P50 耗时为原来的 **{p50[-1] / p50[0]:.2f}×**。", ""])
        biggest = bins[-1][-1]
        top = (f"观测最多的是 `{biggest['id']}`，{biggest['capabilities']['observations']:,} 条，"
               f"CUDA 耗时 **{latency(biggest):.2f} ms**。")
        if case_key(biggest) in ceres:
            top += f"这个快照的 Ceres 耗时 **{ceres[case_key(biggest)]['median_ms']:,.2f} ms**。"
        result.extend([top, ""])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    result.extend(["共视结构、固定变量数和初值质量随快照变化，因此同一规模也会有不同耗时。", ""])


def synthetic_scaling(result, report, assets, output):
    rows = sorted((r for r in report["cases"] if r.get("observations") and r["solvers"]),
                  key=lambda r: r["observations"])
    if not rows:
        raise ValueError("synthetic scaling report contains no measured sizes")
    path = assets / "scaling_synthetic.png"
    options = dict(zip(report["options"][::2], report["options"][1::2]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    duration, memory = axes
    for name in report["expected_solvers"]:
        label, color = SCALING_SOLVERS[name]
        cases = [(r["observations"], r["solvers"][name]) for r in rows if name in r["solvers"]]
        if not cases:
            continue
        x, measurements = zip(*cases)
        y = [r["median_ms"] for r in measurements]
        duration.plot(x, y, "o-", color=color, label=label)
        duration.fill_between(x, [r["min_ms"] for r in measurements],
                              [r["max_ms"] for r in measurements], alpha=.12, color=color)
        device = [(obs, r["device_buffers_mib"]) for obs, r in cases if r.get("device_buffers_mib", 0) > 0]
        if device:
            memory.plot(*zip(*device), "o-", color=color, label=label)
    for ax, title, unit in ((duration, "Solve time", "Median latency (ms)"),
                            (memory, "CUDA solver buffers", "Device buffers (MiB)")):
        ax.set(title=title, xlabel="Reprojection observations", ylabel=unit, xscale="log", yscale="log")
        ax.grid(alpha=.2)
        counts = sorted({r["observations"] for r in rows})
        if len(counts) <= 7:
            ax.set_xticks(counts, labels=[f"{obs / 1e6:g}M" for obs in counts])
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.lines:
            ax.legend(fontsize=7)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    options_text = (f"每条路径预热 {options['--warmup']} 次、计时 {options['--repeats']} 次，"
                    f"LM 步数上限 {options['--steps']}。Ceres 使用 {options['--threads']} 个 CPU 线程，"
                    "所有求解器使用同一生成初值、观测、噪声与平方损失。")
    single_measurements = [(row["cameras"], SCALING_SOLVERS[name][0])
                           for row in rows for name, measurement in row["solvers"].items()
                           if measurement.get("timing_samples", int(options["--repeats"])) == 1]
    if single_measurements:
        tiers = sorted({cameras for cameras, _ in single_measurements})
        options_text += (f"{', '.join(f'{tier:,}' for tier in tiers)} 相机档的单次补测以 n=1 标注，"
                         "不作为三次计时的 P50 分布估计。")
    result.extend(["", "## 6. 合成数据压力测试：Brown BA 规模扩展", "",
                   f"这是单独生成的合成负载；209town 实际有 209 张影像。此测试从相机数 / 点数 "
                   f"{rows[0]['cameras']:,} / {rows[0]['points']:,} 扩展到 "
                   f"{rows[-1]['cameras']:,} / {rows[-1]['points']:,}，每点 {options['--track']} 条观测，"
                   f"种子 {options['--seed']}，像素噪声 σ={options['--noise']} px，两组共享内参，平方损失。"
                   f"{options_text}相机数 / 点数逐档增加，每个点关联指定数量的相机观测。", "",
                   f"![受控规模实验的耗时和设备缓冲]({quote(os.path.relpath(path, output.parent))})", "",
                   "耗时包含参数打包、构建求解器输入、求解和写回，范围由计时样本最小值和最大值给出；单元格中的 n 是该 P50 的重复计时数。"
                   "设备缓冲图使用 CUDA 求解器自报分配量；Ceres 曲线均为 CPU/GPU 后端实际计时。", "",
                   "**Ceres 配置均显式指定，不读取 InsightAT 的运行时默认值。** "
                   "所有 Ceres 路径使用自动微分、double 参数、LM、函数/梯度/参数容差 "
                   "1e−8 / 1e−12 / 1e−12、每线性步最多 100 次内迭代、η=0.1。"
                   "`DENSE_SCHUR + CUDA` 对约化 Schur 系统做 GPU 稠密 Cholesky；"
                   "`SPARSE_SCHUR + CUDA_SPARSE` 用 cuDSS 做稀疏 Cholesky；"
                   "`SPARSE_SCHUR + SuiteSparse` 用 CPU CHOLMOD 做稀疏 Cholesky；"
                   "`ITERATIVE_SCHUR + SCHUR_JACOBI` 用 Ceres PCG 和 Schur-Jacobi 预条件器。"
                   "稠密/稀疏 Schur 路径本身都是直接 Cholesky 求解，cuDSS 只用于此处的稀疏配置。", ""])
    ceres_names = [name for name in report["expected_solvers"] if name.startswith("ceres_")]
    table_rows = []
    for row in rows:
        cells = [f"{row['cameras']:,}", f"{row['points']:,}", f"{row['observations']:,}"]
        for name in report["expected_solvers"]:
            measurement = row["solvers"].get(name)
            samples = measurement.get("timing_samples", int(options["--repeats"])) if measurement else None
            cells.append(f"{measurement['median_ms']:,.1f} (n={samples})" if measurement else "—")
        rmses = [m["rmse_px"] for m in row["solvers"].values()]
        rmse_bounds = [f"{value:.6f}" for value in (min(rmses), max(rmses))]
        schur = row["solvers"].get("cuda_joint_schur")
        measured_ceres = [(name, row["solvers"][name]) for name in ceres_names
                          if name in row["solvers"]]
        if schur and measured_ceres:
            fastest_name, fastest = min(measured_ceres, key=lambda item: item[1]["median_ms"])
            speedup = fastest["median_ms"] / schur["median_ms"]
            speedup_cell = f"{speedup:.2f}× ({SCALING_SOLVERS[fastest_name][0]})"
        else:
            speedup_cell = "—"
        cells.extend(["–".join(dict.fromkeys(rmse_bounds)) + " px", speedup_cell])
        table_rows.append(cells)
    headers = ["相机数", "点数", "观测数"] + [SCALING_SOLVERS[n][0] + " P50 (ms)"
                                                for n in report["expected_solvers"]] + [
        "像素 RMSE 范围", "CUDA Schur FP32 Graph 相对最快 Ceres 加速比"
    ]
    result.extend(markdown_table(headers, table_rows))
    result.extend(["", "像素 RMSE 范围列给出该规模下有计时结果的路径的最小到最大值。"
                   "加速比定义为同一规模下最快 Ceres 配置的 P50 耗时 / CUDA Schur FP32 Graph 的 P50 耗时；"
                   "数值大于 1 表示 CUDA Schur 更快，括号中标出该档最快的 Ceres 配置。"
                   "表中 `—` 表示该配置没有可用计时结果。", ""])
    # Compare every Ceres configuration with the primary CUDA-BA path on the
    # same synthetic case. Ratios of per-case medians keep the comparison tied
    # to a fixed workload size rather than comparing unrelated overall medians.
    reference_name = "cuda_joint_schur"
    ceres_names = [name for name in report["expected_solvers"] if name.startswith("ceres_")]
    speedup_path = assets / "scaling_speedup.png"
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    speedup_rows = []
    for name in ceres_names:
        label, color = SCALING_SOLVERS[name]
        available = [(row, row["solvers"].get(name), row["solvers"].get(reference_name))
                     for row in rows]
        available = [(row, measured, cuda) for row, measured, cuda in available if measured and cuda]
        if not available:
            continue
        x = [row["observations"] for row, _, _ in available]
        ratios = [measured["median_ms"] / cuda["median_ms"] for _, measured, cuda in available]
        ax.plot(x, ratios, "o-", color=color, label=label)
    ax.axhline(1.0, color="black", linewidth=.8, alpha=.55)
    ax.set(title="Ceres / CUDA-BA Schur speedup", xlabel="Reprojection observations",
           ylabel="Ceres median time / CUDA-BA Schur median time (×)", xscale="log")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    counts = sorted({r["observations"] for r in rows})
    if len(counts) <= 7:
        ax.set_xticks(counts, labels=[f"{obs / 1e6:g}M" for obs in counts])
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(speedup_path, dpi=160)
    plt.close(fig)
    for row in rows:
        cuda = row["solvers"].get(reference_name)
        cells = [f"{row['cameras']:,}", f"{row['points']:,}", f"{row['observations']:,}"]
        for name in ceres_names:
            measured = row["solvers"].get(name)
            if measured and cuda:
                samples = measured.get("timing_samples", int(options["--repeats"]))
                cells.append(f"{measured['median_ms'] / cuda['median_ms']:.2f}× (n={samples})")
            else:
                cells.append("—")
        full = row["solvers"].get("cuda_joint_full")
        cells.append(f"{full['median_ms'] / cuda['median_ms']:.2f}×" if full and cuda else "—")
        speedup_rows.append(cells)
    speedup_headers = ["相机数", "点数", "观测数"] + [
        SCALING_SOLVERS[name][0] + " / CUDA Schur" for name in ceres_names
    ] + ["CUDA Full / CUDA Schur"]
    result.extend(["### 各规模下 Ceres 相对 CUDA-BA 的加速比", "",
                   f"![逐规模加速比曲线]({quote(os.path.relpath(speedup_path, output.parent))})", "",
                   "每个比值按同一规模、同一组生成数据的重复计时中位数计算：`Ceres P50 / CUDA Schur P50`。"
                   "比值大于 1 表示 CUDA Schur 用时更短；`n` 是该 Ceres 档的计时样本数。"
                   "最后一列是 CUDA-BA 内部的 FullPCG / SchurPCG 耗时比。", ""])
    result.extend(markdown_table(speedup_headers, speedup_rows))
    result.extend(["", "这些合成档保持每点 8 条观测，规模从 24 万到 384 万观测。"
                   "比值随规模上升表示该配置在本组规模范围内比 CUDA Schur 增长更快；"
                   "比值下降则表示它增长较慢。该趋势只适用于这组共视结构、初值、噪声、求解容差和硬件。", ""])
    summary_rows = []
    for name in report["expected_solvers"]:
        available = [r for r in rows if name in r["solvers"]]
        if not available:
            continue
        first, last = available[0], available[-1]
        a, b = first["solvers"][name], last["solvers"][name]
        largest_schur = last["solvers"].get("cuda_joint_schur", {}).get("median_ms", 0)
        summary_rows.append([
            SCALING_SOLVERS[name][0],
            f"{first['observations']:,} → {last['observations']:,}",
            f"{a['median_ms']:.2f} → {b['median_ms']:.2f}",
            f"{b['median_ms'] / a['median_ms']:.2f}×",
            (f"{a['device_buffers_mib']:.2f} → {b['device_buffers_mib']:.2f}"
             if a.get("device_buffers_mib") and b.get("device_buffers_mib") else "—"),
            f"{b['median_ms'] / largest_schur:.2f}×" if largest_schur else "—",
        ])
    result.extend(markdown_table(
        ["求解路径", "首档 → 末档观测", "首档 → 末档耗时 (ms)", "耗时增长",
         "设备缓冲首档 → 末档 (MiB)", "末档求解路径耗时 / CUDA Schur 耗时"], summary_rows))
    result.extend(["", "各求解器的首末档统计使用该求解器有计时值的最小与最大规模；缺少计时值的规模以 `—` 显示，"
                   "不纳入耗时增长计算。CUDA PCG 次数和 Ceres PCG 内迭代数保留在逐档 JSON 与日志中。", "",
                   "合成配置按 Ceres 2.3 API 设置。CUDA dense Cholesky、cuDSS 和 SuiteSparse 的具体实现受本机 Ceres 构建影响；"
                   "启动时检查可用库，求解后核对 Summary 中实际使用的 solver/backend；未能匹配的配置不记录耗时，表中记为 `—`。", ""])

def focal_pairs(reports, native_reports):
    native = {(report["steps"], *case_key(row)): row
              for report in native_reports for row in report["cases"]}
    groups = defaultdict(dict)
    for report in reports:
        o = report["options"]
        settings = (o["linear"], o["precision"], o["cg_control"], o["steps"],
                    o["max_cg_iterations"], o["cg_tolerance"])
        prior = o["focal_prior"]
        if prior in groups[settings]:
            raise ValueError(f"duplicate focal-prior report for {settings} / {prior}")
        groups[settings][prior] = report
    rows_by_settings = []
    for settings, variants in sorted(groups.items(), key=lambda item: (item[0][3], item[0][0], item[0])):
        if variants.keys() != {"keep", "off"}:
            raise ValueError(f"expected keep and off focal reports for {settings}")
        baseline = {case_key(row): row for row in variants["keep"]["cases"]}
        pairs = []
        for row in variants["off"]["cases"]:
            if not row.get("removed_focal_priors") or not row.get("final"):
                continue
            before = baseline.get(case_key(row))
            if not before or not before.get("final"):
                continue
            keep = {f["group"]: f for f in before["focal_lengths"] if f["free"]}
            for off in row["focal_lengths"]:
                on = keep.get(off["group"])
                if not on:
                    continue
                initial = off["initial_fx_px"]
                if initial != on["initial_fx_px"] or initial == 0:
                    continue
                pair = {"case": row["id"], "run": row["run_id"], "group": off["group"],
                        "images": row["capabilities"]["poses"], "fx": initial,
                        "fx_on": on["final_fx_px"], "fx_off": off["final_fx_px"],
                        "drift_on": 100 * (on["final_fx_px"] - initial) / abs(initial),
                        "drift_off": 100 * (off["final_fx_px"] - initial) / abs(initial),
                        "rmse_on": before["final"]["pixel_rmse"], "rmse_off": row["final"]["pixel_rmse"]}
                native_row = native.get((settings[3], *case_key(row)))
                if native_row and all(native_row.get(mode, {}).get("objective", 0) > 0 for mode in ("keep", "off")):
                    for suffix, result_case, mode in (("on", before, "keep"), ("off", row, "off")):
                        reference = native_row[mode]
                        pair[f"ceres_fx_{suffix}"] = reference["fx_px"][off["group"]]
                        pair[f"ceres_drift_{suffix}"] = 100 * (pair[f"ceres_fx_{suffix}"] - initial) / abs(initial)
                        pair[f"ceres_iterations_{suffix}"] = reference["iterations"]
                        pair[f"cuda_iterations_{suffix}"] = result_case["solver"]["attempted_steps"]
                    pair["objective_gap_off"] = 100 * (row["final"]["objective"] / native_row["off"]["objective"] - 1)
                    pair["objective_gap_on"] = 100 * (before["final"]["objective"] / native_row["keep"]["objective"] - 1)
                pairs.append(pair)
        rows_by_settings.append((settings, len({row["case"] for row in pairs}), pairs))
    return rows_by_settings


def focal_figure(focal, path):
    labels = []
    with_prior, without_prior = [], []
    for settings, _, rows in focal:
        name, precision, control, steps, _, _ = settings
        labels.append(f"{name.title()} {steps}")
        with_prior.append([abs(r["drift_on"]) for r in rows])
        without_prior.append([abs(r["drift_off"]) for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    positions = np.arange(len(labels))
    ax.boxplot(with_prior, positions=positions - .18, widths=.3, showfliers=False)
    ax.boxplot(without_prior, positions=positions + .18, widths=.3, showfliers=False)
    ax.set(title="Focal length drift by snapshot", xlabel="Solver / LM step limit",
           ylabel="Absolute focal drift from input (%)", yscale="symlog", ylim=(0, None),
           xticks=positions, xticklabels=labels)
    ax.grid(alpha=.2)
    ax.legend(["With focal prior", "Without focal prior"], fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_profile(result, native_reports, assets, output):
    profiles = [profile for report in native_reports for profile in report.get("profiles", [])]
    if not profiles:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for profile in profiles:
        deltas = [sample["delta_percent"] for sample in profile["samples"]
                  if sample.get("result", {}).get("objective", 0) > 0]
        objectives = [sample["result"]["objective"] for sample in profile["samples"]
                      if sample.get("result", {}).get("objective", 0) > 0]
        if not deltas:
            continue
        base = min(objectives)
        ax.plot(deltas, [max(value / base - 1, 1e-12) for value in objectives],
                alpha=.22, linewidth=.8)
    ax.set(title="Ceres fixed-focal cost profiles", xlabel="Focal offset from input (%)",
           ylabel="Relative objective increase", yscale="symlog")
    ax.grid(alpha=.2)
    path = assets / "focal_profile.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    result.extend(["", "### 固定焦距后的代价剖面", "",
                   "Ceres 在无焦距先验快照中固定不同的共享焦距，并重新优化其余自由变量。每条曲线对应一个快照；"
                   "纵轴相对该快照采样到的最低目标函数归一化。", "",
                   f"![固定焦距代价剖面]({quote(os.path.relpath(path, output.parent))})", "",
                   "横轴为相对输入焦距的偏移百分比。曲线平坦表示在该范围内目标函数对焦距变化不敏感。"])

def write_tuning(result, reports, focal, native_reports):
    if not reports:
        return
    baseline = {(settings[:4], r["run"], r["case"]): r for settings, _, rows in focal for r in rows
                if "objective_gap_off" in r}
    native = {(report["steps"], *case_key(row)): row["off"]["objective"]
              for report in native_reports for row in report["cases"] if row["off"].get("objective", 0) > 0}
    choices = defaultdict(list)
    for report in reports:
        o = report["options"]
        if o.get("focal_prior") != "off":
            raise ValueError("PCG tuning reports must use --focal-prior off")
        settings = (o["linear"], o["precision"], o["cg_control"], o["steps"])
        for row in report["cases"]:
            key = (settings, *case_key(row))
            target = native.get((settings[3], *case_key(row)))
            if key in baseline and target and row.get("final"):
                choices[key].append((100 * (row["final"]["objective"] / target - 1),
                                     o["max_cg_iterations"], o["cg_tolerance"],
                                     row["solver"]["cg_iterations"]))
    if not choices:
        raise ValueError("no matching baseline and Ceres cases for the supplied PCG tuning reports")
    result.extend(["", "### 固定 LM 预算的 PCG 容差实验", "",
                   "以最终目标函数评价调参效果。每个快照保持原始 LM 步数上限，"
                   "并对照同一份无焦距先验的 Ceres 解。", ""])
    table_rows = []
    for key, trials in sorted(choices.items()):
        (name, _, _, steps), _, case = key
        gap, max_cg, tol, iterations = min(trials)
        old = baseline[key]["objective_gap_off"]
        table_rows.append([case, f"{name.title()} PCG / {steps}", f"{old:+.6f}% → {gap:+.6f}%",
                           f"{tol:g} / {max_cg}", str(iterations)])
    result.extend(markdown_table(["快照编号", "配置 / LM 上限", "CUDA−Ceres 目标差（默认 → 最佳）", "CG 容差 / 上限",
                                  "累计 CG 次数"], table_rows))


def write_markdown(args, reports, ceres_report, focal_reports, native_focal, tuning_reports, scaling, sparse_report):
    ceres = {case_key(row): row for row in ceres_report["cases"]
             if row["status"] == "passed" and row["median_ms"] > 0} if ceres_report else {}
    sparse = {case_key(row): row for row in sparse_report["cases"]
              if row["status"] == "passed" and row["median_ms"] > 0} if sparse_report else {}
    focal = [(settings, count, rows) for settings, count, rows in focal_pairs(focal_reports, native_focal) if rows]
    report = reports[0]
    real_rows = timed_cases(report)
    comparisons = defaultdict(list)
    for settings, _, rows in focal:
        comparisons[settings[3]].extend(r for r in rows if "objective_gap_off" in r)
    short_budget_gaps = {}
    for settings, _, rows in focal:
        if settings[3] == 50:
            for row in rows:
                if row["case"] == "ba_000004" and "objective_gap_off" in row:
                    short_budget_gaps[settings[0]] = row["objective_gap_off"]
    native_objectives = {
        (native_report["steps"], *case_key(row)): row["off"]["objective"]
        for native_report in native_focal
        for row in native_report["cases"]
        if row.get("off", {}).get("objective", 0) > 0
    }
    tuned_short_gaps = defaultdict(list)
    for tuning_report in tuning_reports:
        options = tuning_report["options"]
        if options["steps"] != 50:
            continue
        for row in tuning_report["cases"]:
            if row["id"] != "ba_000004" or not row.get("final"):
                continue
            reference = native_objectives.get((50, *case_key(row)))
            if reference:
                tuned_short_gaps[options["linear"]].append(
                    100 * (row["final"]["objective"] / reference - 1))

    result = ["# 209town Bundle Adjustment 技术评测报告", "",
              "## 摘要", "",
              "本报告评估 CUDA BA 求解器在 InsightAT 导出的 209town 快照上的求解质量与运行时间，并用单独生成的合成数据观察规模增长趋势。"
              "真实快照实验与合成压力测试使用不同输入，结果分开统计。", ""]
    summary_rows = []
    passed = sum(row["status"] == "passed" for row in report["cases"])
    cuda_values = [latency(row) for row in real_rows]
    summary_rows.append([f"209town 快照 · {cuda_label(report)}",
                         f"通过 {passed}/{len(report['cases'])} 个快照，P50/P90/P95 = "
                         f"{np.percentile(cuda_values, 50):.2f}/{np.percentile(cuda_values, 90):.2f}/"
                         f"{np.percentile(cuda_values, 95):.2f} ms",
                         f"{len(report['cases'])} 个 BA 子问题；CUDA 时间包括输入打包、分配、求解和写回"])
    if ceres_report:
        pairs = comparison(ceres, real_rows)
        ratios = [c["median_ms"] / latency(a) for a, c in pairs]
        summary_rows.append(["209town · InsightAT 原生 Ceres",
                             f"双方均成功完成 {len(pairs)}/{len(ceres_report['cases'])} 个对照快照，"
                             f"逐快照 Ceres / CUDA 耗时比 P50 为 {median(ratios):.2f}×" if pairs else "无共同完成的快照",
                             "Ceres Total 与 CUDA 计时边界不同，详见实验设置"])
    late_pairs = [(row, ref) for row, ref in comparison(ceres, real_rows)
                  if row["kind"] == "global" and row["capabilities"]["poses"] >= 200]
    if late_pairs:
        late_image_counts = [row["capabilities"]["poses"] for row, _ in late_pairs]
        image_span = (f"{min(late_image_counts)}–{max(late_image_counts)}" if len(set(late_image_counts)) > 1
                      else str(late_image_counts[0]))
        late_times = (f"{len(late_pairs)} 个快照，cuda-ba 耗时中位数 {median(latency(row) for row, _ in late_pairs):,.2f} ms，"
                      f"默认 Ceres 耗时中位数 {median(ref['median_ms'] for _, ref in late_pairs):,.2f} ms")
        late_sparse_times = [sparse[case_key(row)]["median_ms"] for row, _ in late_pairs if case_key(row) in sparse]
        if len(late_sparse_times) == len(late_pairs):
            late_times += f"，稀疏 Ceres/cuDSS 耗时中位数 {median(late_sparse_times):,.2f} ms"
        summary_rows.append([f"全局 BA · {image_span} 张影像", late_times,
                             "每次求解的三维点数、观测数和 Ceres 后端见第 5 节"])
    if real_rows:
        largest = max(real_rows, key=lambda row: row["capabilities"]["observations"])
        ceres_largest = ceres.get(case_key(largest))
        detail = (f"{largest['capabilities']['observations']:,} 观测；CUDA {latency(largest):.2f} ms")
        if ceres_largest:
            detail += f"，Ceres {ceres_largest['median_ms']:.2f} ms"
        summary_rows.append(["209town · 观测最多的快照", f"`{largest['id']}`：{detail}",
                             f"BA 类型：{KIND.get(largest['kind'], largest['kind'])}"])
    if comparisons:
        focal_rows = []
        for steps, rows in sorted(comparisons.items()):
            peak = max(rows, key=lambda row: abs(row["ceres_drift_off"]))
            gap = max(rows, key=lambda row: row["objective_gap_off"])
            focal_rows.append((steps, peak, gap))
        steps, peak, gap = next((entry for entry in focal_rows if entry[0] == 300), focal_rows[-1])
        convergence = ""
        if short_budget_gaps:
            convergence = (f"50 步时 ba_000004 默认差值 Full/Schur "
                           f"{short_budget_gaps.get('full', float('nan')):+.3f}%/"
                           f"{short_budget_gaps.get('schur', float('nan')):+.3f}%；"
                           "收紧 CG 后最低为 "
                           f"{min(tuned_short_gaps.get('full', [float('nan')])):+.3f}%/"
                           f"{min(tuned_short_gaps.get('schur', [float('nan')])):+.3f}%；")
        summary_rows.append(["少影像、无焦距先验",
                             f"{peak['images']} 张影像的快照 `{peak['case']}`，Ceres 焦距漂移 "
                             f"{peak['ceres_drift_off']:+.2f}%；{convergence}{steps} 步时最大 CUDA/Ceres 目标差 "
                             f"{gap['objective_gap_off']:+.6f}%",
                             "长预算结果支持弱可观测解释；有限 LM/PCG 预算仍有收敛差异。缺少真实焦距真值，不能判断绝对焦距误差。"])
    if scaling and scaling["cases"]:
        first = min(scaling["cases"], key=lambda row: row["observations"])
        last = max(scaling["cases"], key=lambda row: row["observations"])
        s0, s1 = first["solvers"].get("cuda_joint_schur", {}), last["solvers"].get("cuda_joint_schur", {})
        dense0 = first["solvers"].get("ceres_dense-schur-cuda", {})
        dense1 = last["solvers"].get("ceres_dense-schur-cuda", {})
        speedup0 = dense0.get("median_ms", 0) / s0["median_ms"] if s0.get("median_ms") else 0
        speedup1 = dense1.get("median_ms", 0) / s1["median_ms"] if s1.get("median_ms") else 0
        summary_rows.append(["合成规模压力测试",
                             f"{first['observations']:,} → {last['observations']:,} 观测；"
                             f"CUDA Schur {s0.get('median_ms', float('nan')):.1f} → "
                             f"{s1.get('median_ms', float('nan')):.1f} ms；"
                             f"相对 Ceres DENSE_SCHUR + CUDA 的加速比 {speedup0:.1f}× → {speedup1:.1f}×",
                             "加速比随规模变化；这是独立生成的 Brown 场景，不能直接外推到 209town。"])
    result.extend(markdown_table(["实验", "核心结果", "解释"], summary_rows))

    result.extend(["", "## 1. 问题定义与数据", "",
                   "Bundle Adjustment（BA）联合估计相机位姿、相机内参和三维点，使观测到的二维特征位置与三维点经相机模型投影后的像素位置尽量一致。"
                   "一个重投影观测由相机索引、三维点索引和二维像素坐标组成。快照还包含固定变量、先验、损失函数和参考结果；回放器按快照内容构造问题。", ""])
    kind_counts = defaultdict(int)
    for row in report["cases"]:
        kind_counts[row["kind"]] += 1
    data_rows = [["209town 原始影像数", "209", "源航拍数据规模"],
                 ["快照目录", f"`{report['input']}`", "InsightAT 导出的 BA snapshot run"]]
    data_rows.append(["导出 BA 快照数", str(len(report["cases"])), "每个快照保存重建流程中的一次 BA 调用"])
    if scaling:
        data_rows.append(["合成规模数据", "300–4,800 相机；30,000–480,000 点", "单独生成的 Brown BA 压力负载，见第 6 节"])
    result.extend(markdown_table(["数据项", "规模", "说明"], data_rows))
    result.extend(["",
                   "**数据来源与快照语义。** 209town 是一次无人机航拍重建数据，"
                   "InsightAT 在重建过程中记录每次 BA 调用并导出可回放快照。"
                   "因此 209 张源影像对应本次重建中的多个 BA 子问题；快照数统计 BA 调用次数，"
                   "不代表影像数量。原始快照、下载地址和校验方式见 "
                   "[209town 数据说明](../data/209town/README.md)，"
                   "压缩包通过 [GitHub Release]"
                   "(https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29) 分发。"])
    result.extend(["", "### InsightAT 导出的 BA 任务", "",
                   "每个快照是一道可单独回放的 BA 问题。任务类型来自 InsightAT 的重建阶段，以及这次调用允许调整的变量。", ""])
    sample_counts = defaultdict(int)
    if ceres_report:
        for row in ceres_report["cases"]:
            sample_counts[row["kind"]] += 1
    headers = ["BA 任务", "任务说明", "导出快照数"]
    if ceres_report:
        headers.append("选入 Ceres 耗时对照的快照数")
    task_rows = []
    for kind, count in kind_counts.items():
        entry = [KIND.get(kind, kind), KIND_DESCRIPTION.get(kind, "—"), count]
        if ceres_report:
            entry.append(sample_counts[kind])
        task_rows.append(entry)
    result.extend(markdown_table(headers, task_rows))
    result.extend(["", "209 张是源数据的影像总数。重建过程中会在同一批影像上多次调用 BA，所以导出了更多快照。"
                   "表里的 **BA 快照数** 统计调用次数。**影像数、三维点数和观测数** 则描述一次求解的规模，"
                   "分别是参与求解的相机位姿数（含固定相机）、问题中的三维点数，以及影像中看到这些点的次数。"
                   "同一个三维点出现在多张影像上时，每张影像上的测量各算一条观测。", "",
                   "### 求解器与评价指标", "",
                   "对观测集合 \\(\\mathcal{O}\\)，BA 最小化加权重投影残差及快照指定的先验项：", "",
                   r"$$ E(x)=\sum_{(i,j)\in\mathcal{O}} \rho\!\left(\|r_{ij}(x)\|^2\right) + E_{\mathrm{prior}}(x), "
                   r"\qquad r_{ij}=\left(\pi(X_j;T_i,K_g)-u_{ij}\right)/\sigma_{ij}. $$", "",
                   "其中 \\(T_i\\) 是相机位姿，\\(X_j\\) 是三维点，\\(K_g\\) 是共享内参组，\\(u_{ij}\\) 是观测像素，"
                   "\\(\\sigma_{ij}\\) 是快照中的观测像素标准差，\\(\\rho\\) 是快照指定的损失函数；"
                   "先验项包含焦距、位姿、内参和相机中心距离约束。"])
    result.append("")
    result.extend(markdown_table(
        ["项目", "定义"],
        [["FullPCG", "在包含相机位姿、共享内参和三维点的阻尼正规方程上做 PCG；通过雅可比乘积隐式应用 Gauss–Newton Hessian。"],
         ["SchurPCG", "先消去三维点，在相机位姿与共享内参的隐式 Schur 补上做 PCG，再回代点增量。"],
         ["固定相机逐点精化", "当相机位姿和内参固定时，各三维点可独立优化；按逐点 LM 路径执行。"],
         ["CUDA Graph / Host", "Graph 由设备控制 PCG 收敛循环；Host 由主机分批检查。二者是控制方式，FP32/FP64 是数值精度。"],
         ["目标函数差", "100 × (CUDA 最终目标函数 / 快照参考目标函数 − 1)。本次快照通过门限为 1%。"],
         ["像素 RMSE", "最终重投影残差的像素均方根误差；用于报告拟合量级，不等价于相机姿态或三维点真值误差。"],
         ["PCG 次数", "一次 BA 求解中线性迭代的累计次数；反映迭代工作量，不单独代表端到端耗时。"]]))

    result.extend(["", "## 2. 实验设置与计时边界", ""])
    settings_rows = []
    for current in reports:
        o, hw = current["options"], current["cuda"]
        settings_rows.append([cuda_label(current), f"{hw['gpu']}；23.4 GiB；Intel Core Ultra 7 270K Plus；"
                              "driver 590.48.01；CUDA Toolkit 12.8.93",
                              f"{o['precision'].upper()}；{o['cg_control']}；LM 上限 {o['steps']}；"
                              f"CG 容差 {o['cg_tolerance']:g}、单次 PCG 上限 {o['max_cg_iterations']}；"
                              f"Release / SM 120；预热 {o['warmup']} 次、计时 {o['repeats']} 次"])
    if ceres_report:
        samples = [sample for row in ceres.values() for sample in row["samples"]]
        versions = sorted({sample["ceres_version"].split("-")[0] for sample in samples})
        cap = ceres_report["per_kind"]
        axis = {"poses": "影像数", "points": "点数", "observations": "观测数"}[ceres_report.get("scale_by", "poses")]
        sample_description = (f"在每种 BA 任务内按{axis}排序。快照数不超过 {cap} 时全部纳入，"
                              f"超过 {cap} 时在排序后的列表中均匀选取 {cap} 个，覆盖该类最小和最大{axis}。"
                              if cap > 1 else
                              f"在每种 BA 任务内取按{axis}排序后居中的一个快照。" if cap == 1 else
                              "纳入所有可计时的快照。")
        settings_rows.append(["InsightAT 原生 Ceres", ", ".join(versions),
                              f"每个快照预热 {ceres_report['warmup']} 次，"
                              f"计时 {ceres_report['repeats']} 次，LM 上限 {ceres_report['steps']} 步。"])
    if sparse_report:
        configs = sorted({ceres_configuration(row) for row in sparse.values()})
        settings_rows.append(["InsightAT 原生 Ceres（指定稀疏路径）", "、".join(configs),
                              f"成功回放 {len(sparse)}/{len(sparse_report['cases'])} 个全局 BA 快照。"
                              f"每个快照预热 {sparse_report['warmup']} 次，计时 {sparse_report['repeats']} 次，"
                              f"LM 上限 {sparse_report['steps']} 步。"])
    if scaling:
        opts = dict(zip(scaling["options"][::2], scaling["options"][1::2]))
        settings_rows.append(["合成 Ceres 多配置", "CUDA dense / cuDSS / SuiteSparse / PCG",
                              f"自动微分、显式线性后端；{opts.get('--threads', '?')} CPU 线程；每档共享同一初值与观测；"
                              f"预热 {opts.get('--warmup', '?')} 次、计时 {opts.get('--repeats', '?')} 次"])
    result.extend(markdown_table(["路径", "硬件 / 后端", "配置"], settings_rows))
    if ceres_report:
        result.extend(["", "本批 `problem.isat_ba` 保存了原始运行的参考解和残差指标。"
                       "本文的 Ceres 耗时来自 InsightAT 可执行程序 `isat_ba_replay` 对相同输入的重新求解。"
                       "快照没有保存原始求解耗时和线性后端配置。场景旁的 `sfm_timing.json` 记录的是整个重建阶段的时间。"])
        result.extend(["", "**Ceres 对照覆盖范围。** " + sample_description +
                       f"共选中 {len(ceres_report['cases'])} 个快照，各任务的数量见第 1 节。"])
        configuration_counts = defaultdict(int)
        for row in ceres.values():
            configuration_counts[ceres_configuration(row)] += 1
        if configuration_counts:
            result.extend(["", "**Ceres 实际使用的后端。** 下表按快照统计，以每个快照的计时日志为准。"
                           "InsightAT 根据快照的相机位姿数及配置门限选择稠密或稀疏 Schur 路径，"
                           "可用的线性代数库也影响后端选择。", ""])
            result.extend(markdown_table(["实际线性求解器 / 后端 / CPU 线程数", "成功回放的快照数"],
                                         sorted(configuration_counts.items())))
        if any(sample["linear_solver"] == "DENSE_SCHUR" and sample.get("library") == "CUDA"
               for sample in samples):
            result.extend(["", "`DENSE_SCHUR` 先消元，再对剩下的系统做稠密 Cholesky 分解。"
                           "`CUDA` 指的是执行这个分解的 NVIDIA GPU 后端。固定相机逐点精化没有自由相机块，日志仍会列出配置的求解器。"
                           "线程数是 Ceres 在 CPU 上计算残差和雅可比矩阵时使用的线程数。"
                           " [Ceres 线性求解文档](https://github.com/ceres-solver/ceres-solver/blob/master/docs/source/nnls_solving.rst#dense_schur--sparse_schur)"])
    if scaling:
        result.extend(["", "合成压力测试的 Ceres 基准使用自动微分与 `SPARSE_SCHUR / CUDA_SPARSE (cuDSS)`。"])
    result.extend(["",
                   "**计时边界。** CUDA 真实快照耗时包括输入打包、设备分配、求解和结果写回；InsightAT Ceres 报告 `ceres::Solve` 的 Total，"
                   "从 Ceres 预处理开始计时，图构建和结果写回不计入。两者都不含快照读取。因此真实快照的 Ceres / cuda-ba 耗时比是端到端路径的实际对照，"
                   "不是严格同边界的内核速度比。比值大于 1 表示 Ceres 耗时较高，小于 1 表示 cuda-ba 耗时较高。"
                   "合成实验的 CUDA 与合成 Ceres 计时均覆盖基准适配器的输入处理、求解与回写。", "",
                   "**重复次数与波动。** 每例三次计时，报告中位数；图中的范围为最小值至最大值。三次重复用于描述本次运行分布，"
                   "不足以估计跨机器或跨环境的统计置信区间。"])
    result.extend(["", "## 3. 209town 求解质量与性能", "",
                   "### 3.1 求解质量", "",
                   "参考解取自快照中存储的 InsightAT Ceres 结果。目标函数差比较完整因子目标；像素 RMSE 只衡量重投影拟合，"
                   "用于解释图像平面残差，不代表独立测量的相机姿态或三维点误差。", ""])
    quality_rows = []
    for kind in KIND:
        cases = [row for row in report["cases"]
                 if row["kind"] == kind and row.get("status") == "passed" and row.get("final") and row.get("reference")]
        if not cases:
            continue
        cuda_rmse = [row["final"]["pixel_rmse"] for row in cases]
        ref_rmse = [row["reference"]["pixel_rmse"] for row in cases]
        rmse_gap = [100 * (current / reference - 1) for current, reference in zip(cuda_rmse, ref_rmse)
                    if reference > 0]
        objective_gap = [100 * (row["final"]["objective"] / row["reference"]["objective"] - 1)
                         for row in cases if row["reference"]["objective"] > 0]
        quality_rows.append([
            KIND.get(kind, kind), str(len(cases)),
            f"{np.percentile(cuda_rmse, 50):.4f}", f"{np.percentile(cuda_rmse, 90):.4f}",
            f"{np.percentile(ref_rmse, 50):.4f}", f"{np.percentile(rmse_gap, 50):+.4f}%",
            f"{np.percentile(objective_gap, 50):+.6f}%", f"{max(objective_gap):+.6f}%",
        ])
    result.extend(markdown_table(
        ["BA 任务", "BA 快照数", "CUDA RMSE P50 (px)", "CUDA RMSE P90 (px)",
         "参考 RMSE P50 (px)", "RMSE 差 P50", "目标函数差 P50", "目标函数差最大值"], quality_rows))
    result.extend(["", "重投影 RMSE 同时受快照初值、共视结构和噪声影响。表中按同类任务比较 CUDA 与参考解。", "",
                   "### 3.2 运行时间分布", ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assets = args.output.with_name(args.output.stem + "-assets")
    assets.mkdir(exist_ok=True)
    timing_path = assets / "latency.png"
    timing_figure(reports, ceres, timing_path)
    result.extend([f"![按规模和样本分布的耗时]({quote(os.path.relpath(timing_path, args.output.parent))})", "",
                   "散点为单个快照的多次计时中位数。直方图的每个纵轴值为该系列落入同一对数耗时区间的样本比例。"
                   "配对直方图只使用图中所有配置都通过的同一批快照。", ""])
    latency_rows = []
    for current in reports:
        rows = timed_cases(current)
        passed = sum(row["status"] == "passed" for row in current["cases"])
        gaps = [100 * row["worst_objective_delta_reference"] / row["reference"]["objective"] for row in rows
                if "worst_objective_delta_reference" in row and row.get("reference", {}).get("objective", 0) > 0]
        if rows:
            p50, p90, p95 = np.percentile([latency(r) for r in rows], [50, 90, 95])
            latency_rows.append([cuda_label(current), f"{passed}/{len(current['cases'])}",
                                 f"{p50:.2f}", f"{p90:.2f}", f"{p95:.2f}",
                                 f"{max(gaps):+.4f}%" if gaps else "—"])
    result.extend(markdown_table(["配置", "通过数", "P50 (ms)", "P90 (ms)", "P95 (ms)", "最大目标函数差"], latency_rows))
    result.extend(["", "P50 是快照耗时的中位数，P90/P95 描述慢速尾部。直方图显示各耗时区间的快照占比，散点显示单个快照在给定影像数或三维点数下的耗时。", ""])
    schur_reports = {(r["options"]["precision"], r["options"]["cg_control"]): r for r in reports
                     if r["options"]["linear"] == "schur"}
    control_pairs = [(precision, schur_reports.get((precision, "host")),
                      schur_reports.get((precision, "graph")))
                     for precision in ("fp32", "fp64")]
    control_pairs = [(precision, host, graph) for precision, host, graph in control_pairs
                     if host and graph]
    if control_pairs:
        result.extend(["### 3.3 固定精度的 Graph 与 Host 对照", "",
                       "这里每行都按相同快照 ID 配对，分别比较相同精度下的 Host 与 Graph。"
                       "耗时比定义为同一快照的 Host 耗时 / Graph 耗时，再对这些比值取中位数；大于 1 表示 Graph 较快，小于 1 表示 Host 较快。"
                       "目标函数差为 Graph / Host − 1 的逐例中位数，用于检查切换控制方式是否改变结果。", ""])
        control_rows = []
        for precision, host, graph in control_pairs:
            for row in cuda_pair_rows(host, graph):
                control_rows.append([precision.upper(), *row])
        result.extend(markdown_table(["精度", "BA 任务", "配对快照数", "Host P50 (ms)",
                                      "Graph P50 (ms)", "逐快照 Host / Graph 耗时比 P50", "Graph / Host 目标函数差 P50"],
                                     control_rows))
        result.extend(["", "此对照隔离了 Graph/Host 控制方式；FP32 与 FP64 的影响需在相同控制方式下另行比较。", ""])
    if ceres:
        result.extend(["", "## 4. 同一快照上的 Ceres 对比", "",
                       "一组耗时对照对应一个快照。cuda-ba 和 InsightAT 的 Ceres 从该快照读取同一份输入，"
                       "包括初值、观测和约束。双方均成功完成后，各自取重复计时的中位数，得到这一组的两个耗时。"
                       "表中的耗时比定义为每个快照的 `Ceres 耗时 / cuda-ba 耗时`，再对逐快照比值取中位数；大于 1 表示 Ceres 用时更长，小于 1 表示 cuda-ba 用时更长。", ""])
        example_candidates = comparison(ceres, timed_cases(report))
        if example_candidates:
            cuda_row, ceres_row = max(example_candidates, key=lambda pair: (
                pair[0]["kind"] == "global", pair[0]["capabilities"]["observations"]))
            result.extend([f"例如，快照 `{cuda_row['id']}` 在 {cuda_label(report)} 下耗时 "
                           f"{latency(cuda_row):,.2f} ms，在 InsightAT Ceres 下耗时 "
                           f"{ceres_row['median_ms']:,.2f} ms。这两列耗时在统计中计为一组。", ""])
        for current in reports:
            rows = comparison(ceres, timed_cases(current))
            if not rows:
                continue
            result.append(f"### {cuda_label(current)}")
            result.append("")
            table_rows = []
            for kind in ["全部", *(kind for kind in KIND if any(a["kind"] == kind for a, _ in rows))]:
                pairs = rows if kind == "全部" else [(a, b) for a, b in rows if a["kind"] == kind]
                gpu = [latency(a) for a, _ in pairs]
                ceres_ms = [b["median_ms"] for _, b in pairs]
                speed = median(b / a for a, b in zip(gpu, ceres_ms))
                table_rows.append([KIND.get(kind, "全部"), str(len(pairs)), f"{median(gpu):.2f}",
                                   f"{median(ceres_ms):.2f}", f"{speed:.2f}×"])
            result.extend(markdown_table(["BA 任务", "双方均完成的快照数", "CUDA P50 (ms)", "Ceres P50 (ms)",
                                          "逐快照 Ceres / CUDA 耗时比 P50"], table_rows))
            result.append("")
        failed = [r for r in ceres_report["cases"] if r["status"] != "passed"]
        if failed:
            result.extend(["未纳入 Ceres / CUDA 耗时比统计的回放", ""])
            result.extend(f"- `{r['id']}` {r['status']}，{' / '.join(r.get('messages', []))}" for r in failed)

    real_scaling(result, reports[0], ceres, sparse, assets, args.output)
    if scaling:
        synthetic_scaling(result, scaling, assets, args.output)

    if focal:
        focal_path = assets / "focal_drift.png"
        focal_figure(focal, focal_path)
        focal_rows_all = [row for _, _, rows in focal for row in rows]
        focal_case_count = len({row["case"] for row in focal_rows_all})
        focal_image_counts = [row["images"] for row in focal_rows_all]
        result.extend(["", "## 7. 少影像焦距先验消融", "",
                       f"![有无焦距先验的相对焦距漂移]({quote(os.path.relpath(focal_path, args.output.parent))})", "",
                       f"样本包含 {focal_case_count} 个全局 BA 快照，每个快照涉及 {min(focal_image_counts)}–"
                       f"{max(focal_image_counts)} 张影像。每个快照有 1 组共享相机内参；因此 39 表示 39 个独立快照，"
                       "不是单个问题里有 39 组焦距。CUDA 使用 FP64 Graph 的 FullPCG 和 SchurPCG，"
                       "分别设 50 与 300 步上限。Ceres 回放同一批快照。", "",
                       "消融只删除焦距先验，使用相同的快照初值、其他因子和约束。漂移定义为 "
                       "`100 × (最终 fx − 初始 fx) / |初始 fx|`。CUDA 与 Ceres 按快照对照无先验目标函数。"
                       "输入焦距和 Ceres 结果都不是独立标定真值。", ""])
        focal_table = []
        for settings, count, rows in focal:
            name, precision, control, steps, _, _ = settings
            on = [abs(r["drift_on"]) for r in rows]
            off = [abs(r["drift_off"]) for r in rows]
            peak = max(rows, key=lambda r: abs(r["drift_off"]))
            native = [r for r in rows if "ceres_fx_off" in r]
            gap_text = "—"
            if native:
                gaps = [r["objective_gap_off"] for r in native if "objective_gap_off" in r]
                native_peak = max(native, key=lambda r: abs(r["ceres_drift_off"]))
                max_fx_gap = max(abs(r["fx_off"] - r["ceres_fx_off"]) for r in native)
                if gaps:
                    gap_text = f"{min(gaps):+.6f}% … {max(gaps):+.6f}%"
            else:
                native_peak = None
                max_fx_gap = float("nan")
            focal_table.append([
                f"{name.title()} / {precision.upper()} / {control.title()} / {steps}",
                str(len({r["case"] for r in rows})),
                f"{median(on):.3f}% / {median(off):.3f}%",
                f"{max(on):.3f}% / {max(off):.3f}%",
                (f"{native_peak['ceres_drift_off']:+.3f}% (`{native_peak['case']}`)" if native_peak else "—"),
                f"{max_fx_gap:.2f}" if native else "—",
                gap_text,
            ])
        result.extend(markdown_table(
            ["CUDA 配置 / LM 上限", "全局 BA 快照数", "中位 |漂移| 先验开/关", "最大 |漂移| 先验开/关",
             "Ceres 无先验最大漂移", "无先验最大焦距差 (px)", "CUDA/Ceres 目标差范围"], focal_table))
        if focal:
            example = next((row for settings, _, rows in focal if settings[3] == 300
                            for row in rows if row["case"] == "ba_000004" and "ceres_fx_off" in row), None)
            if example:
                result.extend(["", f"**代表例 ba_000004（300 步配置）。** {example['images']} 张影像，初始焦距 "
                               f"{example['fx']:.2f} px。保留先验时 CUDA 焦距为 {example['fx_on']:.2f} px；"
                               f"删除先验后 CUDA 为 {example['fx_off']:.2f} px、Ceres 为 "
                               f"{example['ceres_fx_off']:.2f} px。两种求解器的无先验焦距相近，表示它们找到相似的低代价解；"
                               "这本身不能证明该焦距接近真实焦距。", ""])
        if native_focal:
            result.extend(["两边逐例校验消融后的初始目标函数和残差维数。焦距先验使解留在输入焦距附近；移除先验后，若 CUDA 与 Ceres 都出现相近漂移和相近目标值，"
                           "证据更支持问题存在弱可观测方向，而非 CUDA 独有的数值发散。该判断仍受快照初值和观测几何限制。", ""])
        write_tuning(result, tuning_reports, focal, native_focal)
        write_profile(result, native_focal, assets, args.output)
        result.extend(["", "### 相关工作", "",
                       "PBA 工作介绍了大规模 BA 的 PCG 求解路径；PBA 手册讨论少视图条件下对初始化的敏感性。"
                       "Wu 等人关于径向畸变自标定的后续论文分析了特定几何构型中的参数歧义。它们为本实验提供理论背景，"
                       "不能替代本数据上的对照实验，也没有直接证明本次焦距漂移的原因。",
                       "[Multicore Bundle Adjustment（CVPR 2011）](https://grail.cs.washington.edu/projects/mcba/pba.pdf) · "
                       "[PBA 手册 §3](https://grail.cs.washington.edu/projects/mcba/manual.pdf) · "
                       "[Critical Configurations for Radial Distortion Self-Calibration（CVPR 2014）]"
                       "(https://openaccess.thecvf.com/content_cvpr_2014/papers/Wu_Critical_Configurations_For_2014_CVPR_paper.pdf)"])

    result.extend(["", "## 8. 结论与局限性", "",
                   "求解质量通过快照目标函数和像素残差衡量，真实位姿与地面点的精度需要独立测量。", ""])
    primary_passed = sum(row["status"] == "passed" for row in report["cases"])
    conclusion_rows = [["数值复现", f"{cuda_label(report)} 的 {primary_passed}/{len(report['cases'])} 个快照通过检查。",
                        "最大相对参考目标差见第 3 节。"]]
    if ceres_report and reports:
        pairs = comparison(ceres, timed_cases(reports[0]))
        ratios = [c["median_ms"] / latency(a) for a, c in pairs]
        if pairs:
            conclusion_rows.append(["原生 Ceres 对照", f"双方均完成 {len(pairs)} 个相同快照，逐快照 Ceres / CUDA 耗时比 P50 为 {median(ratios):.2f}×。",
                                   "CUDA 与 Ceres 的计时范围见第 2 节。"])
    if scaling and scaling["cases"]:
        rows = sorted(scaling["cases"], key=lambda row: row["observations"])
        first, last = rows[0], rows[-1]
        schur_first = first["solvers"].get("cuda_joint_schur", {})
        schur_last = last["solvers"].get("cuda_joint_schur", {})
        full_last = last["solvers"].get("cuda_joint_full", {})
        ceres_times = [f"{SCALING_SOLVERS[name][0]} {measurement['median_ms']:,.1f} ms"
                       for name, measurement in last["solvers"].items() if name.startswith("ceres_")]
        conclusion_rows.append(["规模增长", f"合成数据从 {first['observations']:,} 增至 {last['observations']:,} 观测；"
                               f"CUDA Schur {schur_first.get('median_ms', 0):.1f} → {schur_last.get('median_ms', 0):.1f} ms，"
                               f"CUDA Full {full_last.get('median_ms', 0):,.1f} ms；末档 Ceres：" +
                               ("；".join(ceres_times) if ceres_times else "无完成配置"),
                               "这是可控合成负载上的容量趋势，不能当作 209town 或其他实景数据预测。"])
    if comparisons:
        no_prior = next((entry for entry in focal_rows if entry[0] == 300), focal_rows[-1])
        _, peak, gap = no_prior
        conclusion_rows.append(["少图像无焦距先验",
                               f"Ceres 最大漂移 {peak['ceres_drift_off']:+.2f}%；ba_000004 的 50 步 Full/Schur "
                               f"差值 {short_budget_gaps.get('full', float('nan')):+.3f}%/"
                               f"{short_budget_gaps.get('schur', float('nan')):+.3f}%；收紧 CG 后最低 "
                               f"{min(tuned_short_gaps.get('full', [float('nan')])):+.3f}%/"
                               f"{min(tuned_short_gaps.get('schur', [float('nan')])):+.3f}%；"
                               f"300 步最大差值 {gap['objective_gap_off']:+.6f}%。",
                               "长预算下两者到达近似目标值，支持弱可观测解释；50 步差值说明有限迭代时仍有收敛差异。"
                               "需独立焦距真值判断物理准确性。"])
    result.extend(markdown_table(["问题", "实测结论", "解释范围"], conclusion_rows))
    result.extend(["", "**主要限制。** 本报告覆盖一个航拍数据集和一张 GPU。各档记录的是这次重建实际触发的 BA 调用。"
                   "估计其他数据集或 GPU 的性能需要在相应环境重新测量。合成压力测试采用生成器设定的共视结构、噪声和初值。"
                   "评估真实焦距、位姿和三维点精度需要独立真值。", "",
                   "## 附录：复现数据", ""])
    result.extend(["原始 InsightAT 快照不随 Git 历史保存，请先按 [209town 数据说明](../data/209town/README.md) "
                   "下载并解压。结果目录说明见 [209town benchmark results README](../results/209town/README.md)。", ""])
    raw = [*args.cuda_report, *args.focal_report, *args.ceres_focal_report, *args.tuning_report]
    raw.extend(Path(report["log"]) for report in native_focal)
    if ceres_report:
        raw.append(args.ceres_report)
        raw.append(Path(ceres_report["log"]))
    if sparse_report:
        raw.append(args.ceres_sparse_report)
        raw.append(Path(sparse_report["log"]))
    if scaling:
        raw.append(args.scaling_report)
        raw.extend(Path(log) for row in scaling["cases"] for log in row.get("logs", [row.get("log")]) if log)
    result.extend(markdown_table(["文件", "用途"],
                                 [[link(path, args.output),
                                   "结构化结果与逐例指标 (JSON)" if path.suffix.lower() == ".json"
                                   else "原始控制台输出 (log)"] for path in raw]))
    args.output.write_text("\n".join(result) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-report", type=Path, action="append", default=[])
    parser.add_argument("--ceres-report", type=Path)
    parser.add_argument("--ceres-sparse-report", type=Path, help="matched native SPARSE_SCHUR / CUDA_SPARSE timing JSON")
    parser.add_argument("--focal-report", type=Path, action="append", default=[],
                        help="repeat for matched --focal-prior keep and off CUDA reports")
    parser.add_argument("--ceres-focal-report", type=Path, action="append", default=[])
    parser.add_argument("--tuning-report", type=Path, action="append", default=[])
    parser.add_argument("--scaling-report", type=Path, help="synthetic scaling JSON")
    parser.add_argument("--output", type=Path, required=True, help="Markdown output")
    args = parser.parse_args()
    reports = [load(path) for path in args.cuda_report]
    if not all(r.get("mode") == "cuda" and timed_cases(r) for r in reports):
        parser.error("each --cuda-report must contain timed CUDA cases")
    inputs = [*args.cuda_report, *args.focal_report, *args.ceres_focal_report, *args.tuning_report]
    if args.ceres_report:
        inputs.append(args.ceres_report)
    if args.ceres_sparse_report:
        inputs.append(args.ceres_sparse_report)
    if args.scaling_report:
        inputs.append(args.scaling_report)
    if args.output.suffix.lower() != ".md" or args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error("--output must be a separate Markdown file")
    scale = load(args.scaling_report) if args.scaling_report else None
    if scale and scale.get("mode") != "synthetic_scaling":
        parser.error("--scaling-report requires synthetic_scaling.py output")
    native = load(args.ceres_report) if args.ceres_report else None
    sparse = load(args.ceres_sparse_report) if args.ceres_sparse_report else None
    if sparse:
        matching_settings = ("mode", "input", "timing_scope", "steps", "warmup", "repeats")
        if not native or any(native.get(key) != sparse.get(key) for key in matching_settings):
            parser.error("sparse Ceres timing requires a default timing report for the same run and timing settings")
        if sparse.get("required_backend") != "SPARSE_SCHUR:CUDA_SPARSE":
            parser.error("collect sparse Ceres timing with --require-backend SPARSE_SCHUR:CUDA_SPARSE")
    if reports:
        write_markdown(args, reports, native,
                       [load(path) for path in args.focal_report], [load(path) for path in args.ceres_focal_report],
                       [load(path) for path in args.tuning_report], scale, sparse)
    elif scale and len(inputs) == 1:
        assets = args.output.with_name(args.output.stem + "-assets")
        assets.mkdir(parents=True, exist_ok=True)
        result = ["# BA 规模扩展评测"]
        synthetic_scaling(result, scale, assets, args.output)
        raw = [args.scaling_report]
        raw.extend(Path(log) for row in scale["cases"]
                   for log in row.get("logs", [row.get("log")]) if log)
        result.extend(["", "## 原始报告", "", *(f"- {link(path, args.output)}" for path in raw)])
        args.output.write_text("\n".join(result) + "\n", encoding="utf-8")
    else:
        parser.error("provide --cuda-report or a standalone --scaling-report")
    print(args.output)


if __name__ == "__main__":
    main()
