# 209town BA 快照数据

209town 是一次无人机航拍重建数据，共有 209 张源影像。InsightAT 在重建
过程中对每次 Bundle Adjustment（BA）调用保存快照，因此本数据包含 417 个
BA 子问题；417 个快照不是 417 张影像。

- InsightAT run：`run_20261129_095516_54481`
- 快照目录：`ba_snapshot/run_20261129_095516_54481`
- 快照文件：417 个 `problem.isat_ba`
- 格式：IDC v1 容器、BA factor graph schema v2
- 解压后大小：约 3.9 GiB（4,150,087,680 bytes）

每个快照保存一次 BA 调用所需的输入、约束、初值、参考求解结果和残差
指标。原始快照不记录原始求解耗时；报告中的 Ceres 耗时来自 InsightAT
的 `isat_ba_replay` 对相同快照的重新求解。

## 获取数据

原始快照不进入 Git 历史，通过 GitHub Release 分发：

- [209town BA snapshot Release](https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29)
- [下载压缩包](https://github.com/huluoboge/cuda-ba/releases/download/benchmark-209town-2026-11-29/209town-ba-snapshot-run_20261129_095516_54481.tar.zst)
- [下载 SHA-256 校验文件](https://github.com/huluoboge/cuda-ba/releases/download/benchmark-209town-2026-11-29/SHA256SUMS)

从仓库根目录下载并解压：

```sh
release_dir=/tmp/cuda-ba-209town-release
mkdir -p "$release_dir"
curl -L \
  -o "$release_dir/209town-ba-snapshot-run_20261129_095516_54481.tar.zst" \
  https://github.com/huluoboge/cuda-ba/releases/download/benchmark-209town-2026-11-29/209town-ba-snapshot-run_20261129_095516_54481.tar.zst
curl -L \
  -o "$release_dir/SHA256SUMS" \
  https://github.com/huluoboge/cuda-ba/releases/download/benchmark-209town-2026-11-29/SHA256SUMS
(cd "$release_dir" && sha256sum -c SHA256SUMS)
mkdir -p benchmarks/data/209town/ba_snapshot
tar --zstd \
  -xf "$release_dir/209town-ba-snapshot-run_20261129_095516_54481.tar.zst" \
  -C benchmarks/data/209town/ba_snapshot
```

解压后运行 benchmark：

```sh
run=benchmarks/data/209town/ba_snapshot/run_20261129_095516_54481
./build/cba_snapshot_benchmark --input "$run" \
  --check --report build/209town-check.json
```
