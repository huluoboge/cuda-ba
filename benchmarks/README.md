# BA 基准

本目录包含合成场景、InsightAT 真实快照回放、结果采集脚本和发布报告。

- [209town 技术评测报告](reports/209town.md)
- [报告索引](reports/README.md)
- [209town 数据下载与解压说明](data/209town/README.md)
- [209town 机器可读结果与原始日志](results/209town/README.md)

209town 是 209 张影像的无人机航拍数据。InsightAT 在一次重建过程中记录了
417 次 BA 调用；原始快照约 3.9 GiB，通过
[GitHub Release](https://github.com/huluoboge/cuda-ba/releases/tag/benchmark-209town-2026-11-29)
分发，不放入 Git 历史。

## 回放 InsightAT 真实数据

`cba_snapshot_benchmark` 读取 InsightAT 的 IDC v1 容器和 BA 因子图 schema v2。输入可为单个
`problem.isat_ba`、单个 case 目录或含多个 case 的目录。目录内按路径顺序递归回放，可用
`--kind two_view|global|local|fixed_pose_points` 和 `--limit N` 选取子集。
构建此工具需要 nlohmann_json 3.7 或更新版本（Ubuntu 软件包 `nlohmann-json3-dev`）。
关闭 Classic PBA 时仍可构建此工具。

```sh
run=benchmarks/data/209town/ba_snapshot/run_20261129_095516_54481

# 在 CPU 上验证输入和参考解
./build/cba_snapshot_benchmark --input "$run" --check --report benchmarks/results/209town/209town-check.json

# 回放整个 run，并为每个 case 预热一次、计时三次
./build/cba_snapshot_benchmark --input "$run" --linear schur --precision fp32 \
  --cg-control graph --warmup 1 --repeats 3 --report benchmarks/results/209town/209town-fp32-graph.json

# 单独回放局部窗口或某个 case
./build/cba_snapshot_benchmark --input "$run" --kind local --limit 5
./build/cba_snapshot_benchmark --input "$run/ba_000417/problem.isat_ba"
```

- **能力**覆盖共享 Brown–Conrady 内参、逐参数固定掩码、固定位姿与点、内参上下界、观测噪声和二维 Huber 损失，以及焦距、相机中心距离和两种 Tikhonov 因子。求解继承快照里的规范约束。位姿和内参都固定时，自动走逐点精化。报告按 BA 类型统计状态，并列出每个 case 使用的约束和求解路径。
- **效果**由 CPU 对输入、CUDA 输出和保存的 Ceres 解独立重算。报告含完整目标函数、按标量残差计算的 `objective_rms`、按二维观测距离计算的未加权 `pixel_rmse`，以及 CUDA 输出与参考解的目标函数差。CUDA 输出检查固定量和上下界。默认容许在参考目标函数上增加 1%，可用 `--max-reference-excess` 调整。没有成功参考解的 case 仍检查 CUDA 目标函数和约束。
- **性能**报告每个 case 的多次计时、中位耗时、迭代轮数、求解器设备缓冲和传输字节数。计时从调用 `solveCuda` 到参数回传，包含打包、CUDA 内存分配和求解，快照读取、初值复制及 CPU 指标计算在计时之外。快照保存了 Ceres 的解和误差，未记录 Ceres 耗时。
- **自动评测**使用 `--report FILE.json` 保存逐 case 和分类汇总。批量回放遇到不支持、读取失败、求解失败或精度未达门槛的 case 会继续，最后返回 1。命令行或环境级错误返回 2。schema v1 和未识别的因子或损失会返回 `unsupported`。

### Markdown 报告和 Ceres 对照

已有 CUDA JSON 时，可以直接生成 Markdown 和耗时图。报告脚本使用 Python 3、NumPy 和 Matplotlib 3.6+。将 Markdown 和同名的 `-assets` 目录一起保留，图片会通过相对路径显示。

```sh
python3 benchmarks/snapshot_report.py \
  --cuda-report benchmarks/results/209town/209town-fp32-graph.json \
  --cuda-report benchmarks/results/209town/209town-fp32-host.json \
  --cuda-report benchmarks/results/209town/209town-fp64-graph.json \
  --cuda-report benchmarks/results/209town/209town-fp64-host.json \
  --output benchmarks/reports/209town.md
```

提供已编译的 InsightAT `isat_ba_replay` 可采集原生 Ceres 计时。每种 BA 类型内按影像数、点数和观测数排序，等间距取样，`--per-kind 0` 回放所有可计时 case。采集脚本需要 `stdbuf`，会保留回放日志，校验初始代价、残差维数和最终误差，并报告实际 Ceres 后端及线程数。

```sh
replay=/path/to/InsightAT/build/isat_ba_replay
python3 benchmarks/collect_ceres_timing.py \
  --cuda-report benchmarks/results/209town/209town-fp32-graph.json --ceres-replay "$replay" \
  --per-kind 0 --warmup 1 --repeats 3 \
  --output benchmarks/results/209town/209town-ceres-all.json

./benchmarks/regenerate_209town_report.sh
```

Ceres 时间来自原生 `ceres::Solve` 的 Total，涵盖预处理和求解。CUDA 时间涵盖打包、分配、求解和结果回传。报告分别展示完整 CUDA 分布和同一批配对 case 的分布，并标明两个计时范围。提供 FP32/FP64、Host/Graph 四种 Schur 配置时，还会按 BA 类型对同一快照做成对比较，分别汇总控制方式和数值精度的影响。

### 少影像焦距先验消融

用 `--max-images` 选小图组，用 `--focal-prior keep|off` 保留或移除焦距先验。两次运行使用相同初值和其余约束。测试记录每组焦距，关闭先验时按修改后的目标函数检查下降。Ceres 消融工具在临时快照副本中求解和采集最终内参。可对单个 case 固定不同的焦距值，观察其余变量重新优化后的代价变化。

```sh
for prior in keep off; do
  ./build/cba_snapshot_benchmark --input "$run" --kind global --max-images 15 \
    --linear schur --precision fp64 --cg-control graph --steps 300 \
    --focal-prior "$prior" --warmup 0 --repeats 1 \
    --report "benchmarks/results/209town/focal-schur-$prior.json"
done
python3 benchmarks/collect_ceres_focal.py --ceres-replay "$replay" \
  --keep benchmarks/results/209town/focal-schur-keep.json \
  --off benchmarks/results/209town/focal-schur-off.json \
  --profile ba_000004 --output benchmarks/results/209town/ceres-focal-sample.json

python3 benchmarks/snapshot_report.py \
  --cuda-report benchmarks/results/209town/209town-fp32-graph.json \
  --focal-report benchmarks/results/209town/focal-schur-keep.json \
  --focal-report benchmarks/results/209town/focal-schur-off.json \
  --ceres-focal-report benchmarks/results/209town/ceres-focal-sample.json \
  --output benchmarks/reports/209town-focal-ablation.md
```

`--linear full` 的 FullPCG 在完整阻尼正规方程上迭代，隐式应用 Gauss–Newton Hessian。`--linear schur` 的 SchurPCG 先消去点，在位姿和共享内参的隐式 Schur 补上迭代，再回代三维点。相机和内参都固定的 case 自动使用独立逐点 LM。

诊断固定迭代预算下的差距时，可以用 `--cg-tolerance` 和 `--max-cg-iterations` 跑同一批无先验 case，将额外 JSON 逐个作为 `--tuning-report` 加入 Markdown。报告将每个 case 的最终目标函数与同一步数上限的 Ceres 结果配对。

### 报告随仓库维护

209town 的原始 BA 快照解压到 `benchmarks/data/209town/`，跑出的 JSON 和原始日志放在 `benchmarks/results/209town/`，可发布的 Markdown 与图表放在 `benchmarks/reports/`。原始快照通过 GitHub Release 分发，不进入 Git 历史；结果 JSON、日志、报告和图表可以随仓库保存。这些是数据与实验记录，不放在 CMake 的 `build/` 目录。已保存的报告可以直接用仓库中的结果文件重建：

```sh
./benchmarks/regenerate_209town_report.sh
```

脚本读取 `benchmarks/results/209town/`，更新 `benchmarks/reports/209town.md` 和同目录下的 `209town-assets/`。生成后应检查报告、图表、结果 JSON 和原始日志；输入快照按照 [数据下载说明](data/209town/README.md) 获取。

### 规模扩展评测

真实快照报告按 BA 任务和观测数分档，还单独按影像数呈现全局 BA 的耗时分布，逐条列出 200 张及以上的全局 BA。每个快照记录一次 BA 调用及这次问题的影像数、点数、观测数。cuda-ba 和 InsightAT Ceres 回放同一个快照后，才能直接比较该快照的两个耗时。使用 `--per-kind 0` 回放全部快照。只需抽样时，可使用 `--per-kind 16 --scale-by observations`，按各任务内部的观测数排序并选取样本。

```sh
cmake -S . -B build/scaling -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCBA_ENABLE_CERES=ON -DCBA_ENABLE_CLASSIC_PBA=ON
cmake --build build/scaling --parallel --target cba_benchmark

python3 benchmarks/synthetic_scaling.py --benchmark build/scaling/cba_benchmark \
  --warmup 1 --repeats 3 --threads 8 --output benchmarks/results/209town/synthetic.json
python3 benchmarks/collect_ceres_timing.py \
  --cuda-report benchmarks/results/209town/209town-fp32-graph.json --ceres-replay "$replay" \
  --scale-by observations --per-kind 0 --output benchmarks/results/209town/209town-ceres-all.json
./benchmarks/regenerate_209town_report.sh
```

`snapshot_report.py` 输出可独立阅读的中文技术评测报告：开头汇总核心结论，随后说明 BA 目标、数据范围、求解器、软硬件、计时边界和评价指标，再按表格与图呈现真实快照质量、耗时分布、Ceres 对比、规模扩展和焦距先验消融。报告把 209town 的真实快照与单独生成的合成压力测试明确分开，并在附录链接机器可读结果和原始日志。

快照保存 BA 输入、原始参考解和残差指标。Ceres 的基准耗时取自 InsightAT 的 `isat_ba_replay` 重新调用求解器时打印的 `Total`。快照 v2 不保存原始耗时和后端选择。默认回放按 InsightAT 当前配置选择后端。

对照 InsightAT 的稀疏路径时，可以从现有的 Unix Makefiles 构建生成一个局部回放程序。该程序与原回放链接同一份 InsightAT 求解库，将切换门限设为 1，触发 `SPARSE_SCHUR`，再由 InsightAT 选择稀疏库。`--require-backend` 检查每次运行实际使用 cuDSS。`--case-id` 可多次指定要对照的快照。生成报告时将稀疏结果传给 `--ceres-sparse-report`。

```sh
python3 benchmarks/build_insight_sparse_replay.py --insight-build "$insightat_build" \
  --output build/scaling/isat_ba_replay_sparse
python3 benchmarks/collect_ceres_timing.py --cuda-report benchmarks/results/209town/209town-fp32-graph.json \
  --ceres-replay build/scaling/isat_ba_replay_sparse --case-id ba_000407 \
  --require-backend SPARSE_SCHUR:CUDA_SPARSE \
  --output benchmarks/results/209town/209town-ceres-sparse.json
```

合成压力测试默认从 300 张影像和 3 万点逐次翻倍到 4,800 张影像和 48 万点，每点 8 条观测。它是单独生成的 Brown BA 负载，209town 数据仍为 209 张影像；合成规模用于观察求解器随规模扩大的趋势。每档生成同一初值与观测，运行 CUDA FullPCG、SchurPCG，以及下列显式 Ceres 配置：`DENSE_SCHUR + CUDA`（GPU 稠密 Cholesky）、`SPARSE_SCHUR + CUDA_SPARSE`（cuDSS 稀疏 Cholesky）、`SPARSE_SCHUR + SuiteSparse`（CPU CHOLMOD）和 `ITERATIVE_SCHUR + SCHUR_JACOBI`（Ceres PCG）。所有 Ceres 配置均用 double 参数、显式 LM/收敛和线性迭代上限、指定 CPU 线程数；不读取 InsightAT 运行时配置，也不依赖 Ceres 的默认后端。`cba_benchmark --solver ceres|compare` 必须显式传 `--ceres-config`。扩展脚本支持多次指定 `--tier CAMERAS:POINTS`，以及只测 CUDA 的 `--without-ceres`。报告对照终点像素 RMSE，并生成耗时、吞吐量和 CUDA 设备缓冲曲线。要生成独立的合成规模报告，可只传 `--scaling-report` 和 `--output` 给报告脚本。

合成规模压力测试的完整配置矩阵、各档耗时、精度和未完成路径记录在[209town 技术评测报告第 6 节](reports/209town.md)；逐例数据和原始日志保存在 `benchmarks/results/209town/`。

### 209town 实测

`run_20261129_095516_54481` 的 417 个 case 均通过 CPU 参考解验证和两种 CUDA 配置的效果检查。测试使用 RTX 5090 D v2、驱动 590.48.01、CUDA 12.8.93 和 Release 构建。两种配置均使用 Schur、50 步上限、每例预热一次并计时三次。用上述命令复现 FP32 Graph，将 `--precision fp32 --cg-control graph` 改为 `--precision fp64 --cg-control host` 即可复现 FP64 host。

- 全部 case 的中位耗时合计为 **15.40 s（FP32 Graph）**和 **22.14 s（FP64 host）**。峰值求解器设备缓冲分别为 **105.95 MiB** 和 **156.87 MiB**。
- 按类型取各 case 耗时中位数，FP32 Graph / FP64 host 分别为两视图 **3.70 / 5.65 ms**（2 例），全局 **45.01 / 60.35 ms**（248 例），局部 **12.19 / 28.92 ms**（108 例），固定相机逐点精化 **10.58 / 10.17 ms**（59 例）。
- 全部计时样本中，CUDA 目标函数最大高出参考 **0.0021%**。全局 case `ba_000414` 有 351,823 条观测，FP32 Graph 耗时 **136.12 ms**，最终像素 RMSE **1.30809 px**。固定相机 case `ba_000417` 有 1,132,936 条观测，逐点精化耗时 **18.50 ms**，最终像素 RMSE **1.01959 px**。
- 这轮实测覆盖共享内参、局部固定变量、内参上下界、Huber、焦距和距离先验。观测噪声加权及 Tikhonov 因子由 `./build/cba_snapshot_test --cuda` 的小型数据验证。

## 仿真场景

`cba_benchmark` 生成有视野重叠的相机网格、不同深度的三维点和带噪声的像素观测。初始位姿、三维点和可动内参经过扰动。两台已知位姿的相机固定坐标系和尺度。各求解器收到同一输入。

## 固定内参速度对比

```sh
./build/cba_benchmark --scene pinhole --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 50 --repeats 3 \
  --output build/pinhole-48.pbabench
```

两边都优化位姿和点，使用已知焦距、方形像素、固定主点和平方损失。经典 PBA 接收减去主点的像素，CPU double 在接口处使用 float 数据。两边的最终像素 RMSE 用同一个评估器计算。迭代上限相同，停止规则各自独立。比较用时前应确认最终误差接近。

新版默认在基准中运行完整 PCG 和隐式 Schur PCG。用 `--linear full` 或
`--linear schur` 可只跑一种。通过 `-DCBA_ENABLE_LEGACY_CUDA=ON` 构建后，
针孔场景还会运行原版 CUDA 的两条路径。用 `--solver legacy-gpu` 可单独测原版 GPU。
原版 CUDA 使用 FP32，新版的默认线性精度为 FP64。比较用时前应核对实测的最终误差。

## 共享内参和畸变恢复

```sh
./build/cba_benchmark --scene brown --cameras 48 --points 5000 \
  --track 8 --seed 7 --noise 0.2 --steps 100 --repeats 3 \
  --output build/brown-48.pbabench
```

两台虚拟相机各有独立的一组 Brown–Conrady 内参，每组供多张图像共享。新版 CUDA 分别从相同初值运行：`cuda_frozen` 固定给定内参，`cuda_joint` 联合优化位姿、点和共享内参。经典 PBA 的 `SetFocalMask` 会对各相机自己的焦距和启用时的单参数径向畸变加软约束，无法表示这里的共享 Brown 内参块，因此此场景只比较新版的两种模式。

## 重放和判读

```sh
./build/cba_benchmark --input build/pinhole-48.pbabench --threads 8
./build/cba_benchmark --input build/brown-48.pbabench --solver joint --steps 100
```

## 固定参数与局部 BA

- `--free-poses N` 只保留中间连续的 N 个相机为自由，其余相机固定在真值上，用来模拟 local BA。`--free-poses 0` 配合固定内参（pinhole 或 `--solver frozen`）时，求解走逐点精化，不再进入 PCG。
- `--free-distortion none|k1|k1k2|k1k2k3|all` 限制联合求解时放开的畸变项。固定项保持初值，合成数据的初值为 0。

RTX 5090 D、CUDA 12.8、Schur FP64、`--cameras 256 --points 40000 --track 8 --seed 7` 的实测结果：

| 场景 | 中位耗时 | PCG 迭代 | 显存缓冲 | 最终 RMSE |
|---|---|---|---|---|
| pinhole，全部相机自由 | 26.9 ms | 67 | 139 MiB | 0.2552 px |
| pinhole，`--free-poses 32` | 19.1 ms | 9 | 71 MiB | 0.2555 px |
| pinhole，`--free-poses 0`（逐点精化） | 3.6 ms | 0 | 15 MiB | 0.2555 px |
| brown joint，`--free-distortion all` | 72.7 ms | 299 | 141 MiB | 0.2552 px |
| brown joint，`--free-distortion k1k2` | 57.0 ms | 220 | 141 MiB | 1.3971 px |

`--free-poses` 保留了全部 4 万个点，所以耗时主要花在点消元上。合成数据的真值含切向畸变，所以只放开部分畸变时 RMSE 会变大，这是模型不匹配，不是收敛问题。

## Spirula Sim3 粗修正

新版的 `--preconditioner spirula-sim3` 把参考 Spirula 的截断相机 / Sim3 粗空间修正思路接到隐式 Schur PCG 的 block-Jacobi 预条件器上。每个相机簇用 7 维 Sim3 基向量，点消元后构造并分解粗矩阵，再在 PCG 预条件步骤中施加修正。`spirula-sim3-always` 每次线性化都使用粗修正，供消融；默认 `block-jacobi` 不构造粗系统。实现针对这里的左乘旋转增量和相机中心增量重新计算基向量，没有复用 Spirula 的旋转更新公式。固定位姿和尺度规范位姿不参与粗空间。

这保留了 PBA 的核心路线：按观测并行线性化、消去 3D 点、用 PCG 求相机与共享内参系统；Sim3 是预条件器上的补充。它是独立实现，不是 Spirula 源码的逐行移植，也没有替换整个求解器。粗修正增加簇间耦合，可能减少 CG 轮数；代价是额外矩阵构造、Cholesky 和每轮 PCG 的粗空间求解。是否有收益取决于场景的尺度/位姿低频误差和规模。

在 RTX 5090 D v2 / CUDA 12.8 上，对同一份 300 相机、30k 点、240k 观测、两组共享 Brown 内参的合成数据，50 步上限、3 次重复：

| 配置 | 中位数 | PCG 轮数 | 粗矩阵构建 / 应用 | 像素 RMSE | 设备缓冲 |
|---|---:|---:|---:|---:|---:|
| block-Jacobi Schur | 72.61 ms | 328 | 0 / 0 | 0.25434 px | 110.19 MiB |
| Spirula 自适应 Sim3 | 105.65 ms | 312 | 3 / 214 | 0.25434 px | 181.06 MiB |
| 每轮都用 Sim3 | 105.34 ms | 257 | 4 / 315 | 0.25434 px | 181.06 MiB |

这个规模下，粗修正没有抵消自身开销：自适应模式多花约 45% 时间，只少 5% 的 CG 轮数；强制模式少 22% 的 CG 轮数，但仍多花约 45% 时间并多用约 71 MiB。它目前是可切换的实验预条件器，不应当作速度默认值。大型、弱约束且以相机簇低频运动为主的 BA 可能更适合它，需用真实数据确认。

`--allocation sync|async-pool` 可对照 `cudaMalloc` 与 CUDA stream-ordered pool 分配。相同的 300 相机 Brown 数据上，Schur 中位数分别为 74.23 ms 和 71.98 ms，误差与解相同；这个约 3% 差异不足以证明稳定加速。分配器模式使用默认 CUDA stream，因此没有隐藏的跨 stream 同步条件。

在相同 300 相机针孔输入、240k 观测、8 CPU 线程、50 步上限和 3 次重复下，测得：旧版 CPU double 526.42 ms；旧版 CUDA 完整 / Schur 28.62 / 26.30 ms；新版 CUDA 完整 / Schur 30.79 / 23.24 ms。所有路径最终像素 RMSE 都是 0.25431 px 左右。新版 Schur 用 62 次 CG，旧版 CUDA Schur 用 142 次；新版设备缓冲约 110.19 MiB，旧版约 50.64 MiB。新版当前使用 FP64，旧版 CUDA 使用 FP32；这个小型合成数据上的相近结果不代表真实数据上的泛化。

新版仍然是 PBA 风格的专用 BA 求解器：按观测并行线性化，Schur 消去每个三维点，以矩阵自由 PCG 解缩减相机/共享内参系统；完整 PCG 路径也保留作对照。它的 CUDA 内核与分配策略由本库控制，能直接表达共享 Brown–Conrady 参数块和固定变量。与通用求解框架相比，收益是问题结构和 GPU 数据流可以按 BA 定制；成本是需要自行维护投影模型、雅可比、预条件器、数值稳定性和测试。

`--solver ceres` 使用同一份输入和平方损失，线性求解强制为 `SPARSE_SCHUR` + `CUDA_SPARSE`（cuDSS）。配置时按 CUDA 主版本选择 `libcudss/<major>`，避免无版本号的 cuDSS 包落到需要 `libcublas.so.13` 的树。位姿用角轴加平移，共享 Brown 内参是独立参数块，固定标记与输入一致。它不包含在 `--solver all` 里。计时包含构建 Ceres 问题、求解和写回。

```sh
./build/cba_benchmark --scene pinhole --cameras 300 --points 30000 \
  --track 8 --seed 7 --noise 0.2 --threads 8 --steps 20 --warmup 1 --repeats 3 \
  --solver ceres
./build/cba_benchmark --input build/pinhole-300.pbabench --solver cuda --linear schur \
  --precision fp32 --stream async --cg-control graph --steps 20 --warmup 1 --repeats 3
```

- **时间**包括适配器打包、求解和结果回传。数据生成、读写以及误差评估在计时之外。`first_ms` 为预热后的第一轮计时，也会报告重复中位数和范围。未预热时，进程第一次调用 CUDA 求解器包括 CUDA 初始化。
- **迭代和显存**报告累计 PCG 轮数和求解器自报的设备缓冲占用，后者不包括驱动和库的内部开销。
- **RMSE** 按每条观测的二维像素距离计算。另报相机中心和三维点对仿真真值的欧氏 RMSE。带畸变的场景还报告每组内参和其在归一化网格上的像素映射 RMSE。多阶径向系数可能互相补偿，网格误差也能反映整个投影模型的恢复程度。
- **输入格式**是文本 `CBABENCH2`。头部依次为场景名、相机数、点数、内参组数和观测数。然后是初始参数与真值参数，均按内参组（掩码及九个参数）、相机（组号、固定标记、行主序的世界到相机旋转 R 和相机中心 C）、点（固定标记、XYZ）的顺序写入。末尾每行是相机索引、点索引、u、v 和观测尺度。索引从 0 起。
- 这是合成场景的受控对比。真实航拍的共视结构、异常观测和初值不同，应单独测量。

## FP32、CUDA stream 和 PCG Graph

- `--precision fp32` 将线性化后的雅可比、残差、PCG 向量、点积及主要矩阵向量运算改为 FP32。投影、LM 代价和参数更新使用 FP64，块 Gram 矩阵、Cholesky、点消元的局部累加和 Sim3 粗系统也保留 FP64。API 默认使用 FP64。
- `--stream async` 使用独享的非阻塞 CUDA stream，cuBLAS、cuSOLVER、内核和拷贝都遵循同一条 stream 的顺序。初始状态只上传一份，试探状态由 GPU 写入。输入和最终输出来自常规主机内存，实际拷贝能否与主机工作重叠取决于 CUDA 的分页内存处理。每次调用仍同步返回求解结果。
- `--cg-control graph` 需要 CUDA Toolkit 12.4+ 以及非阻塞 stream。GPU 根据收敛判据结束 PCG，主机将代价和 PCG 状态合并到每个 LM 步的一次回传。启用 Sim3 的 LM 步使用原来的主机分批控制。CUDA 机制见 [NVIDIA Conditional Graph Nodes 文档](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#conditional-graph-nodes)。
- 正规方程和 Cholesky 的块对角存储按块宽度分配。3D 点每块占 6 个元素，位姿占 21 个，共享内参占 45 个。
- 位姿与内参的雅可比和点雅可比单独存放。Schur 点消元每次只读相关观测的六个点导数。
- `host_checkpoints` 统计显式等待求解状态和输出的次数。`h2d_bytes` 和 `d2h_bytes` 统计求解器发出的拷贝，不包含 CUDA 库内部的传输。`device_buffers_mib` 统计本库拥有的设备缓冲，包括 Graph 路径的 4 MiB cuBLAS 工作区。

复现 320 万观测的合成数据，其他两档使用相同参数，把相机数和点数改为 300 / 30,000 或 1,200 / 160,000：

```sh
./build/cba_benchmark --scene brown --cameras 3000 --points 400000 \
  --track 8 --seed 7 --noise 0.2 --solver joint --linear schur \
  --steps 1 --repeats 1 --output build/brown-3000.pbabench
./build/cba_benchmark --input build/brown-3000.pbabench --solver joint --linear schur \
  --steps 50 --warmup 1 --repeats 5 --precision fp32 --stream async --cg-control graph
```

### 扩大规模后的消融结果

RTX 5090 D v2，CUDA 12.8.93，驱动 590.48.01，Intel Core Ultra 7 270K Plus。Release 构建，平方损失，两组共享 Brown 内参联合优化，隐式 Schur，block-Jacobi。每档先预热一次，再计时五次。下面每项依次为 FP64 主机分批、FP64 Graph、FP32 主机分批、FP32 Graph 的中位耗时，均使用非阻塞 stream 和同步分配。

- **300 相机，24 万观测**：67.25 / 54.54 / 65.56 / 52.89 ms。像素 RMSE 为 0.25433723。FP32 Graph 加速 1.27×，设备缓冲从 92.57 降到 59.23 MiB。
- **1,200 相机，128 万观测**：497.64 / 435.35 / 389.99 / 338.68 ms。像素 RMSE 为 0.25443949。FP32 Graph 加速 1.47×，设备缓冲从 493.39 降到 298.25 MiB。
- **3,000 相机，320 万观测**：1176.72 / 1044.77 / 910.54 / 807.19 ms。像素 RMSE 为 0.25454992。FP32 Graph 加速 1.46×，设备缓冲从 1233.47 降到 739.62 MiB。两者都接受 12 个 LM 步，分别为 294 和 377 次 PCG。相机中心与点的 RMSE 分别约为 0.000303 和 0.002476（场景单位）。

从上一发布提交 `cdc9145` 重新构建并重放最大档，五次运行的 FP64 Schur 中位数为 1688.99 ms，设备缓冲为 1468.00 MiB，最终像素 RMSE 为 0.25454992。包含新布局、精度和控制流改动的 FP32 Graph 整体为 2.09× 加速，设备缓冲约减半。上一提交的五次运行包含一次冷启动，其首轮为 1972.97 ms。

只切换到非阻塞 stream 时，FP64 主机分批在三档的中位数是 67.25 / 497.64 / 1176.72 ms，默认 stream 是 66.09 / 499.87 / 1195.06 ms。单独切换 stream 未显示一致的加速。相对于同步分配，FP32 Graph + 异步内存池的三档中位数为 53.62 / 337.39 / 841.64 ms，也未显示一致的加速。Graph 下使用 FP32 会减少显存访问量。此数据的 PCG 次数增加，端到端收益小于缓冲缩减幅度。

320 万观测下，FP32 主机分批向主机报告 68 次，Graph 报告 14 次。两者每次都上传约 171.20 MB 并返回约 13.11 MB，绝大部分字节属于输入和最终参数。Graph 减少了主机调度和分批末尾的多余 PCG 工作。去掉试探缓冲的重复上传，让参数输入少拷贝约 13.11 MB。紧凑块的额外索引增加约 4.84 MB，两个改动合计使上传减少约 8.28 MB。

保持 FP32 Graph 与其他设置一致，拆分相机和点雅可比之前，三档中位数为 54.72 / 507.40 / 1292.47 ms。拆分后的同轮 A/B 为 53.48 / 318.72 / 807.47 ms，设备缓冲大小和像素 RMSE 一致。块矩阵紧凑存储另外在最大档省了 234.52 MiB，单独改这部分时端到端差异处于计时波动范围内。

### Nsight 分析

320 万观测的 FP32 Graph 路径，启用 CUDA Graph 节点跟踪，包含一次预热和两次实测。拆分雅可比后，每次 Schur 点消元的 GPU 内核中位数从 1.189 ms 降到 0.208 ms，占 GPU 内核时间的比例从 39.8% 降到 10.9%。现在 \(J^\top y\) 占 57.3%，\(Jx\) 占 21.6%，块 Gram 构建占 5.3%。GPU 上传及下载共约 30.3 ms，平均每次求解约 10.1 ms。分析器计时只用于定位成本，端到端数据取自未开启跟踪的实验。

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
  -o build/brown-3000-profile ./build/cba_benchmark --input build/brown-3000.pbabench \
  --solver joint --linear schur --precision fp32 --cg-control graph --warmup 1 --repeats 2
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum build/brown-3000-profile.nsys-rep
```

### 经典 PBA 与 Spirula

- **针孔，1,200 相机、128 万观测**：经典 PBA CPU double（8 线程）为 2560.12 ms，经典 PBA CUDA FP32 Schur 为 109.72 ms，新版 FP32 Graph Schur 为 108.56 ms。三者最终像素 RMSE 约 0.2544572。两条 GPU 路径耗时接近，经典 PBA 用 269.83 MiB，新版用 298.25 MiB。这里测试固定内参，经典 PBA 的 GPU 实现仍是有效的速度基线。
- **共享 Brown 内参，同等规模**：参考 Spirula 思路的自有 Sim3 修正把 CG 从 415 次减到 356 次，执行 3 次粗矩阵构建，耗时从 338.68 增至 490.76 ms，设备缓冲从 298.25 增至 674.43 MiB，像素 RMSE 均为 0.25443949。启用粗修正的步使用主机分批 PCG，整体有 45 次主机检查，有 5 步仍用 Graph。此次耗时包括粗修正和控制方式切换，结果反映当前 CUDA 实现的表现。
