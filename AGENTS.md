# Repository Guidelines

## Project Structure & Module Organization

- `src/` contains the MIT-licensed CUDA bundle adjustment library (`cba::cba`). `BrownBundle.h` exposes the solver API, `BrownBundle.cu` implements it, and `BrownProjection.h` holds the Brown–Conrady projection and Jacobians.
- `tests/` contains standalone C++ test programs registered with CTest. `benchmarks/` contains synthetic scene generation, dataset replay, and solver comparisons. See `benchmarks/README.md` for benchmark options.
- `third_party/pba/` contains the GPLv3 Classic PBA baseline. Keep it separate from the core library. `cmake/` contains the installed package configuration template.

## Build, Test, and Development Commands

Use CMake 3.24 or later, a C++17 compiler, and the CUDA Toolkit with cuBLAS and cuSOLVER. Replace `120` with the architecture of your target GPU.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cba_test --cuda
./build/cba_benchmark --scene pinhole --seed 7 --repeats 3
```

The build produces the libraries and local executables. CTest runs the registered CPU checks. The `--cuda` flag adds the GPU solver checks, and the benchmark measures repeatable synthetic runs. For a core-only build, configure with `-DCBA_ENABLE_CLASSIC_PBA=OFF -DCBA_BUILD_BENCHMARK=OFF`.

## Coding Style & Naming Conventions

Use four spaces per indentation level and opening braces on the same line. Follow the core code's `cba` namespace, PascalCase types, lowerCamelCase functions, and snake_case option fields. Match adjacent code when editing vendored PBA. The repository has no configured formatter or linter.

## Testing Guidelines

Follow the `*Test.cpp` pattern and use descriptive CTest names such as `brown_projection_and_jacobians`. Use finite differences to check Jacobian changes and run `./build/cba_test --cuda` for solver changes. CUDA Graph checks are compiled with CUDA Toolkit 12.4 or later. There is no configured coverage threshold.

## Commit & Pull Request Guidelines

Use short, imperative commit subjects, following the existing example `Add cuda bundle adjustment.`. In pull requests, summarize the change, link relevant issues, and list the checks you ran. For performance changes, include the benchmark command, GPU and CUDA versions, timing, and final pixel RMSE.
