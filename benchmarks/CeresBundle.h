// SPDX-License-Identifier: MIT
#pragma once

#include "BrownBundle.h"

#include <cstdint>
#include <string>

namespace cba::bench {

struct CeresSolveResult {
    int steps = 0;
    int64_t linear_iterations = 0;
    std::string error;
    bool ok = false;
};

// Explicit Ceres solver presets on the same Brown residual and squared loss.
// Timing in the benchmark includes building the Ceres problem.
CeresSolveResult solveCeres(cba::Problem& problem, int max_steps, int threads, const std::string& config);

} // namespace cba::bench
