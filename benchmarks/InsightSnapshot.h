// SPDX-License-Identifier: MIT
#pragma once

#include "BrownBundle.h"

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace cba::bench {

struct UnsupportedSnapshot : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct SnapshotReference {
    Problem values;
    double stored_rms;
    size_t stored_residuals;
    bool success, ceres;
};

struct InsightSnapshot {
    Problem initial;
    std::optional<SnapshotReference> reference;
    std::string id, run_id, kind, stage;
    double huber_delta = 0;
};

struct SnapshotMetrics {
    double objective, objective_rms, pixel_rmse;
    size_t residuals, nonpositive_depth;
};

std::optional<InsightSnapshot> readInsightSnapshot(const std::filesystem::path& path,
                                                    std::string_view kind = {}, size_t max_images = 0);
SnapshotMetrics measureSnapshot(const InsightSnapshot& snapshot, const Problem& state);
void checkSnapshotConstraints(const Problem& initial, const Problem& state,
                              double rotation_tolerance = 0);

} // namespace cba::bench
