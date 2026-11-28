// SPDX-License-Identifier: MIT
#pragma once

#include "BrownBundle.h"

#include <string>

namespace cba::bench {

enum class Scene { Pinhole, Brown };

struct SceneOptions {
    Scene scene = Scene::Pinhole;
    int cameras = 48;
    int points = 5000;
    int track = 8;
    unsigned seed = 7;
    double noise = 0.2;
};

struct Dataset {
    Scene scene;
    cba::Problem initial;
    cba::Problem truth;
};

Dataset simulate(const SceneOptions& options);
Dataset load(const std::string& path);
void save(const Dataset& dataset, const std::string& path);

} // namespace cba::bench
