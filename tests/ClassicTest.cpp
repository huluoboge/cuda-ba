// SPDX-License-Identifier: MIT
#include <pba/pba.h>

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    constexpr int camera_count = 3;
    constexpr int point_count = 20;
    constexpr float focal = 800;
    std::vector<CameraT> cameras(camera_count);
    std::vector<Point3D> points(point_count);
    std::vector<Point2D> pixels;
    std::vector<int> point_indices, camera_indices;

    for (int i = 0; i < camera_count; ++i) {
        const float zero_rotation[3]{};
        cameras[i].SetRodriguesRotation(zero_rotation);
        cameras[i].SetFocalLength(focal);
        cameras[i].t[0] = float(i - 1) * 0.5f;
        cameras[i].t[1] = cameras[i].t[2] = 0;
    }

    for (int i = 0; i < point_count; ++i) {
        const float x = float(i % 5 - 2) * 0.3f;
        const float y = float(i / 5 - 2) * 0.4f;
        const float z = 3 + float(i % 3) * 0.2f;
        points[i].SetPoint(x + 0.05f, y - 0.03f, z + 0.1f);
        for (int j = 0; j < camera_count; ++j) {
            pixels.emplace_back(focal * (x + cameras[j].t[0]) / z, focal * y / z);
            point_indices.push_back(i);
            camera_indices.push_back(j);
        }
    }

    ParallelBA solver(ParallelBA::PBA_CPU_DOUBLE);
    solver.GetInternalConfig()->__verbose_level = 0;
    solver.SetFixedIntrinsics(true);
    solver.SetCameraData(cameras.size(), cameras.data());
    solver.SetPointData(points.size(), points.data());
    solver.SetProjection(pixels.size(), pixels.data(), point_indices.data(), camera_indices.data());
    solver.SetNextBundleMode(ParallelBA::BUNDLE_ONLY_STRUCTURE);
    const int steps = solver.RunBundleAdjustment();
    const float before = solver.GetInternalConfig()->GetInitialMSE();
    const float after = solver.GetMeanSquaredError();
    if (steps <= 0 || !std::isfinite(after) || !(after < before * 0.01f)) {
        std::cerr << "Classic PBA did not converge: " << before << " -> " << after << '\n';
        return 1;
    }
    std::cout << "Classic PBA: " << before << " -> " << after << '\n';
}
