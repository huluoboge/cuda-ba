// SPDX-License-Identifier: MIT
#pragma once

#include "BrownBundle.h"
#include <cmath>

#ifdef __CUDACC__
#define CBA_BROWN_HD __host__ __device__
#else
#define CBA_BROWN_HD
#endif

namespace cba {

struct Projection {
    double pixel[2];
    double xyz[2][3];
    double intr[2][IntrinsicCount];
};

CBA_BROWN_HD inline bool project(const double* k, const double* q, Projection& out,
                                 bool derivatives, bool algebraic = false) {
    if (algebraic ? q[2] == 0 : !(q[2] > 1e-12) || !(k[Fx] > 0) || !(k[Aspect] > 0)) return false;

    const double iz = 1 / q[2];
    const double x = q[0] * iz, y = q[1] * iz;
    const double xx = x * x, yy = y * y, xy = x * y;
    const double r2 = xx + yy, r4 = r2 * r2;
    const double rad = 1 + r2 * (k[K1] + r2 * (k[K2] + r2 * k[K3]));
    // Bentley order: P1 dominates horizontal distortion, P2 vertical.
    const double p1 = k[P1], p2 = k[P2];
    const double dx = x * rad + 2 * p2 * xy + p1 * (r2 + 2 * xx);
    const double dy = y * rad + 2 * p1 * xy + p2 * (r2 + 2 * yy);
    const double fx = k[Fx], fy = fx * k[Aspect];
    out.pixel[0] = fx * dx + k[Cx];
    out.pixel[1] = fy * dy + k[Cy];
    if (!derivatives) return true;

    const double slope = 2 * (k[K1] + 2 * k[K2] * r2 + 3 * k[K3] * r4);
    const double cross = slope * xy + 2 * p2 * x + 2 * p1 * y;
    out.xyz[0][0] = fx * iz * (rad + slope * xx + 2 * p2 * y + 6 * p1 * x);
    out.xyz[0][1] = fx * iz * cross;
    out.xyz[1][0] = fy * iz * cross;
    out.xyz[1][1] = fy * iz * (rad + slope * yy + 2 * p1 * x + 6 * p2 * y);
    for (int row = 0; row < 2; ++row)
        out.xyz[row][2] = -out.xyz[row][0] * x - out.xyz[row][1] * y;

    const double radial[3] = {r2, r4, r2 * r4};
    out.intr[0][Fx] = dx;
    out.intr[1][Fx] = k[Aspect] * dy;
    out.intr[0][Aspect] = 0;
    out.intr[1][Aspect] = fx * dy;
    out.intr[0][Cx] = out.intr[1][Cy] = 1;
    out.intr[0][Cy] = out.intr[1][Cx] = 0;
    for (int i = 0; i < 3; ++i) {
        out.intr[0][K1 + i] = fx * x * radial[i];
        out.intr[1][K1 + i] = fy * y * radial[i];
    }
    out.intr[0][P1] = fx * (r2 + 2 * xx);
    out.intr[0][P2] = fx * 2 * xy;
    out.intr[1][P1] = fy * 2 * xy;
    out.intr[1][P2] = fy * (r2 + 2 * yy);
    return true;
}

CBA_BROWN_HD inline void cameraPoint(const Pose& pose, const double* xyz, double* camera) {
    const double d[3]{xyz[0] - pose.center[0], xyz[1] - pose.center[1], xyz[2] - pose.center[2]};
    for (int row = 0; row < 3; ++row)
        camera[row] = pose.rotation[3 * row] * d[0] + pose.rotation[3 * row + 1] * d[1] +
                      pose.rotation[3 * row + 2] * d[2];
}

// Columns: rotation step, center step, intrinsics, point. Fixed flags are ignored here;
// the solver drops fixed columns from its layout instead.
template<class Real>
struct JacobianT {
    Real x[18], y[18];
};
using Jacobian = JacobianT<double>;

template<class Real>
CBA_BROWN_HD inline void linearize(const Pose& pose, const double* camera,
                                   const Projection& projection, double weight,
                                   JacobianT<Real>& jacobian) {
    for (int row = 0; row < 2; ++row) {
        const double* d = projection.xyz[row];
        const double a = camera[0], b = camera[1], c = camera[2];
        Real* values = row == 0 ? jacobian.x : jacobian.y;
        values[0] = weight * (d[2] * b - d[1] * c);
        values[1] = weight * (d[0] * c - d[2] * a);
        values[2] = weight * (d[1] * a - d[0] * b);
        for (int i = 0; i < 3; ++i) {
            const double point = weight *
                (d[0] * pose.rotation[i] + d[1] * pose.rotation[3 + i] + d[2] * pose.rotation[6 + i]);
            values[i + 3] = -point;
            values[i + 15] = point;
        }
        for (unsigned i = 0; i < IntrinsicCount; ++i)
            values[i + 6] = weight * projection.intr[row][i];
    }
}

// Left-multiplies the rotation by exp(step[0..2]) and adds step[3..5] to the center.
CBA_BROWN_HD inline Pose updatePose(Pose pose, const double* step) {
    if (pose.fixed) return pose;
    const double x = step[0], y = step[1], z = step[2];
    const double angle2 = x * x + y * y + z * z;
    double s = 1 - angle2 / 6;
    double c = 0.5 - angle2 / 24;
    if (angle2 > 1e-8) {
        const double angle = sqrt(angle2);
        const double half_sine = sin(0.5 * angle);
        s = sin(angle) / angle;
        c = 2 * half_sine * half_sine / angle2;
    }
    const double r[9] = {
        1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y,
        c * y * x + s * z, 1 - c * (x * x + z * z), c * y * z - s * x,
        c * z * x - s * y, c * z * y + s * x, 1 - c * (x * x + y * y),
    };
    Pose out = pose;
    for (int i = 0; i < 3; ++i) {
        out.center[i] += step[i + 3];
        for (int j = 0; j < 3; ++j)
            out.rotation[3 * i + j] = r[3 * i] * pose.rotation[j] +
                r[3 * i + 1] * pose.rotation[3 + j] + r[3 * i + 2] * pose.rotation[6 + j];
    }
    return out;
}

} // namespace cba

#undef CBA_BROWN_HD
