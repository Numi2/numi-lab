#pragma once
#include "metalrobo/ArticulatedDynamics.hpp"
#include "metalrobo/WorldPack.hpp"
#include <simd/simd.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
namespace towelmotion {
using D = simd_double3;
inline std::vector<float> foldClip(const metalrobo::EngineModel &model, unsigned left, unsigned right,
                                   std::array<float, 9> initial, double hem, double destinationY,
                                   double destinationX, double gripCoordinate) {
    // Query the actual pad centers and the wrist's local longitudinal axis with the owning rigid model.
    std::array<metalrobo::ArticulatedPointQuery, 3> queries{
        {{left, {0, -.010305, .0232825}}, {right, {0, -.010305, .0232825}}, {left, {0, -.010305, .0432825}}}};
    std::array<double, 9> q, zero{};
    std::copy(initial.begin(), initial.end(), q.begin());
    auto evaluate = [&](D *pos, std::array<D, 7> *deriv) {
        std::array<metalrobo::ArticulatedPointKinematics, 3> points{};
        std::array<double, 3 * 3 * 9> J{};
        auto result = metalrobo::computeArticulatedPointJacobians(model, 0, q, zero, queries, points, J);
        if (!result.succeeded())
            throw std::runtime_error("Panda pad kinematics failed");
        for (unsigned p = 0; p < 3; ++p) {
            auto &v = points[p].position;
            pos[p] = {v[0], v[1], v[2]};
            for (unsigned j = 0; j < 7; ++j)
                deriv[p][j] = {J[27 * p + j], J[27 * p + 9 + j], J[27 * p + 18 + j]};
        }
    };
    D p[3];
    std::array<D, 7> J[3];
    evaluate(p, J);
    D origin = (p[0] + p[1]) * .5, normal = simd_normalize(p[1] - p[0]), axis = simd_normalize(p[2] - p[0]);
    auto smooth = [](double x) {
        x = std::clamp(x, 0., 1.);
        return x * x * x * (10 + x * (-15 + 6 * x));
    };
    std::vector<float> clip;
    for (unsigned tick = 1; tick <= 350; ++tick) {
        double progress = smooth((double(tick) - 18) / 205.);
        double angle = 3.141592653589793 * progress;
        // A half-circle around the crease feeds the moving half over the stationary half.
        D target = origin;
        target.y += (destinationY - origin.y) * (1 - std::cos(angle)) * .5;
        target.x += (destinationX - origin.x) * (1 - std::cos(angle)) * .5;
        target.z += (.017 - origin.z) * (1 - std::cos(angle)) * .5 + (.20 - .5 * hem) * std::sin(angle);
        target.z += .13 * smooth((double(tick) - 193) / 42.);
        // Compensate the small in-plane rotation acquired as the far half slides.
        double twist = -.065 * .5 * (1 - std::cos(angle)), cs = std::cos(twist), sn = std::sin(twist);
        auto rotate = [&](D v) { return D{cs * v.x - sn * v.y, sn * v.x + cs * v.y, v.z}; };
        D gripNormal = rotate(normal), gripAxis = rotate(axis);
        for (unsigned solve = 0; solve < 10; ++solve) {
            evaluate(p, J);
            D c = .5 * (p[0] + p[1]), e = p[1] - p[0], f = p[2] - p[0];
            D error[3] = {target - c, .6 * (simd_length(e) * gripNormal - e), .8 * (.020 * gripAxis - f)};
            if (simd_length(error[0]) + simd_length(error[1]) + simd_length(error[2]) < 2.e-5)
                break;
            std::array<D, 7> rows[3];
            for (unsigned j = 0; j < 7; ++j) {
                rows[0][j] = .5 * (J[0][j] + J[1][j]);
                rows[1][j] = .6 * (J[1][j] - J[0][j]);
                rows[2][j] = .8 * (J[2][j] - J[0][j]);
            }
            double A[7][8] = {};
            for (unsigned i = 0; i < 7; ++i) {
                A[i][i] = 2.e-5;
                for (unsigned k = 0; k < 3; ++k) {
                    A[i][7] += simd_dot(rows[k][i], error[k]);
                    for (unsigned j = 0; j < 7; ++j)
                        A[i][j] += simd_dot(rows[k][i], rows[k][j]);
                }
            }
            for (unsigned i = 0; i < 7; ++i) {
                double pivot = A[i][i];
                for (unsigned j = i; j < 8; ++j)
                    A[i][j] /= pivot;
                for (unsigned k = 0; k < 7; ++k)
                    if (k != i) {
                        double factor = A[k][i];
                        for (unsigned j = i; j < 8; ++j)
                            A[k][j] -= factor * A[i][j];
                    }
            }
            for (unsigned i = 0; i < 7; ++i)
                q[i] += std::clamp(A[i][7], -.06, .06);
        }
        double jaw = std::lerp(gripCoordinate, .039, smooth((double(tick) - 174) / 12.));
        q[7] = q[8] = jaw;
        for (unsigned j = 0; j < 9; ++j) {
            double a = (q[j] - model.defaultQ[j]) / (j < 7 ? 2.5 : .04);
            if (!std::isfinite(a) || std::abs(a) > 1)
                throw std::runtime_error("Panda fold target exceeds the actuator range");
            clip.push_back(float(a));
        }
    }
    return clip;
}
inline std::vector<float> defaultFoldClip(const metalrobo::EngineModel &model) {
    auto finger = [&](std::string_view name) {
        auto found = std::find(model.bodyNames.begin(), model.bodyNames.end(), name);
        if (found == model.bodyNames.end()) throw std::runtime_error("Panda fold requires both named fingers");
        return static_cast<unsigned>(found - model.bodyNames.begin());
    };
    return foldClip(model, finger("panda_leftfinger"), finger("panda_rightfinger"),
                    {0,.4664f,0,-2.3697f,0,2.8233f,.7853982f,.0195f,.0195f}, .08,.304,.518,.0193);
}
}
