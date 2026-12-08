// Primal Newton solve for mixed scalar constraints and elliptic contact blocks.
// Evaluate the regularized cone locally; the only globally coupled unknown is
// generalized acceleration. All contacts contribute to the same Hessian.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <mujoco/mujoco.h>
#include <vector>

namespace numi {
class EllipticContactSolve {
  using Vec = std::vector<mjtNum>;
  int nv;
  Vec gradient, direction, trial, tangentRow, combinedRow, offset;
  const double *jacobian = nullptr, *inertia = nullptr;
  const mjData *state = nullptr;
  double *force = nullptr;

  void addOuter(double *H, const double *row, double gain) const {
    if (!H || gain == 0) return;
    for (int j = 0; j < nv; ++j) {
      if (!row[j]) continue;
      for (int k = 0; k <= j; ++k) H[j * nv + k] += gain * row[j] * row[k];
    }
  }

  // Let b = aref - J*a. The force maximizes b*f - f'R*f/2 inside the
  // physical friction cone. In normalized tangential coordinates the
  // regularization R_t * mu_t^2 is common to all axes of this contact.
  void contact(int first, const mjContact &c, const std::array<double, 6> &b, double *H) {
    const double *normalRow = jacobian + first * nv;
    const double *R = state->efc_R + first;
    std::array<double, 6> unit{};
    double squared = 0;
    for (int j = 1; j < c.dim; ++j) {
      unit[j] = c.friction[j - 1] * b[j];
      squared += unit[j] * unit[j];
    }
    const double radius = std::sqrt(squared);
    if (b[0] + radius <= 0) {
      std::fill_n(force + first, c.dim, 0);
      return;
    }
    const double tangentR = R[1] * c.friction[0] * c.friction[0];
    if (tangentR * b[0] >= R[0] * radius) {
      for (int j = 0; j < c.dim; ++j) {
        const double stiffness = state->efc_D[first + j];
        force[first + j] = stiffness * b[j];
        addOuter(H, normalRow + j * nv, stiffness);
      }
      return;
    }
    const double stiffness = 1 / (R[0] + tangentR);
    const double pressure = stiffness * (b[0] + radius);
    force[first] = pressure;
    if (H) std::fill(tangentRow.begin(), tangentRow.end(), 0);
    for (int j = 1; j < c.dim; ++j) {
      const double mu = c.friction[j - 1];
      const double weight = mu * (unit[j] / radius);
      force[first + j] = pressure * weight;
      if (H) {
        const double *row = normalRow + j * nv;
        mju_addToScl(tangentRow.data(), row, weight, nv);
        addOuter(H, row, (pressure / radius) * mu * mu);
      }
    }
    if (H) {
      mju_add(combinedRow.data(), normalRow, tangentRow.data(), nv);
      addOuter(H, combinedRow.data(), stiffness);
      addOuter(H, tangentRow.data(), -pressure / radius);
    }
  }

  void evaluate(const double *a, double *H) {
    const auto *d = state;
    mju_sub(offset.data(), a, d->qacc_smooth, nv);
    mju_mulMatVec(gradient.data(), inertia, offset.data(), nv, nv);
    if (H) std::copy_n(inertia, nv * nv, H);
    for (int i = 0; i < d->nefc;) {
      const bool cone = d->efc_type[i] == mjCNSTR_CONTACT_ELLIPTIC;
      const int width = cone ? d->contact[d->efc_id[i]].dim : 1;
      std::array<double, 6> b{};
      for (int j = 0; j < width; ++j)
        b[j] = d->efc_aref[i+j] - mju_dot(jacobian + (i+j)*nv, a, nv);
      if (cone) {
        contact(i, d->contact[d->efc_id[i]], b, H);
      } else {
        const double raw = b[0] * d->efc_D[i];
        double load = raw;
        if (d->efc_type[i] == mjCNSTR_FRICTION_DOF || d->efc_type[i] == mjCNSTR_FRICTION_TENDON)
          load = std::clamp(raw, -d->efc_frictionloss[i], d->efc_frictionloss[i]);
        else if (d->efc_type[i] != mjCNSTR_EQUALITY)
          load = std::max(0.0, raw);
        force[i] = load;
        if (load == raw) addOuter(H, jacobian + i * nv, d->efc_D[i]);
      }
      for (int j = 0; j < width; ++j)
        mju_addToScl(gradient.data(), jacobian + (i+j)*nv, -force[i+j], nv);
      i += width;
    }
  }

public:
  explicit EllipticContactSolve(int n) : nv(n), gradient(n), direction(n),
      trial(n), tangentRow(n), combinedRow(n), offset(n) {}

  bool solve(mjData *d, const double *J, const double *M, double *H,
             double *loads, int &maxIterations) {
    jacobian = J; inertia = M; state = d; force = loads;
    // Acceleration is initialized to the unconstrained solution by the caller.
    double scale = 1;
    for (int k = 0; k < nv; ++k) scale = std::max(scale, std::abs(d->qfrc_smooth[k]));
    for (int iteration = 1; iteration <= 64; ++iteration) {
      evaluate(d->qacc, H);
      maxIterations = std::max(maxIterations, iteration);
      if (mju_norm(gradient.data(), nv) <= 1e-10 * scale) return true;
      if (mju_cholFactor(H, nv, 0) != nv) return false;
      mju_cholSolve(direction.data(), H, gradient.data(), nv);
      mju_scl(direction.data(), direction.data(), -1, nv);
      const double initialSlope = mju_dot(direction.data(), gradient.data(), nv);
      if (!(initialSlope < 0)) return false;
      auto slopeAt = [&](double t) {
        mju_addScl(trial.data(), d->qacc, direction.data(), t, nv);
        evaluate(trial.data(), nullptr);
        return mju_dot(direction.data(), gradient.data(), nv);
      };
      double step = 1;
      if (slopeAt(step) > -0.01 * initialSlope) {
        double lo = 0, hi = 1;
        for (int cut = 0; cut < 26; ++cut) {
          const double mid = (lo + hi) / 2;
          if (slopeAt(mid) < 0) lo = mid;
          else hi = mid;
        }
        step = (lo + hi) / 2;
      }
      mju_addToScl(d->qacc, direction.data(), step, nv);
    }
    return false;
  }
};
} // namespace numi
