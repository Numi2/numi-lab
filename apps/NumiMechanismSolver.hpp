// Numerical solver for rigid workbench models.
// Each row force is the projection of (reference - J*a)/R onto its force
// bounds.
#pragma once
#include "NumiEllipticContact.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <vector>

namespace numi {
class MechanismSolver {
  using Vec = std::vector<double>;
  enum Region : unsigned char { zero, elastic, lower, upper };
  static constexpr int maxRows = 512;
  const mjModel *m;
  int n;
  Vec mass, hessian, rhs, denseRows, response;
  std::array<Region, maxRows> region{};
  std::array<double, maxRows> forces{};
  int previousRows = -1;
  bool sparse;
  bool optimized;
  bool observedFactor = false;
  std::array<int, maxRows> coordinate;
  double velocityProjection(const double *J, const double *a, int i) const {
    const int axis = optimized ? coordinate[i] : -1;
    return axis >= 0 ? J[i * n + axis] * a[axis] : dot(J + i * n, a, n);
  }
  EllipticContactSolve elliptic;
  MechanismFactor factor;

  static double dot(const double *x, const double *y, int size) {
    double sum = 0;
    for (int i = 0; i < size; ++i)
      sum += x[i] * y[i];
    return sum;
  }
  const double *rows(const mjData *d) {
    if (!sparse)
      return d->efc_J;
    denseRows.assign(d->nefc * n, 0);
    for (int i = 0; i < d->nefc; ++i)
      for (int j = d->efc_J_rowadr[i];
           j < d->efc_J_rowadr[i] + d->efc_J_rownnz[i]; ++j)
        denseRows[i * n + d->efc_J_colind[j]] = d->efc_J[j];
    return denseRows.data();
  }
  Region classify(const mjData *d, int i, double raw) const {
    switch (d->efc_type[i]) {
    case mjCNSTR_EQUALITY:
      return elastic;
    case mjCNSTR_FRICTION_DOF:
    case mjCNSTR_FRICTION_TENDON:
      if (raw < -d->efc_frictionloss[i])
        return lower;
      if (raw > d->efc_frictionloss[i])
        return upper;
      return elastic;
    default:
      return raw > 0 ? elastic : zero;
    }
  }
  double force(const mjData *d, int i, Region r, double raw) const {
    switch (r) {
    case lower:
      return -d->efc_frictionloss[i];
    case upper:
      return d->efc_frictionloss[i];
    case elastic:
      return raw;
    default:
      return 0;
    }
  }

  // Directional derivative of the convex, piecewise-quadratic objective.
  // A bracketed minimum crosses switching faces without cycling between them.
  void dampStep(const mjData *d, const double *J, const Vec &start, double *target) {
    Vec direction(n), slopes(d->nefc), intercepts(d->nefc);
    for (int i = 0; i < n; ++i) direction[i] = target[i] - start[i];
    double slope = 0, intercept = 0;
    for (int i = 0; i < n; ++i) {
      const double *row = mass.data() + i*n;
      slope += direction[i] * dot(row, direction.data(), n);
      intercept += direction[i] * (dot(row, start.data(), n) - d->qfrc_smooth[i]);
    }
    for (int i = 0; i < d->nefc; ++i) {
      slopes[i] = velocityProjection(J, direction.data(), i);
      intercepts[i] = d->efc_aref[i] - velocityProjection(J, start.data(), i);
    }
    if (!optimized) {
      auto derivative = [&](double t) {
        double value = intercept + t * slope;
        for (int i = 0; i < d->nefc; ++i) {
          const double raw = (intercepts[i] - t * slopes[i]) * d->efc_D[i];
          value -= slopes[i] * force(d, i, classify(d, i, raw), raw);
        }
        return value;
      };
      if (derivative(1) <= 0)
        return;
      double lo = 0, hi = 1;
      for (int i = 0; i < 40; ++i) {
        const double t = (lo + hi) * .5;
        if (derivative(t) <= 0)
          lo = t;
        else
          hi = t;
      }
      for (int i = 0; i < n; ++i)
        target[i] = start[i] + ((lo + hi) * .5) * direction[i];
      return;
    }
    auto derivative = [&](double t, double &curvature) {
      double value = intercept + t * slope;
      curvature = slope;
      for (int i = 0; i < d->nefc; ++i) {
        const double raw = (intercepts[i] - t * slopes[i]) * d->efc_D[i];
        const auto face = classify(d, i, raw);
        value -= slopes[i] * force(d, i, face, raw);
        if (face == elastic)
          curvature += slopes[i] * slopes[i] * d->efc_D[i];
      }
      return value;
    };
    double curvature, lo = 0, hi = 1, t = 1, value = derivative(1, curvature);
    if (value <= 0)
      return;
    for (int j = 0; j < 48; ++j) {
      if (value < 0)
        lo = t;
      else
        hi = t;
      const double next = t - value / curvature;
      if (std::abs(t - next) <= 1e-13 || hi - lo <= 1e-13)
        break;
      t = (next > lo && next < hi) ? next : .5 * (lo + hi);
      value = derivative(t, curvature);
    }
    for (int i = 0; i < n; ++i)
      target[i] = start[i] + t * direction[i];
  }

public:
  int iterations = 0, fallbacks = 0, dampedSteps = 0, coneRetries = 0;
  explicit MechanismSolver(const mjModel *model, bool useOptimized = true)
      : m(model), n(model->nv), mass(n * n), hessian(n * n), rhs(n),
        response(n), sparse(mj_isSparse(model)), optimized(useOptimized),
        elliptic(model), factor(model) {}
  // New runs safeguard cycling faces. Historical replays retain their iteration budget.
  bool solve(mjData *d, bool observe, double &normal, bool safeguard = false,
             bool exportContactForces = false, bool reuseKinematics = false) {
    const bool reuseFactor = reuseKinematics && observedFactor && previousRows == d->nefc;
    observedFactor = false;
    const int count = d->nefc;
    if (count > maxRows)
      throw std::runtime_error(
          "Projected solver supports up to 512 active constraint rows.");
    mj_fwdAcceleration(m, d);
    std::copy_n(d->qacc_smooth, n, d->qacc);
    normal = 0;
    if (!count) {
      previousRows = 0;
      return true;
    }
    const double *J = rows(d);
    const bool hasCone = m->opt.cone == mjCONE_ELLIPTIC &&
        std::find(d->efc_type, d->efc_type + count, mjCNSTR_CONTACT_ELLIPTIC) != d->efc_type + count;
    if (hasCone) {
      mj_fullM(m, d, mass.data());
      bool solved = elliptic.solve(d, J, mass.data(), hessian.data(), forces.data(), iterations,
                                   optimized, !(m->opt.disableflags & mjDSBL_WARMSTART));
      if (!solved && optimized) {
        // A discontinuous contact change can invalidate the warm start. Retry
        // from smooth acceleration using the previous independent solve.
        ++coneRetries;
        mju_copy(d->qacc, d->qacc_smooth, n);
        solved = elliptic.solve(d, J, mass.data(), hessian.data(), forces.data(), iterations,
                                false, false);
      }
      if (!solved) {
        previousRows = -1;
        ++fallbacks;
        return false;
      }
    } else if (count == 1) {
      mj_solveM(m, d, response.data(), J, 1);
      double raw = (d->efc_aref[0] - dot(J, d->qacc, n)) /
                   (d->efc_R[0] + dot(J, response.data(), n));
      forces[0] = force(d, 0, classify(d, 0, raw), raw);
      for (int j = 0; j < n; ++j)
        d->qacc[j] += response[j] * forces[0];
      iterations = std::max(iterations, 1);
    } else {
      if (optimized)
        for (int i = 0; i < count; ++i) {
          int axis = -1;
          // A friction-loss DOF row has a single unit entry in generalized
          // coordinates.
          if (d->efc_type[i] == mjCNSTR_FRICTION_DOF)
            axis = d->efc_id[i];
          else if (d->efc_type[i] == mjCNSTR_LIMIT_JOINT) {
            const int id = d->efc_id[i];
            if (m->jnt_type[id] == mjJNT_SLIDE ||
                m->jnt_type[id] == mjJNT_HINGE)
              axis = m->jnt_dofadr[id];
          }
          coordinate[i] = axis;
        }
      if (previousRows != count) {
        for (int i = 0; i < count; ++i)
          region[i] =
              classify(d, i,
                       (d->efc_aref[i] - velocityProjection(J, d->qacc, i)) *
                           d->efc_D[i]);
      }
      if (!reuseFactor) mj_fullM(m, d, mass.data());
      bool converged = false;
      Vec previous;
      std::array<Region, maxRows> previousFace;
      bool cycling = false;
      const int budget = safeguard ? 32 : 12;
      for (int iter = 1; iter <= budget; ++iter) {
        const bool damped = safeguard && (cycling || iter > 12);
        if (damped) previous.assign(d->qacc, d->qacc + n);
        // After observing this state only the controls changed. Start the
        // new solve with that factor. Rebuild on any active-face change.
        const bool sameFaces = reuseFactor && iter == 1;
        if (!sameFaces) std::copy(mass.begin(), mass.end(), hessian.begin());
        std::copy_n(d->qfrc_smooth, n, rhs.data());
        for (int i = 0; i < count; ++i) {
          const auto r = region[i];
          if (r == zero)
            continue;
          const double *row = J + n * i;
          const double gain = d->efc_D[i];
          const double load = force(d, i, r, gain * d->efc_aref[i]);
          const int axis = optimized ? coordinate[i] : -1;
          if (axis >= 0) {
            const double value = row[axis];
            rhs[axis] += value * load;
            if (r == elastic && !sameFaces)
              hessian[axis * n + axis] += gain * value * value;
            continue;
          }
          for (int j = 0; j < n; ++j) {
            double value = row[j];
            if (!value)
              continue;
            rhs[j] += value * load;
            if (r == elastic && !sameFaces) {
              double scale = value * gain;
              for (int k = 0; k <= j; ++k)
                hessian[j * n + k] += scale * row[k];
            }
          }
        }
        if (sameFaces)
          factor.solveAgain(hessian.data(), rhs.data(), d->qacc);
        else if (!factor.solve(hessian.data(), rhs.data(), d->qacc, optimized))
          break;
        bool shortened = false;
        if (damped) {
          for (int i = 0; i < count; ++i) {
            const double raw =
                (d->efc_aref[i] - velocityProjection(J, d->qacc, i)) *
                d->efc_D[i];
            if (classify(d, i, raw) != region[i]) {
              dampStep(d, J, previous, d->qacc);
              ++dampedSteps;
              shortened = true;
              break;
            }
          }
        }
        converged = !shortened;
        bool revisited = safeguard && iter > 1;
        for (int i = 0; i < count; ++i) {
          double raw = (d->efc_aref[i] - velocityProjection(J, d->qacc, i)) *
                       d->efc_D[i];
          Region next = classify(d, i, raw);
          converged &= next == region[i];
          if (safeguard) {
            revisited = revisited && next == previousFace[i];
            previousFace[i] = region[i];
          }
          region[i] = next;
          forces[i] = force(d, i, next, raw);
        }
        cycling = cycling || revisited;
        iterations = std::max(iterations, iter);
        if (converged)
          break;
      }
      observedFactor = observe && optimized && converged;
      if (!converged) {
        previousRows = -1;
        ++fallbacks;
        return false;
      }
    }
    previousRows = hasCone ? -1 : count;
    if (exportContactForces || hasCone) std::copy_n(forces.data(), count, d->efc_force);
    if (observe)
      for (int c = 0; c < d->ncon; ++c) {
        const auto &contact = d->contact[c];
        if (contact.efc_address < 0)
          continue;
        int width = contact.dim == 1 || m->opt.cone == mjCONE_ELLIPTIC ? 1 : 2 * (contact.dim - 1);
        for (int i = 0; i < width; ++i)
          normal += forces[contact.efc_address + i];
      }
    // The public velocity integrators consume both generalized constraint
    // forces and accelerations. Preserve both representations of this solution.
    if (!observe && m->opt.integrator != mjINT_RK4)
      mj_mulJacTVec(m, d, d->qfrc_constraint, forces.data());
    return true;
  }
};
} // namespace numi
