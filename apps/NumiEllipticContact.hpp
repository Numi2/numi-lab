// Primal Newton solve for mixed scalar constraints and elliptic contact blocks.
// Evaluate the regularized cone locally; the only globally coupled unknown is
// generalized acceleration. All contacts contribute to the same Hessian.
#pragma once
#include "NumiMechanismFactor.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <mujoco/mujoco.h>
#include <vector>

namespace numi {
class EllipticContactSolve {
  using Vec = std::vector<mjtNum>;
  MechanismFactor factor;
  int nv;
  Vec gradient, direction, trial, tangentRow, combinedRow, offset;
  std::vector<double> residual, projectedDirection;
  bool fastPath = false;
  // Cache J_t^T diag(mu^2) J_t on the affected velocity coordinates. The
  // contact frame stays fixed during Newton iterations at a single pose.
  struct Patch {
    std::vector<unsigned char> col;
    Vec gram;
  };
  std::vector<Patch> patches;
  std::vector<int> diagonal;
  std::vector<double> product;
  int frictionPrefix = 0;

  // A joint friction-loss row contains one +1 at the corresponding DOF.
  void projectRows(double *result, const double *v) const {
    for (int i = 0; i < frictionPrefix; ++i)
      result[i] = v[state->efc_id[i]];
    if (state->nefc > frictionPrefix)
      mju_mulMatVec(result + frictionPrefix, jacobian + frictionPrefix * nv, v,
                    state->nefc - frictionPrefix, nv);
  }

  void prepare(const mjData *d) {
    frictionPrefix = 0;
    while (frictionPrefix < d->nefc &&
           d->efc_type[frictionPrefix] == mjCNSTR_FRICTION_DOF)
      ++frictionPrefix;
    // Keep the remaining dense rows aligned to the same matrix-kernel tile.
    frictionPrefix -= frictionPrefix % 8;
    if (patches.size() < static_cast<size_t>(d->nefc))
      patches.resize(d->nefc);
    diagonal.resize(d->nefc);
    product.resize(nv);
    for (int i = 0; i < frictionPrefix; ++i)
      diagonal[i] = d->efc_id[i];
    for (int i = frictionPrefix; i < d->nefc;) {
      if (d->efc_type[i] != mjCNSTR_CONTACT_ELLIPTIC) {
        const double *row = jacobian + i * nv;
        int only = -1;
        for (int j = 0; j < nv; ++j)
          if (row[j] != 0) {
            if (only >= 0) {
              only = -1;
              break;
            }
            only = j;
          }
        diagonal[i++] = only;
        continue;
      }
      const auto &c = d->contact[d->efc_id[i]];
      auto &p = patches[i];
      p.col.clear();
      for (int j = 0; j < nv; ++j) {
        for (int a = 0; a < c.dim; ++a)
          if (jacobian[(i + a) * nv + j] != 0) {
            p.col.push_back(static_cast<unsigned char>(j));
            break;
          }
      }
      const int n = p.col.size();
      p.gram.resize(n * (n + 1) / 2);
      std::fill(p.gram.begin(), p.gram.end(), 0.0);
      for (int a = 1; a < c.dim; ++a) {
        const double *row = jacobian + (i + a) * nv;
        const double mu2 = c.friction[a - 1] * c.friction[a - 1];
        int q = 0;
        for (int u = 0; u < n; ++u) {
          const double scale = mu2 * row[p.col[u]];
          for (int v = 0; v <= u; ++v)
            p.gram[q++] += scale * row[p.col[v]];
        }
      }
      i += c.dim;
    }
  }

  void curvature(double *H, const mjData *d) {
    std::copy_n(inertia, nv * nv, H);
    for (int i = 0; i < d->nefc;) {
      const double *row = jacobian + i * nv;
      if (d->efc_type[i] != mjCNSTR_CONTACT_ELLIPTIC) {
        if (force[i] == residual[i] * d->efc_D[i]) {
          const int j = diagonal[i];
          if (j >= 0)
            H[j * nv + j] += d->efc_D[i] * row[j] * row[j];
          else
            addOuter(H, row, d->efc_D[i]);
        }
        ++i;
        continue;
      }
      const auto &c = d->contact[d->efc_id[i]];
      const auto &p = patches[i];
      const int n = p.col.size();
      if (force[i] > 0) {
        const double k = d->efc_R[i + 1] * c.friction[0] * c.friction[0];
        double rr = 0;
        for (int a = 1; a < c.dim; ++a) {
          double z = c.friction[a - 1] * residual[i + a];
          rr += z * z;
        }
        const double radius = std::sqrt(rr);
        // A sliding block adds a weighted tangent Gram matrix plus two
        // rank-one terms for the changing normal force and slip direction.
        const bool sliding = k * residual[i] < d->efc_R[i] * radius;
        const double gramScale = sliding ? force[i] / radius : 0;
        const double stiffness = 1 / (d->efc_R[i] + k);
        if (!sliding) {
          for (int a = 0; a < c.dim; ++a)
            addOuter(H, row + a * nv, d->efc_D[i + a]);
          i += c.dim;
          continue;
        }
        {
          std::fill_n(tangentRow.data(), n, 0.);
          for (int a = 1; a < c.dim; ++a) {
            const double weight = force[i + a] / force[i];
            for (int u = 0; u < n; ++u)
              tangentRow[u] += weight * row[a * nv + p.col[u]];
          }
        }
        int pos = 0;
        for (int u = 0; u < n; ++u) {
          int j = p.col[u];
          double *h = H + j * nv;
          const double tang = tangentRow[u];
          const double along = stiffness * (row[j] + tang),
                       against = gramScale * tang;
          for (int v = 0; v <= u; ++v) {
            int l = p.col[v];
            const double other = tangentRow[v];
            h[l] += gramScale * p.gram[pos++] + along * (row[l] + other) -
                    against * other;
          }
        }
      }
      i += c.dim;
    }
  }
  const double *jacobian = nullptr, *inertia = nullptr;
  const mjData *state = nullptr;
  double *force = nullptr;

  void addOuter(double *H, const double *row, double gain) const {
    if (!H || gain == 0)
      return;
    for (int j = 0; j < nv; ++j) {
      if (!row[j])
        continue;
      for (int k = 0; k <= j; ++k)
        H[j * nv + k] += gain * row[j] * row[k];
    }
  }

  // Let b = aref - J*a. The force maximizes b*f - f'R*f/2 inside the
  // physical friction cone. In normalized tangential coordinates the
  // regularization R_t * mu_t^2 is common to all axes of this contact.
  void contact(int first, const mjContact &c, const std::array<double, 6> &b,
               double *H) {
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
    if (H)
      std::fill(tangentRow.begin(), tangentRow.end(), 0);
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
    if (H)
      std::copy_n(inertia, nv * nv, H);
    if (fastPath)
      projectRows(residual.data(), a);
    for (int i = 0; i < d->nefc;) {
      const bool cone = d->efc_type[i] == mjCNSTR_CONTACT_ELLIPTIC;
      const int width = cone ? d->contact[d->efc_id[i]].dim : 1;
      std::array<double, 6> b{};
      for (int j = 0; j < width; ++j)
        b[j] = d->efc_aref[i + j] -
               (fastPath ? residual[i + j]
                         : mju_dot(jacobian + (i + j) * nv, a, nv));
      if (fastPath)
        std::copy_n(b.data(), width, residual.data() + i);
      if (cone) {
        contact(i, d->contact[d->efc_id[i]], b, H);
      } else {
        const double raw = b[0] * d->efc_D[i];
        double load = raw;
        if (d->efc_type[i] == mjCNSTR_FRICTION_DOF ||
            d->efc_type[i] == mjCNSTR_FRICTION_TENDON)
          load =
              std::clamp(raw, -d->efc_frictionloss[i], d->efc_frictionloss[i]);
        else if (d->efc_type[i] != mjCNSTR_EQUALITY)
          load = std::max(0.0, raw);
        force[i] = load;
        if (load == raw)
          addOuter(H, jacobian + i * nv, d->efc_D[i]);
      }
      if (!fastPath)
        for (int j = 0; j < width; ++j)
          mju_addToScl(gradient.data(), jacobian + (i + j) * nv, -force[i + j],
                       nv);
      i += width;
    }
    if (fastPath) {
      mju_mulMatTVec(product.data(), jacobian, force, d->nefc, nv);
      mju_subFrom(gradient.data(), product.data(), nv);
    }
  }

  // All candidate accelerations lie on the same line. Project it onto J once,
  // then evaluate friction and scalar limits in their own contact coordinates.
  double lineSlope(double t, double linear, double quadratic) const {
    double slope = linear + t * quadratic;
    const auto *d = state;
    for (int i = 0; i < d->nefc;) {
      const double u = projectedDirection[i], b = residual[i] - t * u;
      if (d->efc_type[i] != mjCNSTR_CONTACT_ELLIPTIC) {
        double f = b * d->efc_D[i];
        if (d->efc_type[i] == mjCNSTR_FRICTION_DOF ||
            d->efc_type[i] == mjCNSTR_FRICTION_TENDON)
          f = std::clamp(f, -d->efc_frictionloss[i], d->efc_frictionloss[i]);
        else if (d->efc_type[i] != mjCNSTR_EQUALITY)
          f = std::max(0.0, f);
        slope -= u * f;
        ++i;
        continue;
      }
      const auto &c = d->contact[d->efc_id[i]];
      double squared = 0, radial = 0;
      for (int j = 1; j < c.dim; ++j) {
        const double mu = c.friction[j - 1], v = projectedDirection[i + j];
        const double z = mu * (residual[i + j] - t * v);
        squared += z * z;
        radial += z * (mu * v);
      }
      const double r = std::sqrt(squared);
      if (b + r > 0) {
        const double k = d->efc_R[i + 1] * c.friction[0] * c.friction[0];
        if (k * b >= d->efc_R[i] * r) {
          slope -= u * b * d->efc_D[i];
          for (int a = 1; a < c.dim; ++a) {
            const double v = projectedDirection[i + a];
            slope -= v * (residual[i + a] - t * v) * d->efc_D[i + a];
          }
        } else
          slope -= (b + r) / (d->efc_R[i] + k) * (u + radial / r);
      }
      i += c.dim;
    }
    return slope;
  }

  double chooseStep(double slope) {
    const auto *d = state;
    projectRows(projectedDirection.data(), direction.data());
    mju_mulMatVec(trial.data(), inertia, direction.data(), nv, nv);
    const double quadratic = mju_dot(direction.data(), trial.data(), nv);
    const double linear =
        slope + mju_dot(projectedDirection.data(), force, d->nefc);
    double lo = 0, hi = 1, lowSlope = slope,
           highSlope = lineSlope(1, linear, quadratic);
    if (highSlope <= -0.5 * slope)
      return 1;
    for (int i = 0; i < 24; ++i) {
      const double fraction =
          std::clamp(-lowSlope / (highSlope - lowSlope), 0.1, 0.9);
      const double t = lo + (hi - lo) * fraction,
                   s = lineSlope(t, linear, quadratic);
      if (std::abs(s) <= -0.5 * slope)
        return t;
      if (s < 0) {
        lo = t;
        lowSlope = s;
      } else {
        hi = t;
        highSlope = s;
      }
    }
    return (hi + lo) * 0.5;
  }

public:
  explicit EllipticContactSolve(const mjModel *m)
      : factor(m), nv(m->nv), gradient(nv), direction(nv), trial(nv),
        tangentRow(nv), combinedRow(nv), offset(nv) {}

  bool solve(mjData *d, const double *J, const double *M, double *H,
             double *loads, int &maxIterations, bool fast, bool useWarmStart) {
    jacobian = J;
    inertia = M;
    state = d;
    force = loads;
    fastPath = fast;
    if (fastPath) {
      prepare(d);
      residual.resize(d->nefc);
      projectedDirection.resize(d->nefc);
      if (useWarmStart)
        mju_copy(d->qacc, d->qacc_warmstart, nv);
    }
    // Acceleration is initialized to the unconstrained solution by the caller.
    double scale = 1;
    for (int k = 0; k < nv; ++k)
      scale = std::max(scale, std::abs(d->qfrc_smooth[k]));
    for (int iteration = 1; iteration <= 64; ++iteration) {
      evaluate(d->qacc, fastPath ? nullptr : H);
      maxIterations = std::max(maxIterations, iteration);
      if (mju_norm(gradient.data(), nv) <= 1e-10 * scale)
        return true;
      if (fastPath)
        curvature(H, d);
      if (!factor.solve(H, gradient.data(), direction.data(), fastPath))
        return false;
      mju_scl(direction.data(), direction.data(), -1, nv);
      const double initialSlope =
          mju_dot(direction.data(), gradient.data(), nv);
      if (!(initialSlope < 0))
        return false;
      if (fastPath) {
        const double step = chooseStep(initialSlope);
        mju_addToScl(d->qacc, direction.data(), step, nv);
        continue;
      }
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
          if (slopeAt(mid) < 0)
            lo = mid;
          else
            hi = mid;
        }
        step = (lo + hi) / 2;
      }
      mju_addToScl(d->qacc, direction.data(), step, nv);
    }
    return false;
  }
};
} // namespace numi
