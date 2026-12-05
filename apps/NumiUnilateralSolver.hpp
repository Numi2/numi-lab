#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <vector>

namespace numi {
// Primal active-set Newton for dense one-tree rigid mechanisms with unilateral
// rows. All contact classification, warm-start choice and step acceptance live
// here. The runtime supplies kinematics, inertia and general linear algebra.
class UnilateralSolver {
  const mjModel *m;
  const int n;
  static constexpr int rowCapacity = 512;
  std::vector<double> factor, ma, gradient, direction, md, scratch;
  std::array<double, rowCapacity> gap, jd, weights;
  double invTrace = 0;

  struct Point {
    double t, delta, slope, curvature;
  };

  double penalty(const mjData *d, const double *gaps) const {
#pragma clang fp contract(off)
    double cost = 0;
    for (int i = 0; i < d->nefc; ++i) {
      const double x = std::min(gaps[i], 0.);
      cost += .5 * d->efc_D[i] * x * x;
    }
    return cost;
  }

  void residual(const mjData *d, const double *a, double *out) const {
    mju_mulMatVec(out, d->efc_J, a, d->nefc, n);
    mju_subFrom(out, d->efc_aref, d->nefc);
  }

  void chooseStart(mjData *d) {
#pragma clang fp contract(off)
    residual(d, d->qacc_smooth, gap.data());
    bool useWarm = false;
    if (!(m->opt.disableflags & mjDSBL_WARMSTART)) {
      residual(d, d->qacc_warmstart, jd.data());
      mju_sub(direction.data(), d->qacc_warmstart, d->qacc_smooth, n);
      mj_mulM(m, d, md.data(), direction.data());
      useWarm = penalty(d, jd.data()) +
                    .5 * mju_dot(direction.data(), md.data(), n) <=
                penalty(d, gap.data());
    }
    if (useWarm)
      mju_copy(gap.data(), jd.data(), d->nefc);
    mju_copy(d->qacc, useWarm ? d->qacc_warmstart : d->qacc_smooth, n);
    mj_mulM(m, d, ma.data(), d->qacc);
  }

  void gradientAt(mjData *d) {
#pragma clang fp contract(off)
    for (int i = 0; i < d->nefc; ++i)
      d->efc_force[i] = gap[i] < 0 ? -d->efc_D[i] * gap[i] : 0;
    mju_mulMatTVec(d->qfrc_constraint, d->efc_J, d->efc_force, d->nefc, n);
    for (int i = 0; i < n; ++i)
      gradient[i] = ma[i] - d->qfrc_smooth[i] - d->qfrc_constraint[i];
  }

  void factorFaces(const mjData *d) {
    for (int i = 0; i < d->nefc; ++i)
      weights[i] = gap[i] < 0 ? d->efc_D[i] : 0;
    mju_sqrMatTD(factor.data(), d->efc_J, weights.data(), d->nefc, n);
    for (int i = 0; i < n; ++i) {
      for (int k = m->M_rowadr[i]; k < m->M_rowadr[i] + m->M_rownnz[i]; ++k)
        factor[i * n + m->M_colind[k]] += d->M[k];
    }
    if (mju_cholFactor(factor.data(), n, mjMINVAL) != n)
      throw std::runtime_error("Singular active-face inertia.");
  }

  void updateFaces(const mjData *d) {
    for (int i = 0; i < d->nefc; ++i) {
      const bool active = gap[i] < 0;
      if (active == (weights[i] != 0))
        continue;
      weights[i] = active ? d->efc_D[i] : 0;
      mju_scl(scratch.data(), d->efc_J + i * n, std::sqrt(d->efc_D[i]), n);
      if (mju_cholUpdate(factor.data(), scratch.data(), n, active) != n) {
        factorFaces(d);
        break;
      }
    }
  }

  // Four independent sums define a reproducible reduction order for batches
  // of contact rows. Tail rows retain their scalar evaluation order.
  Point along(const mjData *d, double t, double linear,
              double quadratic) const {
#pragma clang fp contract(off)
    Point v{t, 0, 0, 0};
    int i = 0;
    if (d->nefc >= 4) {
      std::array<double, 4> change{}, slope{}, curvature{};
      slope.fill(.25 * (2 * t * quadratic + linear));
      for (; i + 4 <= d->nefc; i += 4)
        for (int k = 0; k < 4; ++k) {
          const int j = i + k;
          const double a = gap[j], s = t * jd[j], b = a + s, w = d->efc_D[j];
          if (b < 0) {
            const double wj = w * jd[j];
            slope[k] += b * wj;
            curvature[k] += jd[j] * wj;
            change[k] += .5 * (w * (a < 0 ? s * (a + b) : b * b));
          } else if (a < 0)
            change[k] += .5 * (w * ((-a) * a));
        }
      const auto sum = [](const auto &x) {
        return (x[0] + x[2]) + (x[1] + x[3]);
      };
      v.delta = sum(change) + t * (t * quadratic + linear);
      v.slope = sum(slope);
      v.curvature = sum(curvature) + 2 * quadratic;
      quadratic = linear = 0;
    }
    for (; i < d->nefc; ++i) {
      const double a = gap[i], s = t * jd[i], b = a + s, w = d->efc_D[i];
      if (b < 0) {
        const double wj = w * jd[i];
        v.slope += b * wj;
        v.curvature += jd[i] * wj;
        v.delta += a < 0 ? .5 * w * s * (a + b) : .5 * w * b * b;
      } else if (a < 0)
        v.delta -= .5 * w * a * a;
    }
    v.delta += t * t * quadratic + t * linear;
    v.slope += 2 * t * quadratic + linear;
    v.curvature = std::max(mjMINVAL, v.curvature + 2 * quadratic);
    return v;
  }

  Point minimize(const mjData *d) {
#pragma clang fp contract(off)
    const double length = mju_norm(direction.data(), n);
    if (length < mjMINVAL)
      return {};
    const double target =
        m->opt.tolerance * m->opt.ls_tolerance * length / invTrace;
    mj_mulM(m, d, md.data(), direction.data());
    mju_mulMatVec(jd.data(), d->efc_J, direction.data(), d->nefc, n);
    const double l = mju_dot(direction.data(), ma.data(), n) -
                     mju_dot(d->qfrc_smooth, direction.data(), n);
    const double q = .5 * mju_dot(direction.data(), md.data(), n);
    const auto at = [&](double t) { return along(d, t, l, q); };
    Point origin = at(0), x = at(-origin.slope / origin.curvature);
    Point best = origin, left = origin, right{};
    bool bracket = false;
    for (int k = 2;; ++k) {
      if (x.delta < best.delta ||
          (x.delta == best.delta && std::abs(x.slope) < std::abs(best.slope)))
        best = x;
      if (std::abs(x.slope) < target && (x.delta < 0 || x.t == 0))
        return x;
      if (k >= m->opt.ls_iterations)
        return best;
      if (x.slope < 0)
        left = x;
      else {
        right = x;
        bracket = true;
      }
      double t = x.t - x.slope / x.curvature;
      if (bracket && !(t > left.t && t < right.t)) {
        const double fromLeft = left.t - left.slope / left.curvature;
        const double fromRight = right.t - right.slope / right.curvature;
        if (fromLeft > left.t && fromLeft < right.t)
          t = fromLeft;
        else if (fromRight > left.t && fromRight < right.t)
          t = fromRight;
        else
          t = left.t +
              std::clamp(-left.slope / (right.slope - left.slope), .1, .9) *
                  (right.t - left.t);
      }
      if (t == x.t)
        return best;
      x = at(t);
    }
  }

public:
  explicit UnilateralSolver(const mjModel *model)
      : m(model), n(model->nv), factor(n * n), ma(n), gradient(n), direction(n),
        md(n), scratch(n) {}
  int solve(mjData *d) {
#pragma clang fp contract(off)
    if (d->nefc > rowCapacity)
      throw std::runtime_error("Unilateral constraint capacity exceeded.");
    mj_fwdAcceleration(m, d);
    chooseStart(d);
    gradientAt(d);
    double trace = 0;
    for (int i = 0; i < n; ++i)
      trace += d->M[m->M_rowadr[i] + m->M_rownnz[i] - 1];
    invTrace = 1 / std::max(mjMINVAL, trace);
    if (invTrace * mju_norm(gradient.data(), n) < m->opt.tolerance) {
      mj_solveM(m, d, scratch.data(), gradient.data(), 1);
      if (.5 * invTrace * mju_dot(gradient.data(), scratch.data(), n) <
          m->opt.tolerance)
        return 0;
    }
    factorFaces(d);
    mju_cholSolve(direction.data(), factor.data(), gradient.data(), n);
    int iterations = 0;
    while (iterations < m->opt.iterations) {
      mju_scl(direction.data(), direction.data(), -1, n);
      const Point step = minimize(d);
      if (step.t == 0)
        break;
      mju_addToScl(d->qacc, direction.data(), step.t, n);
      mju_addToScl(ma.data(), md.data(), step.t, n);
      mju_addToScl(gap.data(), jd.data(), step.t, d->nefc);
      gradientAt(d);
      ++iterations;
      if ((-step.delta * invTrace > 0 &&
           -step.delta * invTrace < m->opt.tolerance) ||
          invTrace * mju_norm(gradient.data(), n) < m->opt.tolerance)
        break;
      updateFaces(d);
      mju_cholSolve(direction.data(), factor.data(), gradient.data(), n);
      if (.5 * invTrace * mju_dot(gradient.data(), direction.data(), n) <
          m->opt.tolerance)
        break;
    }
    return iterations;
  }
};
} // namespace numi
