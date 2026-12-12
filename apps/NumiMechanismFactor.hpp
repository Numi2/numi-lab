#pragma once
#include <algorithm>
#include <cmath>
#include <mujoco/mujoco.h>
#include <vector>

namespace numi {

// A force row on a single kinematic branch can couple that branch and its
// ancestors. Eliminating descendants first preserves this sparsity. Contact
// between separate branches can create other entries and uses dense Cholesky.
class MechanismFactor {
  const mjModel *model;
  std::vector<int> outside;
  bool factoredTree = false;

public:
  explicit MechanismFactor(const mjModel *m) : model(m) {
    const int n = m->nv;
    if (m->nM * 4 >= n * (n + 1) * 2 || n < 8)
      return;
    for (int i = 0; i < n; ++i) {
      const int end = m->M_rowadr[i] + m->M_rownnz[i];
      int pos = m->M_rowadr[i];
      for (int j = 0; j < i; ++j) {
        if (pos < end && m->M_colind[pos] == j)
          ++pos;
        else
          outside.push_back(i * n + j);
      }
    }
  }
  bool solve(double *H, const double *rhs, double *x, bool useTree = true) {
    const int n = model->nv;
    bool tree = useTree && !outside.empty();
    if (tree)
      for (int k : outside)
        if (H[k] != 0) {
          tree = false;
          break;
        }
    factoredTree = tree;
    if (!tree) {
      if (mju_cholFactor(H, n, 0) != n)
        return false;
      mju_cholSolve(x, H, rhs, n);
      return true;
    }
    std::copy_n(rhs, n, x);
    for (int i = n - 1; i >= 0; --i) {
      double *row = H + i * n;
      const double d = row[i];
      if (!(d > 0) || !std::isfinite(d))
        return false;
      const double inv = 1 / d;
      row[i] = inv;
      const int *ancestor = model->M_colind + model->M_rowadr[i];
      const int count = model->M_rownnz[i] - 1;
      for (int pos = count - 1; pos >= 0; --pos) {
        const int j = ancestor[pos];
        const double l = row[j] * inv;
        double *parent = H + j * n;
        for (int k = 0; k <= pos; ++k)
          parent[ancestor[k]] -= l * row[ancestor[k]];
        x[j] -= l * x[i];
        row[j] = l;
      }
      x[i] *= inv;
    }
    backSubstitute(H, x);
    return true;
  }

  // Same matrix and active faces, different control load. Repeat only the
  // triangular solves in exactly the order used by the original elimination.
  void solveAgain(const double *H, const double *rhs, double *x) const {
    const int n = model->nv;
    if (!factoredTree) {
      mju_cholSolve(x, H, rhs, n);
      return;
    }
    std::copy_n(rhs, n, x);
    for (int i = n - 1; i >= 0; --i) {
      const double *row = H + i*n;
      const int *ancestor = model->M_colind + model->M_rowadr[i];
      for (int k = model->M_rownnz[i] - 2; k >= 0; --k) {
        const int j = ancestor[k];
        x[j] -= row[j] * x[i];
      }
      x[i] *= row[i];
    }
    backSubstitute(H, x);
  }

private:
  void backSubstitute(const double *H, double *x) const {
    const int n = model->nv;
    for (int i = 0; i < n; ++i) {
      const int *ancestor = model->M_colind + model->M_rowadr[i];
      const int count = model->M_rownnz[i] - 1;
      const double *row = H + i * n;
      double v = x[i];
      for (int k = 0; k < count; ++k)
        v -= row[ancestor[k]] * x[ancestor[k]];
      x[i] = v;
    }
  }
};
} // namespace numi
