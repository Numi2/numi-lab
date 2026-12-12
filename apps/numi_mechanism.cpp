// The compiler, collision geometry, inertia and constraint Jacobians come from
// MuJoCo. Numi selects active-set or runtime-compatible constraints per stage.
#include "NumiMechanismSolver.hpp"
#include "NumiPlaneBroadphase.hpp"
#include "NumiPreviewMeshes.hpp"
#include "NumiRecordedMechanism.hpp"
#include "NumiUnilateralSolver.hpp"
#include <algorithm>
#include <atomic>
#include <dispatch/dispatch.h>
#include <exception>
#include <thread>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mujoco/mujoco.h>
#include <numeric>
#include <sstream>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using V = std::vector<double>;
using Model = std::unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using State = std::unique_ptr<mjData, decltype(&mj_deleteData)>;
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
double dot(const V &a, const V &b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}
struct Factor {
  int n;
  V l;
  Factor(const mjModel *m, mjData *d, double dampingStep = 0,
         bool smoothDamping = false)
      : n(m->nv), l(n * n) {
    mj_fullM(m, d, l.data());
    if (smoothDamping) {
      // Differentiate the current passive and drive forces at fixed
      // configuration. Restore the assembled state before using the updated
      // inertia.
      V base(n);
      for (int i = 0; i < n; ++i)
        base[i] = d->qfrc_passive[i] + d->qfrc_actuator[i];
      for (int j = 0; j < n; ++j) {
        const double initial = d->qvel[j];
        const double eps = 1e-6 * std::max(1.0, std::abs(initial));
        d->qvel[j] += eps;
        mj_fwdVelocity(m, d);
        mj_fwdActuation(m, d);
        for (int i = j; i < n; ++i)
          l[i * n + j] -= dampingStep *
                          (d->qfrc_passive[i] + d->qfrc_actuator[i] - base[i]) /
                          eps;
        d->qvel[j] = initial;
      }
      mj_fwdVelocity(m, d);
      mj_fwdActuation(m, d);
    } else {
      for (int i = 0; i < n; ++i)
        l[i * n + i] += dampingStep * m->dof_damping[i];
    }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        double value = l[i * n + j];
        for (int k = 0; k < j; ++k)
          value -= l[i * n + k] * l[j * n + k];
        if (i == j) {
          check(value > 0, "Singular generalized inertia.");
          l[i * n + j] = std::sqrt(value);
        } else
          l[i * n + j] = value / l[j * n + j];
      }
  }
  V solve(V b) const {
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < i; ++j)
        b[i] -= l[i * n + j] * b[j];
      b[i] /= l[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
      for (int j = i + 1; j < n; ++j)
        b[i] -= l[j * n + i] * b[j];
      b[i] /= l[i * n + i];
    }
    return b;
  }
};
struct Diagnostics {
  bool recording = false, optimized = false;
  int rows = 0, iterations = 0;
  double violation = 0;
  double normal = 0;
  int contacts = 0;
  bool revision3 = false, independent = false, compatibleRotation = false;
  std::unique_ptr<numi::UnilateralSolver> unilateral;
  std::unique_ptr<numi::PlaneBroadphase> planePairs;
  unsigned unilateralStages = 0;
  unsigned compatibleStages = 0, activeSetStages = 0, legacyFallbacks = 0;
};
V acceleration(const mjModel *m, mjData *d, Diagnostics &stats) {
  mj_fwdPosition(m, d);
  mj_fwdVelocity(m, d);
  mj_fwdActuation(m, d);
  const int n = m->nv, rows = d->nefc;
  check(rows <= 512,
        "Projected solver supports up to 512 active constraint rows.");
  Factor mass(m, d);
  V force(n);
  for (int j = 0; j < n; ++j)
    force[j] = d->qfrc_passive[j] + d->qfrc_actuator[j] - d->qfrc_bias[j];
  V a = mass.solve(force);
  stats.rows = std::max(stats.rows, rows);
  stats.normal = 0;
  stats.contacts = d->ncon;
  if (!rows)
    return a;
  std::vector<V> J(rows, V(n)), response;
  V col(rows), basis(n), diagonal(rows), lambda(rows);
  for (int j = 0; j < n; ++j) {
    basis[j] = 1;
    mj_mulJacVec(m, d, col.data(), basis.data());
    basis[j] = 0;
    for (int k = 0; k < rows; ++k)
      J[k][j] = col[k];
  }
  for (int i = 0; i < rows; ++i) {
    check(d->efc_type[i] != mjCNSTR_CONTACT_ELLIPTIC,
          "Elliptic friction requires the MuJoCo reference solver.");
    response.push_back(mass.solve(J[i]));
    diagonal[i] = dot(J[i], response[i]) + d->efc_R[i];
    check(diagonal[i] > 0, "Singular constraint row.");
  }
  for (int iteration = 0; iteration < 240; ++iteration) {
    double peak = 0;
    for (int i = 0; i < rows; ++i) {
      double trial = lambda[i] +
                     (d->efc_aref[i] - dot(J[i], a) - d->efc_R[i] * lambda[i]) /
                         diagonal[i];
      switch (d->efc_type[i]) {
      case mjCNSTR_EQUALITY:
        break;
      case mjCNSTR_FRICTION_DOF:
      case mjCNSTR_FRICTION_TENDON:
        trial =
            std::clamp(trial, -d->efc_frictionloss[i], d->efc_frictionloss[i]);
        break;
      default:
        trial = std::max(0.0, trial);
      }
      double delta = trial - lambda[i];
      lambda[i] = trial;
      for (int j = 0; j < n; ++j)
        a[j] += delta * response[i][j];
      peak = std::max(peak, std::abs(delta));
    }
    stats.iterations = std::max(stats.iterations, iteration + 1);
    if (peak < 1e-9)
      break;
    check(iteration < 239 || peak < 1e-5,
          "Projected constraint solve did not converge.");
  }
  for (int c = 0; c < d->ncon; ++c) {
    const auto &contact = d->contact[c];
    if (contact.efc_address < 0)
      continue;
    int width = contact.dim == 1 ? 1 : 2 * (contact.dim - 1);
    for (int j = 0; j < width; ++j)
      stats.normal += lambda.at(contact.efc_address + j);
  }
  for (int i = 0; i < rows; ++i)
    stats.violation = std::max(stats.violation, std::max(0.0, -d->efc_pos[i]));
  return a;
}
// Convert body angular velocity to the derivative of the stage rotation vector.
void rotationRates(const mjModel *m, const double *stage, double dt,
                   double *velocity) {
  for (int joint = 0; joint < m->njnt; ++joint) {
    int k = m->jnt_dofadr[joint];
    if (m->jnt_type[joint] == mjJNT_FREE)
      k += 3;
    else if (m->jnt_type[joint] != mjJNT_BALL)
      continue;
    double r[3], cross[3], twice[3];
    for (int j = 0; j < 3; ++j)
      r[j] = dt * stage[k + j];
    double theta = mju_norm3(r);
    if (theta > mjPI) {
      const double scale = std::remainder(theta, 2 * mjPI) / theta;
      mju_scl3(r, r, scale);
      theta = mju_norm3(r);
    }
    double coeff = theta < 1e-3 ? 1. / 12 + theta * theta / 720
                                : (1 - .5 * theta / std::tan(theta * .5)) /
                                      (theta * theta);
    mju_cross(cross, r, &velocity[k]);
    mju_cross(twice, r, cross);
    for (int j = 0; j < 3; ++j)
      velocity[k + j] += .5 * cross[j] + coeff * twice[j];
  }
}
void legacyStep(const mjModel *m, mjData *d, Diagnostics &stats) {
  const double h = m->opt.timestep;
  const int n = m->nv;
  if (m->opt.integrator == mjINT_RK4) {
    V q(d->qpos, d->qpos + m->nq), v(d->qvel, d->qvel + n), mv(n), ma(n), s = v,
                                                                          a;
    double t = d->time;
    for (int k = 0; k < 4; ++k) {
      a = acceleration(m, d, stats);
      double weight = (k == 0 || k == 3) ? 1.0 / 6 : 1.0 / 3;
      for (int j = 0; j < n; ++j) {
        mv[j] += weight * s[j];
        ma[j] += weight * a[j];
      }
      if (k < 3) {
        double dt = k == 2 ? h : h / 2;
        std::copy(q.begin(), q.end(), d->qpos);
        mj_integratePos(m, d->qpos, s.data(), dt);
        V previous = s;
        for (int j = 0; j < n; ++j)
          s[j] = d->qvel[j] = v[j] + dt * a[j];
        rotationRates(m, previous.data(), dt, s.data());
        d->time = t + dt;
      }
    }
    std::copy(q.begin(), q.end(), d->qpos);
    mj_integratePos(m, d->qpos, mv.data(), h);
    for (int j = 0; j < n; ++j)
      d->qvel[j] = v[j] + h * ma[j];
    d->time = t + h;
  } else {
    V a = acceleration(m, d, stats);
    // MuJoCo Euler integrates passive joint damping implicitly. Apply the
    // same first-order discretization after solving the constrained forces.
    if (m->opt.integrator == mjINT_IMPLICITFAST ||
        (m->opt.integrator == mjINT_EULER &&
         !(m->opt.disableflags & mjDSBL_EULERDAMP))) {
      V force(n);
      mj_mulM(m, d, force.data(), a.data());
      a = Factor(m, d, h, m->opt.integrator == mjINT_IMPLICITFAST).solve(force);
    }
    for (int j = 0; j < n; ++j)
      d->qvel[j] += h * a[j];
    mj_integratePos(m, d->qpos, d->qvel, h);
    d->time += h;
  }
}
void acceleratedForward(const mjModel *m, mjData *d,
                        numi::MechanismSolver &solver, Diagnostics &stats,
                        bool observe, bool reuseKinematics = false) {
  const bool fullPosition =
      (m->opt.enableflags & mjENBL_SLEEP) ||
      (!stats.optimized && m->opt.integrator == mjINT_IMPLICITFAST);
  // Sampling and then advancing an unchanged pose and velocity only requires
  // new actuation and constraints. RK stages and the next tick recompute
  // geometry.
  if (!reuseKinematics) {
    if (fullPosition) {
      mj_fwdPosition(m, d);
    } else {
      // A rigid, awake workbench only samples geometry poses. Its primal solve
      // uses J and the row regularization directly, without a dual projection
      // or an upstream solver-island layout.
      d->flg_energypos = 0;
      mj_kinematics(m, d);
      mj_comPos(m, d);
      if (m->ntendon)
        mj_tendon(m, d);
      mj_makeM(m, d);
      mj_factorM(m, d);
      if (stats.planePairs)
        stats.planePairs->collide(m, d);
      else
        mj_collision(m, d);
      mj_makeConstraint(m, d);
      if (m->nu)
        mj_transmission(m, d);
    }
    mj_fwdVelocity(m, d);
  }
  // With no constraint rows there is no force to observe. The advance
  // immediately applies its own controls to this same prepared state.
  if (observe && stats.optimized && !stats.recording && !fullPosition && !d->nefc) {
    stats.contacts = d->ncon;
    stats.normal = 0;
    return;
  }
  mj_fwdActuation(m, d);
  stats.contacts = d->ncon;
  stats.rows = std::max(stats.rows, d->nefc);
  if (!d->nefc)
    mju_zero(d->qfrc_constraint, m->nv);
  // Floating rotations in constrained RK4 amplify rounding and warm-start
  // differences. Preserve the pinned constraint convention on those stages.
  const auto compatibleConstraint = [&] {
    if (!fullPosition) {
      mj_island(m, d);
      mj_projectConstraint(m, d);
    }
    mj_fwdConstraint(m, d);
    ++stats.compatibleStages;
    for (int i = 0; i < std::clamp(d->nisland, 1, int(mjNISLAND)); ++i)
      stats.iterations = std::max(stats.iterations, d->solver_niter[i]);
    stats.normal = 0;
    if (observe) {
      for (int i = 0; i < d->ncon; ++i) {
        mjtNum force[6]{};
        mj_contactForce(m, d, i, force);
        stats.normal += force[0];
      }
    }
  };
  if (stats.unilateral && d->nefc && !d->ne && !d->nf && d->nefc <= 512) {
    const int iterations = stats.unilateral->solve(d);
    stats.iterations = std::max(stats.iterations, iterations);
    ++stats.activeSetStages;
    ++stats.unilateralStages;
    stats.normal = 0;
    if (observe) {
      for (int c = 0; c < d->ncon; ++c) {
        mjtNum force[6]{};
        mj_contactForce(m, d, c, force);
        stats.normal += force[0];
      }
    }
    return;
  }
  if (stats.compatibleRotation && !stats.independent && d->nefc) {
    mj_fwdAcceleration(m, d);
    compatibleConstraint();
    return;
  }
  ++stats.activeSetStages;
  if (!solver.solve(d, observe, stats.normal, stats.revision3,
                    observe && stats.recording, reuseKinematics)) {
    if (stats.independent)
      throw std::runtime_error("Numi active-set exhausted its safeguarded iteration budget.");
    if (stats.revision3) {
      // solve() already assembled smooth acceleration. Reuse that state.
      compatibleConstraint();
      return;
    }
    ++stats.legacyFallbacks;
    V a = acceleration(m, d, stats);
    std::copy(a.begin(), a.end(), d->qacc);
    mj_mulM(m, d, d->qfrc_constraint, d->qacc);
    for (int i = 0; i < m->nv; ++i)
      d->qfrc_constraint[i] -= d->qfrc_smooth[i];
  }
}
// MuJoCo 4.1.0 exports its SO(3) differential from engine_util_spatial.c.
static_assert(mjVERSION_HEADER == 4001000, "Review the RK4 convention on runtime upgrade");
extern "C" void mju_derivExpmap(mjtNum result[3], const mjtNum rotation[3], const mjtNum velocity[3]);

void rotationCompatibleStep(const mjModel *m, mjData *d, numi::MechanismSolver &solver,
                            Diagnostics &stats) {
  const int n = m->nv;
  const double h = m->opt.timestep, time = d->time;
  std::array<double, 128 + 128/3> initialPosition;
  std::array<double, 128> initialVelocity, rate, stageVelocity, stageAcceleration;
  std::array<double, 128> weightedVelocity{}, weightedAcceleration{};
  mju_copy(initialPosition.data(), d->qpos, m->nq);
  mju_copy(initialVelocity.data(), d->qvel, n);
  mju_copy(rate.data(), d->qvel, n);
  for (int k = 0; k < 4; ++k) {
    if (k) acceleratedForward(m, d, solver, stats, false);
    const double weight = (k == 0 || k == 3) ? 1./6 : 1./3;
    mju_addToScl(weightedVelocity.data(), rate.data(), weight, n);
    mju_addToScl(weightedAcceleration.data(), d->qacc, weight, n);
    if (k == 3) break;
    const double abscissa = k == 2 ? 1.0 : 0.5;
    mju_scl(stageVelocity.data(), rate.data(), abscissa, n);
    mju_scl(stageAcceleration.data(), d->qacc, abscissa, n);
    mju_copy(d->qpos, initialPosition.data(), m->nq);
    mj_integratePos(m, d->qpos, stageVelocity.data(), h);
    mju_copy(d->qvel, initialVelocity.data(), n);
    mju_addToScl(d->qvel, stageAcceleration.data(), h, n);
    mju_copy(rate.data(), d->qvel, n);
    for (int j = 0; j < m->njnt; ++j) {
      int address = m->jnt_dofadr[j];
      if (m->jnt_type[j] == mjJNT_FREE) address += 3;
      else if (m->jnt_type[j] != mjJNT_BALL) continue;
      double rotation[3];
      mju_scl3(rotation, stageVelocity.data() + address, h);
      mju_derivExpmap(rate.data() + address, rotation, rate.data() + address);
    }
    d->time = time + h * abscissa;
  }
  mju_copy(d->qacc_warmstart, d->qacc, n);
  mju_copy(d->qpos, initialPosition.data(), m->nq);
  mju_copy(d->qvel, initialVelocity.data(), n);
  mju_addToScl(d->qvel, weightedAcceleration.data(), h, n);
  mj_integratePos(m, d->qpos, weightedVelocity.data(), h);
  mju_copy(d->qacc, weightedAcceleration.data(), n);
  d->time = time + h;
}
void acceleratedStep(const mjModel *m, mjData *d, numi::MechanismSolver &solver,
                     Diagnostics &stats, bool reuseKinematics = false) {
  acceleratedForward(m, d, solver, stats, false, reuseKinematics);
  if (stats.compatibleRotation) {
    rotationCompatibleStep(m, d, solver, stats);
    return;
  }
  if (m->opt.integrator == mjINT_EULER) {
    mj_Euler(m, d);
    return;
  }
  if (m->opt.integrator == mjINT_IMPLICITFAST) {
    mj_implicit(m, d);
    return;
  }
  const int n = m->nv;
  const double h = m->opt.timestep, time = d->time;
  // Every ball joint adds one quaternion component per three velocities.
  std::array<double, 128 + 128 / 3> q;
  std::array<double, 128> v, rate, stage, sumV{}, sumA{};
  std::copy_n(d->qpos, m->nq, q.data());
  std::copy_n(d->qvel, n, v.data());
  std::copy_n(d->qvel, n, rate.data());
  for (int k = 0; k < 4; ++k) {
    if (k)
      acceleratedForward(m, d, solver, stats, false);
    const double weight = k == 0 || k == 3 ? 1. / 6 : 1. / 3;
    for (int i = 0; i < n; ++i) {
      sumV[i] += weight * rate[i];
      sumA[i] += weight * d->qacc[i];
    }
    if (k == 3)
      break;
    const double dt = k == 2 ? h : h / 2;
    std::copy_n(q.data(), m->nq, d->qpos);
    mj_integratePos(m, d->qpos, rate.data(), dt);
    std::copy_n(rate.data(), n, stage.data());
    for (int i = 0; i < n; ++i)
      rate[i] = d->qvel[i] = v[i] + dt * d->qacc[i];
    rotationRates(m, stage.data(), dt, rate.data());
    d->time = time + dt;
  }
  std::copy_n(q.data(), m->nq, d->qpos);
  mj_integratePos(m, d->qpos, sumV.data(), h);
  for (int i = 0; i < n; ++i)
    d->qvel[i] = v[i] + h * sumA[i];
  d->time = time + h;
}
std::string label(const mjModel *m, mjtObj kind, int i) {
  const char *name = mj_id2name(m, kind, i);
  std::string value = name ? name : "";
  for (char &c : value)
    if (c == '\t' || c == '\r' || c == '\n')
      c = ' ';
  return value;
}
void writeInventory(std::ostream &out, const mjModel *m) {
  out << std::setprecision(17) << "model\t" << m->nq << '\t' << m->nv << '\t'
      << m->nu << '\t' << m->opt.timestep << "\n";
  for (int i = 0; i < m->nbody; ++i)
    out << "body\t" << i << '\t' << label(m, mjOBJ_BODY, i) << '\t'
        << m->body_parentid[i] << '\t' << m->body_mass[i] << '\t'
        << m->body_inertia[3 * i] << '\t' << m->body_inertia[3 * i + 1] << '\t'
        << m->body_inertia[3 * i + 2] << "\n";
  for (int i = 0; i < m->njnt; ++i)
    out << "joint\t" << i << '\t' << label(m, mjOBJ_JOINT, i) << '\t'
        << m->jnt_bodyid[i] << '\t' << m->jnt_type[i] << '\t'
        << m->jnt_limited[i] + 0 << '\t' << m->jnt_range[2 * i] << '\t'
        << m->jnt_range[2 * i + 1] << "\n";
  for (int i = 0; i < m->nu; ++i)
    out << "actuator\t" << i << '\t' << label(m, mjOBJ_ACTUATOR, i) << '\t'
        << m->actuator_ctrllimited[i] + 0 << '\t'
        << m->actuator_ctrlrange[2 * i] << '\t'
        << m->actuator_ctrlrange[2 * i + 1] << "\n";
  for (int i = 0; i < m->ngeom; ++i)
    out << "geom\t" << i << '\t' << label(m, mjOBJ_GEOM, i) << '\t'
        << m->geom_bodyid[i] << '\t' << m->geom_type[i] << '\t'
        << m->geom_contype[i] << '\t' << m->geom_conaffinity[i] << '\t'
        << m->geom_size[3 * i] << '\t' << m->geom_size[3 * i + 1] << '\t'
        << m->geom_size[3 * i + 2] << '\t' << m->geom_rgba[4 * i] << '\t'
        << m->geom_rgba[4 * i + 1] << '\t' << m->geom_rgba[4 * i + 2] << '\t'
        << m->geom_rgba[4 * i + 3] << "\n";
}
void writeInventoryFile(const char *path, const mjModel *model) {
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path);
  writeInventory(out, model);
  out.close();
}
} // namespace

// The parent owns a private mapping for the duration of a model session.
// A successful pipe response publishes the two lengths. The parent copies
// the output before issuing another command. Very long traces use files.
struct ResultArea {
  static constexpr size_t traceBytes = 1 << 20;
  static constexpr size_t poseBytes = 3 << 20;
  static constexpr size_t size = 8 + traceBytes + poseBytes;
  char *base = nullptr;

  void attach(const char *name) {
    int fd = shm_open(name, O_RDWR, 0);
    if (fd < 0) return;
    struct stat info{};
    if (fstat(fd, &info) == 0 && info.st_size >= static_cast<off_t>(size)) {
      void *bytes = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (bytes != MAP_FAILED) base = static_cast<char *>(bytes);
    }
    close(fd);
  }
  ~ResultArea() {
    if (base) munmap(base, size);
  }
};

class ResultStream : public std::streambuf {
public:
  void bind(char *bytes, size_t capacity) { setp(bytes, bytes + capacity); }
  uint32_t size() const { return pbase() ? static_cast<uint32_t>(pptr() - pbase()) : 0; }
};

struct ResidentMechanism {
  Model base{nullptr, mj_deleteModel};
  Model edited{nullptr, mj_deleteModel};
  std::vector<State> workspaces;
  ResultArea results;

  void reserveStates(size_t count) {
    while (workspaces.size() < count) {
      State state(mj_makeData(base.get()), mj_deleteData);
      check(bool(state), "Cannot allocate mechanism state.");
      workspaces.push_back(std::move(state));
    }
  }

  mjModel *forRun(bool changes) {
    if (!changes) return base.get();
    if (!edited) {
      edited.reset(mj_copyModel(nullptr, base.get()));
      check(bool(edited), "Cannot allocate editable mechanism.");
    } else {
      // Only these authored fields can be edited. mj_setConst rebuilds derived
      // quantities before every edited run. The pristine asset is never edited.
      std::copy_n(base->body_mass, base->nbody, edited->body_mass);
      std::copy_n(base->body_inertia, 3 * base->nbody, edited->body_inertia);
      std::copy_n(base->jnt_limited, base->njnt, edited->jnt_limited);
      std::copy_n(base->jnt_range, 2 * base->njnt, edited->jnt_range);
      std::copy_n(base->actuator_ctrllimited, base->nu, edited->actuator_ctrllimited);
      std::copy_n(base->actuator_ctrlrange, 2 * base->nu, edited->actuator_ctrlrange);
    }
    return edited.get();
  }
};
int numiMechanism(int argc, const char *const *argv, ResidentMechanism *resident = nullptr, std::ostream &message = std::cout,
                  mjData *workspace = nullptr, double *peakResult = nullptr) {
  // Export the exact applied inputs for verification by external simulators.
  std::ofstream controls;
  if (argc >= 11 && std::string_view(argv[argc - 2]) == "--controls-out") {
    controls.exceptions(std::ios::badbit | std::ios::failbit);
    controls.open(argv[argc - 1], std::ios::binary);
    argc -= 2;
  }
  const char *recording = nullptr;
  if (argc >= 11 && std::string_view(argv[argc - 2]) == "--recording-in") {
    recording = argv[argc-1]; argc -= 2;
  }
  const char *inventory = nullptr;
  if (argc >= 5 && std::string_view(argv[argc - 2]) == "--inventory-out") {
    inventory = argv[argc - 1];
    argc -= 2;
  }
  if (std::string(argv[1]) == "--compile-mechanism") {
    check(argc == 4, "--compile-mechanism SOURCE.xml OUTPUT.mjb");
    char error[2048] = {};
    Model source(mj_loadXML(argv[2], nullptr, error, sizeof(error)),
                 mj_deleteModel);
    check(bool(source), error);
    check(!source->nplugin,
          "Portable mechanisms do not load external plugins.");
    Model frozen(mj_embedAssets(source.get(), error, sizeof(error)),
                 mj_deleteModel);
    check(bool(frozen), error);
    mj_saveModel(frozen.get(), argv[3], nullptr, 0);
    if (frozen->opt.noslip_iterations > 0)
      message << "requires_mujoco_noslip\n";
    if (frozen->na || frozen->nflex || frozen->nmocap ||
        (frozen->opt.integrator != mjINT_RK4 && frozen->opt.integrator != mjINT_EULER &&
         frozen->opt.integrator != mjINT_IMPLICITFAST))
      message << "requires_mujoco_dynamics\n";
    if (inventory)
      writeInventoryFile(inventory, frozen.get());
    check(std::filesystem::file_size(argv[3]) ==
              static_cast<size_t>(mj_sizeModel(frozen.get())),
          "Incomplete compiled model.");
    return 0;
  }
  const bool preview = std::string_view(argv[1]) == "--preview-meshes";
  check((preview && argc == 4) || argc == 3 || argc == 9 || argc == 10 || argc == 11,
        "--inspect-mechanism MODEL.mjb or --run-mechanism MODEL.mjb TRACE.csv "
        "projected|mujoco STEPS DRIVE BODY MASS_SCALE");
  Model owned(nullptr, mj_deleteModel);
  if (!resident) owned.reset(mj_loadModel(argv[2], nullptr));
  auto *m = resident ? resident->base.get() : owned.get();
  check(bool(m), "Cannot open this compiled mechanism.");
  check(!m->nplugin, "External plugins are unsupported.");
  if (std::string_view(argv[1]) == "--channel-catalog") { numi::controlCatalog(m, message); return 0; }
  if (preview) {
    check(argc == 4, "--preview-meshes MODEL.mjb OUTPUT.bin");
    numi::writePreviewMeshes(argv[3], m);
    return 0;
  }
  if (inventory)
    writeInventoryFile(inventory, m);
  if (std::string(argv[1]) == "--inspect-mechanism") {
    writeInventory(message, m);
    return 0;
  }
  check(argc == 9 || argc == 10 || argc == 11,
        "Incorrect mechanism run options.");
  const std::string backend = argv[4];
  const int steps = std::stoi(argv[5]), body = std::stoi(argv[7]);
  const double drive = std::stod(argv[6]), scale = std::stod(argv[8]);
  const bool revision5 = backend == "projected" || backend == "active-set";
  const bool revision4 =
      revision5 || backend == "projected-v4" || backend == "active-set-v4";
  const bool current = revision4 || backend == "active-set-v3" ||
                       backend == "projected-v3" || backend == "projected-v2";
  const bool native = current || backend == "projected-v1";
  check(native || backend == "mujoco", "Choose projected or mujoco.");
  check(m->nv > 0 && m->nv <= 128 && steps >= 1 && steps <= 10000 &&
            body >= 0 && body < m->nbody && scale >= 0.05 && scale <= 20 &&
            std::abs(drive) <= 1,
        "Invalid model size, body, scale, drive or step count.");
  if (native)
    check(!m->opt.noslip_iterations, "No-slip iterations require the MuJoCo solver.");
  if (native)
    check(!m->na && !m->nflex && !m->nmocap && !m->nplugin,
          "Projected solver requires stateless drives and rigid bodies.");
  if (native)
    check(m->opt.integrator == mjINT_RK4 || m->opt.integrator == mjINT_EULER ||
              m->opt.integrator == mjINT_IMPLICITFAST,
          "Projected solver supports Euler, RK4 and implicitfast.");
  if (resident) m = resident->forRun(scale != 1 || argc == 11);
  if (argc == 11) {
    std::ifstream edits(argv[10]);
    check(bool(edits), "Cannot read mechanism edits.");
    std::string kind;
    int index;
    double low, high;
    while (edits >> kind) {
      check(bool(edits >> index >> low >> high) && std::isfinite(low) &&
                std::isfinite(high) && low < high,
            "Invalid range edit.");
      if (kind == "joint") {
        check(index >= 0 && index < m->njnt &&
                  (m->jnt_type[index] == mjJNT_HINGE ||
                   m->jnt_type[index] == mjJNT_SLIDE),
              "Choose a hinge or slide joint.");
        m->jnt_limited[index] = 1;
        m->jnt_range[2 * index] = low;
        m->jnt_range[2 * index + 1] = high;
      } else if (kind == "actuator") {
        check(index >= 0 && index < m->nu, "Unknown actuator.");
        m->actuator_ctrllimited[index] = 1;
        m->actuator_ctrlrange[2 * index] = low;
        m->actuator_ctrlrange[2 * index + 1] = high;
      } else
        throw std::runtime_error("Unknown range edit.");
    }
  }
  State ownedState(workspace ? nullptr : mj_makeData(m), mj_deleteData);
  mjData *d = workspace ? workspace : ownedState.get();
  check(d != nullptr, "Cannot allocate mechanism state.");
  if (scale != 1) {
    check(body > 0 && m->body_mass[body] > 0,
          "Select a moving body with positive mass.");
    m->body_mass[body] *= scale;
    for (int j = 0; j < 3; ++j)
      m->body_inertia[3 * body + j] *= scale;
  }
  if (scale != 1 || argc == 11)
    mj_setConst(m, d);
  if (m->nkey)
    mj_resetDataKeyframe(m, d, 0);
  else
    mj_resetData(m, d);
  const bool stepOnly = std::string_view(argv[1]) == "--time-mechanism";
  const bool savePoses = argc >= 10 && std::string_view(argv[9]) != "-";
  check(!peakResult || !savePoses, "Peak-only sweeps cannot save poses.");
  // General format with 17 significant digits fits in 32 bytes per field.
  const size_t forceBytes = (steps + 1) * sizeof(double);
  const size_t traceBound = 4096 + 32ull * (steps + 1) * (m->nq + m->nv + 3) + forceBytes;
  char *shared = resident && !peakResult && traceBound <= ResultArea::traceBytes
                     ? resident->results.base : nullptr;
  // Keep the sampled force column adjacent to the CSV so AppKit can draw
  // the full trace without first parsing every joint coordinate.
  double *normalSamples = shared ? reinterpret_cast<double *>(
      shared + 8 + ResultArea::traceBytes - forceBytes) : nullptr;
  ResultStream traceBuffer, poseBuffer;
  std::ofstream traceFile, poseFile;
  std::ostream out(shared ? static_cast<std::streambuf *>(&traceBuffer) : traceFile.rdbuf());
  std::ostream poses(shared ? static_cast<std::streambuf *>(&poseBuffer) : poseFile.rdbuf());
  if (!peakResult) {
    if (shared) traceBuffer.bind(shared + 8, ResultArea::traceBytes - forceBytes);
    else {
      traceFile.exceptions(std::ios::badbit | std::ios::failbit);
      traceFile.open(argv[3]);
    }
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "time_s";
    for (int j = 0; j < m->nq; ++j) out << ",q" << j;
    for (int j = 0; j < m->nv; ++j) out << ",v" << j;
    out << ",contact_normal_N,contacts\n";
  }
  std::vector<float> frame;
  if (savePoses) {
    check(m->ngeom <= 1024, "Preview supports up to 1024 geoms.");
    frame.resize(1 + 7 * m->ngeom);
    if (shared) poseBuffer.bind(shared + 8 + ResultArea::traceBytes, ResultArea::poseBytes);
    else {
      poseFile.exceptions(std::ios::badbit | std::ios::failbit);
      poseFile.open(argv[9], std::ios::binary);
    }
    poses.exceptions(std::ios::badbit | std::ios::failbit);
  }
  const int stride = std::max(1, (steps + 99) / 100);
  Diagnostics stats;
  stats.recording = recording != nullptr;
  stats.optimized = revision5;
  stats.independent = backend == "active-set" || backend == "active-set-v4" ||
                      backend == "active-set-v3" ||
                      (revision4 && m->opt.cone == mjCONE_ELLIPTIC);
  stats.revision3 = revision4 || backend == "projected-v3" || backend == "active-set-v3";
  stats.compatibleRotation = (revision4 || backend == "projected-v3") && m->opt.integrator == mjINT_RK4 &&
      std::any_of(m->jnt_type, m->jnt_type + m->njnt, [](int type) {
        return type == mjJNT_FREE || type == mjJNT_BALL;
      });
  if (revision4 && stats.compatibleRotation && m->ntree == 1 && !mj_isSparse(m) &&
      m->opt.cone == mjCONE_PYRAMIDAL && m->opt.solver == mjSOL_NEWTON &&
      !(m->opt.enableflags & mjENBL_SLEEP)) {
    stats.unilateral = std::make_unique<numi::UnilateralSolver>(m);
    stats.planePairs = std::make_unique<numi::PlaneBroadphase>(m);
  }
  std::unique_ptr<numi::RecordedMechanism> experiment;
  if (recording) {
    check(!stepOnly && (revision4 || !native), "Recorded controls require the current solver revision.");
    experiment = std::make_unique<numi::RecordedMechanism>(m,recording,steps);
  }
  const double initialTime = d->time;
  numi::MechanismSolver solver(m, revision5);
  double stepSeconds = 0, peakNormal = 0;
  const auto rolloutStart = std::chrono::steady_clock::now();
  for (int i = 0; i <= steps; ++i) {
    if (experiment) experiment->apply(d,i,i<steps);
    if (!stepOnly || i == steps) {
      if (current)
        acceleratedForward(m, d, solver, stats, true);
      else if (native) {
        acceleration(m, d, stats);
      } else {
        mj_forward(m, d);
        stats.normal = 0;
        stats.contacts = d->ncon;
        for (int c = 0; c < d->ncon; ++c) {
          double f[6]{};
          mj_contactForce(m, d, c, f);
          stats.normal += f[0];
        }
      }
      if (experiment) experiment->observe(d,i,stats.normal);
      if (savePoses && (i % stride == 0 || i == steps)) {
        frame[0] = static_cast<float>(d->time);
        for (int g = 0; g < m->ngeom; ++g) {
          double quat[4];
          mju_mat2Quat(quat, d->geom_xmat + 9 * g);
          float *pose = frame.data() + 1 + 7 * g;
          for (int k = 0; k < 3; ++k)
            pose[k] = d->geom_xpos[3 * g + k];
          for (int k = 0; k < 4; ++k)
            pose[3 + k] = quat[k];
        }
        poses.write(reinterpret_cast<const char *>(frame.data()), frame.size() * sizeof(float));
      }
      for (int j = 0; j < m->nq; ++j)
        check(std::isfinite(d->qpos[j]), "Nonfinite position.");
      for (int j = 0; j < m->nv; ++j)
        check(std::isfinite(d->qvel[j]) && std::abs(d->qvel[j]) < 1e7, "Unstable velocity.");
      check(std::isfinite(stats.normal), "Nonfinite contact force.");
      if (normalSamples) normalSamples[i] = stats.normal;
      peakNormal = std::max(peakNormal, stats.normal);
      if (!peakResult) {
        std::array<char, 16384> buffer;
        char *cursor = buffer.data();
        auto field = [&](double value) {
          auto result = std::to_chars(cursor, buffer.data() + buffer.size() - 1,
                                      value, std::chars_format::general, 17);
          check(result.ec == std::errc{}, "CSV row exceeded its supported size.");
          cursor = result.ptr;
          *cursor++ = ',';
        };
        field(d->time);
        for (int j = 0; j < m->nq; ++j) field(d->qpos[j]);
        for (int j = 0; j < m->nv; ++j) field(d->qvel[j]);
        field(stats.normal);
        field(stats.contacts);
        cursor[-1] = '\n';
        out.write(buffer.data(), cursor - buffer.data());
      }
    }
    if (i == steps)
      break;
    if (!experiment) for (int j = 0; j < m->nu; ++j) {
      double f = drive * std::sin(0.07 * (i + 1) + 0.4 * j);
      d->ctrl[j] =
          m->actuator_ctrllimited[j]
              ? std::clamp(
                    f * std::max(std::abs(m->actuator_ctrlrange[2 * j]),
                                 std::abs(m->actuator_ctrlrange[2 * j + 1])),
                    m->actuator_ctrlrange[2 * j],
                    m->actuator_ctrlrange[2 * j + 1])
              : f;
    }
    if (controls.is_open())
      controls.write(reinterpret_cast<const char *>(d->ctrl), m->nu * sizeof(mjtNum));
    std::chrono::steady_clock::time_point start;
    if (!peakResult) start = std::chrono::steady_clock::now();
    if (current)
      acceleratedStep(m, d, solver, stats,
                      revision5 && !stepOnly &&
                          !(m->opt.enableflags & mjENBL_SLEEP));
    else if (native)
      legacyStep(m, d, stats);
    else
      mj_step(m, d);
    if (!peakResult)
      stepSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    check(std::abs(d->time - (initialTime + (i + 1) * m->opt.timestep)) < 1e-8 * (i + 1),
          "Solver reset during rollout.");
  }
  if (experiment) experiment->finish();
  if (peakResult) {
    *peakResult = peakNormal;
    return 0;
  }
  if (shared) {
    const uint32_t lengths[]{traceBuffer.size(), poseBuffer.size()};
    std::memcpy(shared, lengths, sizeof(lengths));
  } else {
    traceFile.close();
    if (savePoses) poseFile.close();
  }
  message << backend << " steps=" << steps
            << " step_ms=" << stepSeconds * 1000 << " rollout_ms="
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - rolloutStart)
                   .count()
            << " result_transport=" << (shared ? "memory" : "file")
            << " max_constraint_rows=" << stats.rows << " max_iterations="
            << std::max(stats.iterations, solver.iterations)
            << " active_set_stages=" << stats.activeSetStages
            << " unilateral_stages=" << stats.unilateralStages
            << " compatible_stages=" << stats.compatibleStages
            << " damped_steps=" << solver.dampedSteps
            << " elliptic_retries=" << solver.coneRetries
            << " legacy_fallbacks=" << stats.legacyFallbacks
            << " fallbacks=" << solver.fallbacks << " peak_normal_N=" << std::setprecision(17) << peakNormal << "\n";
  return 0;
}

// A suite keeps one loaded executable while giving every timing sample a
// freshly loaded model, data, solver and initial state. Input fields are TSV:
// backend, step count, drive amplitude, compiled model path.
static int timeSuite(const char *program, const char *path) {
  std::ifstream suite(path);
  check(bool(suite), "Cannot open timing suite.");
  std::string line;
  size_t index = 0;
  while (std::getline(suite, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    std::array<std::string, 4> fields;
    size_t start = 0;
    for (size_t j = 0; j < 3; ++j) {
      const auto end = line.find('\t', start);
      check(end != std::string::npos && end > start,
            "Expected backend, steps, drive and model path.");
      fields[j] = line.substr(start, end - start);
      start = end + 1;
    }
    fields[3] = line.substr(start);
    check(!fields[3].empty(), "Missing compiled model in timing suite.");
    const char *args[]{program,
                       "--time-mechanism",
                       fields[3].c_str(),
                       "/dev/null",
                       fields[0].c_str(),
                       fields[1].c_str(),
                       fields[2].c_str(),
                       "0",
                       "1"};
    try {
      numiMechanism(9, args);
    } catch (const std::exception &e) {
      throw std::runtime_error("Timing sample " + std::to_string(index + 1) +
                               ": " + e.what());
    }
    ++index;
    std::cout.flush();
  }
  check(suite.eof() && index > 0, "Timing suite is empty or incomplete.");
  return 0;
}


namespace {
uint32_t readWord() {
  uint32_t value;
  check(bool(std::cin.read(reinterpret_cast<char *>(&value), sizeof(value))), "Incomplete session frame.");
  return value;
}
void reply(int fd, uint32_t status, const std::string &text) {
  check(text.size() <= 16u << 20, "Session response too large.");
  const uint32_t header[2]{status, static_cast<uint32_t>(text.size())};
  auto send = [fd](const char *p, size_t n) {
    while (n) {
      const auto written = write(fd, p, n);
      if (written < 0 && errno == EINTR) continue;
      check(written > 0, "Cannot deliver worker response.");
      n -= written;
      p += written;
    }
  };
  send(reinterpret_cast<const char *>(header), sizeof(header));
  send(text.data(), text.size());
}
// Sweep settings share one immutable compiled model. Every lane owns
// its data arena and each trial starts with the same normal reset as Run.
struct DriveSweep {
  ResidentMechanism &session;
  const std::vector<std::string> &args;
  std::vector<double> peaks;
  std::vector<std::exception_ptr> errors;
  std::atomic<size_t> next{0};

  static void runLane(void *context, size_t lane) noexcept {
    auto &job = *static_cast<DriveSweep *>(context);
    const auto &args = job.args;
    for (;;) {
      const size_t i = job.next.fetch_add(1, std::memory_order_relaxed);
      if (i >= job.peaks.size()) break;
      try {
        const char *request[]{"numi", "--run-mechanism", "-", "-", args[1].c_str(),
                              args[2].c_str(), args[4 + i].c_str(), args[3].c_str(), "1"};
        numiMechanism(9, request, &job.session, std::cout,
                      job.session.workspaces[lane].get(), &job.peaks[i]);
      } catch (...) {
        job.errors[i] = std::current_exception();
      }
    }
  }
};

void driveSweep(ResidentMechanism &session, const std::vector<std::string> &args,
                std::ostream &output) {
  check(args.size() >= 6 && args.size() <= 36, "Expected 2 to 32 drive settings.");
  const size_t count = args.size() - 4;
  session.reserveStates(1);
  const auto *state = session.workspaces.front().get();
  const size_t bytes = std::max<size_t>(1, state->nbuffer + state->narena);
  const size_t lanes = std::max<size_t>(1, std::min<size_t>(
      {count, std::thread::hardware_concurrency(), (192u << 20) / bytes}));
  session.reserveStates(lanes);
  DriveSweep job{session, args, std::vector<double>(count), std::vector<std::exception_ptr>(count)};
  dispatch_apply_f(lanes, DISPATCH_APPLY_AUTO, &job, DriveSweep::runLane);
  output << std::setprecision(17);
  for (size_t i = 0; i < count; ++i) {
    if (job.errors[i]) std::rethrow_exception(job.errors[i]);
    output << job.peaks[i] << '\n';
  }
}

int mechanismSession(const char *program, const char *shared, uint32_t size) {
  ResidentMechanism session;
  std::cin.tie(nullptr);
  // Keep incidental library messages out of the binary response stream.
  const int protocol = dup(STDOUT_FILENO);
  check(protocol >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "Cannot open worker response channel.");
  if (shared) {
    check(size && size <= 1u << 30, "Invalid compiled model size.");
    const int fd = shm_open(shared, O_RDONLY, 0);
    check(fd >= 0, "Cannot open shared model.");
    // The parent owns the shared memory name and unlinks it after the handshake.
    struct stat meta{};
    if (fstat(fd, &meta) != 0 || meta.st_size < size) { close(fd); throw std::runtime_error("Shared model size changed."); }
    void *buffer = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    check(buffer != MAP_FAILED, "Cannot map compiled model.");
    session.base.reset(mj_loadModelBuffer(buffer, size));
    munmap(buffer, size);
  } else {
    size = readWord();
    check(size && size <= 1u << 30, "Invalid compiled model size.");
    std::vector<char> bytes(size);
    check(bool(std::cin.read(bytes.data(), size)), "Incomplete compiled mechanism.");
    session.base.reset(mj_loadModelBuffer(bytes.data(), size));
  }
  check(bool(session.base) && !session.base->nplugin, "Cannot open the embedded mechanism.");
  std::ostringstream inventory;
  writeInventory(inventory, session.base.get());
  reply(protocol, 0, inventory.str());
  while (std::cin.peek() != EOF) {
    const uint32_t count = readWord();
    check(count >= 2 && count <= 36, "Invalid session argument count.");
    std::vector<std::string> values(count);
    std::vector<const char *> args{program};
    for (auto &arg : values) {
      const uint32_t length = readWord();
      check(length <= 65536, "Session argument too long.");
      arg.resize(length);
      check(bool(std::cin.read(arg.data(), length)) && arg.find('\0') == std::string::npos, "Invalid session argument.");
      args.push_back(arg.c_str());
    }
    try {
      std::ostringstream output;
      if (values[0] == "--map-results") {
        check(count == 2 && !session.results.base, "Invalid result mapping.");
        session.results.attach(values[1].c_str());
        reply(protocol, 0, session.results.base ? "mapped" : "files");
        continue;
      }
      if (values[0] == "--drive-sweep") {
        driveSweep(session, values, output);
        reply(protocol, 0, output.str());
        continue;
      }
      const bool peakOnly = values[0] == "--peak-mechanism";
      check(peakOnly || values[0] == "--run-mechanism" || values[0] == "--channel-catalog" ||
            values[0] == "--preview-meshes", "Unsupported session command.");
      if (peakOnly || values[0] == "--run-mechanism") session.reserveStates(1);
      auto *workspace = session.workspaces.empty() ? nullptr : session.workspaces.front().get();
      double peak = 0;
      numiMechanism(static_cast<int>(args.size()), args.data(), &session, output, workspace,
                    peakOnly ? &peak : nullptr);
      if (peakOnly) output << "peak_normal_N=" << std::setprecision(17) << peak;
      reply(protocol, 0, output.str());
    } catch (const std::exception &e) { reply(protocol, 1, e.what()); }
  }
  return 0;
}
} // namespace

int main(int argc, const char *const *argv) {
  try {
    if ((argc == 2 || argc == 4) && std::string_view(argv[1]) == "--model-session") {
      if (argc == 2) return mechanismSession(argv[0], nullptr, 0);
      const auto bytes = std::stoull(argv[3]);
      check(bytes > 0 && bytes <= (1u << 30), "Invalid shared model size.");
      return mechanismSession(argv[0], argv[2], static_cast<uint32_t>(bytes));
    }
    if (argc == 3 && std::string_view(argv[1]) == "--time-suite")
      return timeSuite(argv[0], argv[2]);
    check(
        argc >= 3 && (std::string(argv[1]) == "--compile-mechanism" ||
                      std::string(argv[1]) == "--inspect-mechanism" ||
                      std::string(argv[1]) == "--channel-catalog" ||
                      std::string(argv[1]) == "--preview-meshes" ||
                      std::string(argv[1]) == "--run-mechanism" ||
                      std::string(argv[1]) == "--time-mechanism"),
        "Choose --compile-mechanism, --inspect-mechanism or --run-mechanism.");
    return numiMechanism(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
