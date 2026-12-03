// The compiler, collision geometry, inertia and constraint Jacobians come from
// MuJoCo. The dense projected solver below owns its factor, impulses and steps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mujoco/mujoco.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using V = std::vector<double>;
using Model = std::unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using State = std::unique_ptr<mjData, decltype(&mj_deleteData)>;
void check(bool ok, const std::string &message) {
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
  int rows = 0, iterations = 0;
  double violation = 0;
  double normal = 0;
  int contacts = 0;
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
void rotationRates(const mjModel *m, const V &stage, double dt, V &velocity) {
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
void projectedStep(const mjModel *m, mjData *d, Diagnostics &stats) {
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
        rotationRates(m, previous, dt, s);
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
std::string label(const mjModel *m, mjtObj kind, int i) {
  const char *name = mj_id2name(m, kind, i);
  std::string value = name ? name : "";
  for (char &c : value)
    if (c == '\t' || c == '\r' || c == '\n')
      c = ' ';
  return value;
}
} // namespace
int numiMechanism(int argc, const char *const *argv) {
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
    check(std::filesystem::file_size(argv[3]) ==
              static_cast<size_t>(mj_sizeModel(frozen.get())),
          "Incomplete compiled model.");
    return 0;
  }
  check(argc == 3 || argc == 9 || argc == 10 || argc == 11,
        "--inspect-mechanism MODEL.mjb or --run-mechanism MODEL.mjb TRACE.csv "
        "projected|mujoco STEPS DRIVE BODY MASS_SCALE");
  Model m(mj_loadModel(argv[2], nullptr), mj_deleteModel);
  check(bool(m), "Cannot open this compiled mechanism.");
  check(!m->nplugin, "External plugins are unsupported.");
  if (std::string(argv[1]) == "--inspect-mechanism") {
    std::cout << std::setprecision(17) << "model\t" << m->nq << '\t' << m->nv
              << '\t' << m->nu << '\t' << m->opt.timestep << "\n";
    for (int i = 0; i < m->nbody; ++i)
      std::cout << "body\t" << i << '\t' << label(m.get(), mjOBJ_BODY, i)
                << '\t' << m->body_parentid[i] << '\t' << m->body_mass[i]
                << '\t' << m->body_inertia[3 * i] << '\t'
                << m->body_inertia[3 * i + 1] << '\t'
                << m->body_inertia[3 * i + 2] << "\n";
    for (int i = 0; i < m->njnt; ++i)
      std::cout << "joint\t" << i << '\t' << label(m.get(), mjOBJ_JOINT, i)
                << '\t' << m->jnt_bodyid[i] << '\t' << m->jnt_type[i] << '\t'
                << m->jnt_limited[i] + 0 << '\t' << m->jnt_range[2 * i] << '\t'
                << m->jnt_range[2 * i + 1] << "\n";
    for (int i = 0; i < m->nu; ++i)
      std::cout << "actuator\t" << i << '\t'
                << label(m.get(), mjOBJ_ACTUATOR, i) << '\t'
                << m->actuator_ctrllimited[i] + 0 << '\t'
                << m->actuator_ctrlrange[2 * i] << '\t'
                << m->actuator_ctrlrange[2 * i + 1] << "\n";
    for (int i = 0; i < m->ngeom; ++i)
      std::cout << "geom\t" << i << '\t' << label(m.get(), mjOBJ_GEOM, i)
                << '\t' << m->geom_bodyid[i] << '\t' << m->geom_type[i] << '\t'
                << m->geom_contype[i] << '\t' << m->geom_conaffinity[i] << '\t'
                << m->geom_size[3 * i] << '\t' << m->geom_size[3 * i + 1]
                << '\t' << m->geom_size[3 * i + 2] << '\t'
                << m->geom_rgba[4 * i] << '\t' << m->geom_rgba[4 * i + 1]
                << '\t' << m->geom_rgba[4 * i + 2] << '\t'
                << m->geom_rgba[4 * i + 3] << "\n";
    return 0;
  }
  check(argc == 9 || argc == 10 || argc == 11,
        "Incorrect mechanism run options.");
  const std::string backend = argv[4];
  const int steps = std::stoi(argv[5]), body = std::stoi(argv[7]);
  const double drive = std::stod(argv[6]), scale = std::stod(argv[8]);
  const bool native = backend == "projected";
  check(native || backend == "mujoco", "Choose projected or mujoco.");
  check(m->nv > 0 && m->nv <= 128 && steps >= 1 && steps <= 10000 &&
            body >= 0 && body < m->nbody && scale >= 0.05 && scale <= 20 &&
            std::abs(drive) <= 1,
        "Invalid model size, body, scale, drive or step count.");
  if (native)
    check(!m->na && !m->nflex && !m->nmocap && !m->nplugin &&
              m->opt.noslip_iterations == 0,
          "Projected solver requires stateless drives and rigid bodies.");
  if (native)
    check(m->opt.integrator == mjINT_RK4 || m->opt.integrator == mjINT_EULER ||
              m->opt.integrator == mjINT_IMPLICITFAST,
          "Projected solver supports Euler, RK4 and implicitfast.");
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
  State d(mj_makeData(m.get()), mj_deleteData);
  check(bool(d), "Cannot allocate mechanism state.");
  if (scale != 1) {
    check(body > 0 && m->body_mass[body] > 0,
          "Select a moving body with positive mass.");
    m->body_mass[body] *= scale;
    for (int j = 0; j < 3; ++j)
      m->body_inertia[3 * body + j] *= scale;
  }
  if (scale != 1 || argc == 11)
    mj_setConst(m.get(), d.get());
  mj_resetData(m.get(), d.get());
  if (m->nkey)
    mj_resetDataKeyframe(m.get(), d.get(), 0);
  std::ofstream out(argv[3]);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(17) << "time_s";
  for (int j = 0; j < m->nq; ++j)
    out << ",q" << j;
  for (int j = 0; j < m->nv; ++j)
    out << ",v" << j;
  out << ",contact_normal_N,contacts\n";
  std::ofstream poses;
  if (argc >= 10) {
    check(m->ngeom <= 1024, "Preview supports up to 1024 geoms.");
    poses.open(argv[9], std::ios::binary);
    poses.exceptions(std::ios::badbit | std::ios::failbit);
  }
  const int stride = std::max(1, (steps + 99) / 100);
  Diagnostics stats;
  double stepSeconds = 0;
  for (int i = 0; i <= steps; ++i) {
    if (native) {
      acceleration(m.get(), d.get(), stats);
    } else {
      mj_forward(m.get(), d.get());
      stats.normal = 0;
      stats.contacts = d->ncon;
      for (int c = 0; c < d->ncon; ++c) {
        double f[6]{};
        mj_contactForce(m.get(), d.get(), c, f);
        stats.normal += f[0];
      }
    }
    if (poses.is_open() && (i % stride == 0 || i == steps)) {
      float stamp = static_cast<float>(d->time);
      poses.write(reinterpret_cast<const char *>(&stamp), sizeof(stamp));
      for (int g = 0; g < m->ngeom; ++g) {
        double quat[4];
        mju_mat2Quat(quat, d->geom_xmat + 9 * g);
        float pose[7];
        for (int k = 0; k < 3; ++k)
          pose[k] = d->geom_xpos[3 * g + k];
        for (int k = 0; k < 4; ++k)
          pose[3 + k] = quat[k];
        poses.write(reinterpret_cast<const char *>(pose), sizeof(pose));
      }
    }
    out << d->time;
    for (int j = 0; j < m->nq; ++j) {
      check(std::isfinite(d->qpos[j]), "Nonfinite position.");
      out << ',' << d->qpos[j];
    }
    for (int j = 0; j < m->nv; ++j) {
      check(std::isfinite(d->qvel[j]) && std::abs(d->qvel[j]) < 1e7,
            "Unstable velocity.");
      out << ',' << d->qvel[j];
    }
    out << ',' << stats.normal << ',' << stats.contacts << "\n";
    if (i == steps)
      break;
    for (int j = 0; j < m->nu; ++j) {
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
    auto start = std::chrono::steady_clock::now();
    if (native)
      projectedStep(m.get(), d.get(), stats);
    else
      mj_step(m.get(), d.get());
    stepSeconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    check(std::abs(d->time - (i + 1) * m->opt.timestep) < 1e-8 * (i + 1),
          "Solver reset during rollout.");
  }
  out.close();
  std::cout << backend << " steps=" << steps
            << " step_ms=" << stepSeconds * 1000
            << " max_constraint_rows=" << stats.rows
            << " max_iterations=" << stats.iterations << "\n";
  return 0;
}

int main(int argc, const char *const *argv) {
  try {
    check(
        argc >= 3 && (std::string(argv[1]) == "--compile-mechanism" ||
                      std::string(argv[1]) == "--inspect-mechanism" ||
                      std::string(argv[1]) == "--run-mechanism"),
        "Choose --compile-mechanism, --inspect-mechanism or --run-mechanism.");
    return numiMechanism(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
