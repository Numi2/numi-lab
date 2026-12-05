#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace numi {
inline void writeMechanismPose(std::ostream &out,
                               const std::vector<float> &pose) {
  out.write(reinterpret_cast<const char *>(pose.data()),
            pose.size() * sizeof(float));
}
inline void captureMechanismPose(const mjModel *m, const mjData *d,
                                 std::vector<float> &pose) {
  pose.resize(1 + 7 * m->ngeom);
  pose[0] = d->time;
  for (int g = 0; g < m->ngeom; ++g) {
    double q[4];
    mju_mat2Quat(q, d->geom_xmat + 9 * g);
    std::copy_n(d->geom_xpos + 3 * g, 3, pose.data() + 1 + 7 * g);
    std::copy_n(q, 4, pose.data() + 4 + 7 * g);
  }
}
inline bool compensatedPositionServo(const mjModel *m, int a) {
  const int j = m->actuator_trnid[2 * a];
  const auto *bias = m->actuator_biasprm + mjNBIAS * a;
  const double kp = m->actuator_gainprm[mjNGAIN * a];
  return (m->actuator_trntype[a] == mjTRN_JOINT ||
          m->actuator_trntype[a] == mjTRN_JOINTINPARENT) &&
         j >= 0 &&
         (m->jnt_type[j] == mjJNT_HINGE || m->jnt_type[j] == mjJNT_SLIDE) &&
         m->actuator_dyntype[a] == mjDYN_NONE &&
         m->actuator_gaintype[a] == mjGAIN_FIXED &&
         m->actuator_biastype[a] == mjBIAS_AFFINE && kp > 0 && bias[0] == 0 &&
         bias[1] == -kp && bias[2] <= 0 && m->actuator_gear[6 * a] != 0;
}
inline void controlCatalog(const mjModel *m, std::ostream &out) {
  for (int a = 0; a < m->nu; ++a) {
    const bool joint = m->actuator_trntype[a] == mjTRN_JOINT ||
                       m->actuator_trntype[a] == mjTRN_JOINTINPARENT;
    const int j = joint ? m->actuator_trnid[2 * a] : -1;
    const char *unit = "native";
    if (j >= 0 &&
        (m->jnt_type[j] == mjJNT_SLIDE || m->jnt_type[j] == mjJNT_HINGE) &&
        m->actuator_gaintype[a] == mjGAIN_FIXED &&
        m->actuator_biastype[a] == mjBIAS_AFFINE &&
        m->actuator_dyntype[a] == mjDYN_NONE) {
      const double k = m->actuator_gainprm[mjNGAIN * a];
      const double *b = m->actuator_biasprm + mjNBIAS * a;
      if (k > 0 && !b[0]) {
        const bool angle = m->jnt_type[j] == mjJNT_HINGE;
        if (b[1] == -k)
          unit = angle ? "rad" : "m";
        else if (!b[1] && b[2] == -k)
          unit = angle ? "rad/s" : "m/s";
      }
    }
    out << a << '\t' << j << '\t' << unit;
    if ((std::string_view(unit) == "rad" || std::string_view(unit) == "m") &&
        !compensatedPositionServo(m, a))
      out << "\traw-only";
    out << '\n';
  }
}
// One cursor walks the commands at integration time. A separate cursor scores
// every original measurement, including multiple readings near one solver step.
class RecordedMechanism {
  enum Kind {
    control,
    position,
    velocity,
    effort,
    normal,
    pair,
    applied,
    servo,
    refvel
  };
  struct Contact {
    int a = -1, b = -1;
    double force = 0, point[3]{};
  };
  struct Signal {
    int kind = 0, id = 0, other = 0, body = -1, peak = -1, step = 0,
        clipped = 0;
    double error = -1, command = 0;
    int velocitySignal = -1, dof = -1;
    Contact contact;
    std::vector<float> pose;
  };
  const mjModel *m;
  std::string path;
  int cursor = 0, next = 0;
  bool linear = false;
  std::vector<double> times, values;
  std::vector<Signal> signals;
  std::vector<Contact> contacts;
  std::ofstream samples;
  std::unique_ptr<mjData, decltype(&mj_deleteData)> gravityState{nullptr,
                                                                 mj_deleteData};
  std::vector<mjtNum> gravity;
  static bool input(int kind) {
    return kind == control || kind == applied || kind == servo ||
           kind == refvel;
  }
  static void require(bool ok, const char *message) {
    if (!ok)
      throw std::runtime_error(message);
  }
  double value(int row, int col) const {
    return values[size_t(row) * signals.size() + col];
  }
  bool onBranch(int geom, int body) const {
    if (geom < 0 || body < 0)
      return false;
    for (int b = m->geom_bodyid[geom]; b; b = m->body_parentid[b])
      if (b == body)
        return true;
    return false;
  }
  bool matches(const Signal &s, const Contact &c) const {
    if (s.kind == pair)
      return c.a == s.id && c.b == s.other;
    return s.body < 0 || onBranch(c.a, s.body) || onBranch(c.b, s.body);
  }

public:
  RecordedMechanism(const mjModel *model, const std::string &request, int steps)
      : m(model), path(request) {
    std::ifstream f(path);
    int n = 0, k = 0, mode = -1;
    std::string magic;
    require(bool(f >> magic >> n >> k >> mode) && magic == "NREC1" && n >= 2 &&
                n <= 10001 && k >= 1 && k <= 127 && (mode == 0 || mode == 1),
            "Invalid recorded-control table.");
    std::ofstream catalog;
    catalog.exceptions(std::ios::badbit | std::ios::failbit);
    catalog.open(path + ".catalog");
    controlCatalog(m, catalog);
    catalog.close();
    linear = mode;
    signals.resize(k);
    for (auto &s : signals) {
      require(bool(f >> s.kind >> s.id >> s.other) && s.kind >= control &&
                  s.kind <= refvel,
              "Unknown recorded channel.");
      int limit = (s.kind == control || s.kind == servo || s.kind == refvel)
                      ? m->nu
                  : s.kind == position ? m->nq
                  : s.kind == pair     ? m->ngeom
                  : s.kind == normal   ? 1
                                       : m->nv;
      require(s.id >= 0 && s.id < limit,
              "Recorded channel no longer matches the model.");
      if (s.kind == pair)
        require(s.other > s.id && s.other < m->ngeom,
                "Choose two distinct contact geoms.");
      if (s.kind == position || s.kind == velocity || s.kind == effort) {
        const int *adr = s.kind == position ? m->jnt_qposadr : m->jnt_dofadr;
        const int j = int(std::upper_bound(adr, adr + m->njnt, s.id) - adr) - 1;
        require(j >= 0, "Unknown recorded joint.");
        s.body = m->jnt_bodyid[j];
      }
    }
    std::vector<bool> compensated(m->nv);
    for (auto &s : signals) {
      if (s.kind != servo && s.kind != refvel)
        continue;
      int paired = 0;
      for (int i = 0; i < k; ++i) {
        const auto &other = signals[i];
        if (other.id != s.id)
          continue;
        require(other.kind != control,
                "Choose a raw or compensated target for each actuator.");
        if (other.kind == servo)
          ++paired;
        if (other.kind == refvel)
          s.velocitySignal = i;
      }
      require(paired == 1, "A target velocity needs a compensated position "
                           "target for the same actuator.");
      if (s.kind != servo)
        continue;
      const int a = s.id, j = m->actuator_trnid[2 * a];
      require(compensatedPositionServo(m, a),
              "Gravity feedforward requires a direct hinge or slide position "
              "servo.");
      s.dof = m->jnt_dofadr[j];
      require(!compensated[s.dof],
              "Choose one gravity-compensated drive per joint.");
      compensated[s.dof] = true;
      if (!gravityState) {
        gravityState.reset(mj_makeData(m));
        require(bool(gravityState),
                "Could not allocate the gravity reference state.");
        gravity.resize(m->nv);
      }
    }
    times.resize(n);
    values.resize(size_t(n) * k);
    for (int i = 0; i < n; ++i) {
      require(bool(f >> times[i]) && std::isfinite(times[i]) &&
                  (i ? times[i] > times[i - 1] : times[i] == 0),
              "Invalid recording time.");
      for (int j = 0; j < k; ++j) {
        auto &x = values[size_t(i) * k + j];
        require(bool(f >> x) && std::isfinite(x), "Invalid recorded value.");
      }
    }
    std::string extra;
    require(!(f >> extra), "Unexpected recorded data.");
    const double count = times.back() / m->opt.timestep;
    require(
        std::isfinite(count) && count <= 10000.000000001 &&
            std::max(1, int(std::ceil(
                            count - 8 * std::numeric_limits<double>::epsilon() *
                                        std::max(1., count)))) == steps,
        "Run duration must match the recording.");
    samples.exceptions(std::ios::failbit | std::ios::badbit);
    samples.open(path + ".samples", std::ios::binary);
  }
  void apply(mjData *d, int step, bool integrating) {
    const double t = step * m->opt.timestep;
    // Tolerate only roundoff at a tick that represents an authored transition.
    const double eps =
        8 * std::numeric_limits<double>::epsilon() * std::max(1., t);
    while (cursor + 1 < int(times.size()) && times[cursor + 1] <= t + eps)
      ++cursor;
    if (gravityState) {
      // Inverse dynamics at the simulated pose and zero velocity isolates
      // gravity.
      auto *g = gravityState.get();
      mju_copy(g->qpos, d->qpos, m->nq);
      if (m->nmocap) {
        mju_copy(g->mocap_pos, d->mocap_pos, 3 * m->nmocap);
        mju_copy(g->mocap_quat, d->mocap_quat, 4 * m->nmocap);
      }
      mj_kinematics(m, g);
      mj_comPos(m, g);
      mj_comVel(m, g);
      mj_rne(m, g, 0, gravity.data());
      if (m->ngravcomp) {
        mj_passive(m, g);
        mju_subFrom(gravity.data(), g->qfrc_gravcomp, m->nv);
      }
    }
    for (int j = 0; j < int(signals.size()); ++j) {
      auto &s = signals[j];
      if (!input(s.kind))
        continue;
      s.command = value(cursor, j);
      if (linear && cursor + 1 < int(times.size())) {
        const double w = std::clamp(
            (t - times[cursor]) / (times[cursor + 1] - times[cursor]), 0., 1.);
        s.command = std::lerp(s.command, value(cursor + 1, j), w);
      }
    }
    for (auto &s : signals) {
      if (!input(s.kind) || s.kind == refvel)
        continue;
      double x = s.command;
      if (s.kind == applied) {
        d->qfrc_applied[s.id] = x;
        continue;
      }
      if (s.kind == servo) {
        const double speed =
            s.velocitySignal < 0 ? 0 : signals[s.velocitySignal].command;
        const double kp = m->actuator_gainprm[mjNGAIN * s.id];
        x += (gravity[s.dof] / m->actuator_gear[6 * s.id] -
              m->actuator_biasprm[mjNBIAS * s.id + 2] * speed) /
             kp;
      }
      if (m->actuator_ctrllimited[s.id] &&
          !(m->opt.disableflags & mjDSBL_CLAMPCTRL)) {
        const double bounded = std::clamp(x, m->actuator_ctrlrange[2 * s.id],
                                          m->actuator_ctrlrange[2 * s.id + 1]);
        if (integrating && bounded != x)
          ++s.clipped;
        x = bounded;
      }
      d->ctrl[s.id] = x;
    }
  }
  void observe(const mjData *d, int step, double total) {
    auto atStep = [&] {
      return next < int(times.size()) &&
             int(std::floor(times[next] / m->opt.timestep + .5)) <= step;
    };
    if (!atStep())
      return;
    contacts.clear();
    for (int c = 0; c < d->ncon; ++c) {
      const auto &hit = d->contact[c];
      if (hit.efc_address < 0)
        continue;
      double wrench[6];
      mj_contactForce(m, d, c, wrench);
      Contact point;
      point.a = std::min(hit.geom[0], hit.geom[1]);
      point.b = std::max(hit.geom[0], hit.geom[1]);
      point.force = wrench[0];
      std::copy_n(hit.pos, 3, point.point);
      contacts.push_back(point);
    }
    while (atStep()) {
      samples.write(reinterpret_cast<const char *>(&d->time), sizeof(double));
      for (int j = 0; j < int(signals.size()); ++j) {
        auto &s = signals[j];
        double y = 0;
        switch (s.kind) {
        case refvel:
          y = s.command;
          break;
        case servo:
        case control:
          y = d->ctrl[s.id];
          break;
        case applied:
          y = d->qfrc_applied[s.id];
          break;
        case position:
          y = d->qpos[s.id];
          break;
        case velocity:
          y = d->qvel[s.id];
          break;
        case effort:
          y = d->qfrc_actuator[s.id];
          break;
        case normal:
          y = total;
          break;
        case pair:
          for (const auto &c : contacts)
            if (matches(s, c))
              y += c.force;
          break;
        }
        const double e = std::abs(y - value(next, j));
        require(std::isfinite(e), "Nonfinite recorded comparison.");
        samples.write(reinterpret_cast<const char *>(&y), sizeof(y));
        if (!input(s.kind) && e > s.error) {
          s.error = e;
          s.peak = next;
          s.step = step;
          s.contact = Contact{};
          for (const auto &c : contacts)
            if (matches(s, c) && (s.contact.a < 0 || c.force > s.contact.force))
              s.contact = c;
          captureMechanismPose(m, d, s.pose);
        }
      }
      ++next;
    }
  }
  void finish() {
    require(next == int(times.size()), "Incomplete measurement comparison.");
    samples.close();
    std::ofstream peaks, poses;
    peaks.exceptions(std::ios::failbit | std::ios::badbit);
    poses.exceptions(std::ios::failbit | std::ios::badbit);
    peaks.open(path + ".peaks");
    poses.open(path + ".poses", std::ios::binary);
    peaks << std::setprecision(17);
    for (const auto &s : signals) {
      const auto &c = s.contact;
      peaks << s.peak << ' ' << s.step << ' ' << s.clipped << ' ' << c.a << ' '
            << c.b << ' ' << c.force;
      for (double x : c.point)
        peaks << ' ' << x;
      peaks << '\n';
      if (s.peak >= 0)
        writeMechanismPose(poses, s.pose);
    }
  }
};
} // namespace numi
