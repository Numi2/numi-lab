#pragma once
#include <algorithm>
#include <cmath>
#include <mujoco/mujoco.h>
#include <vector>

extern "C" void mju_makeFrame(double *frame);
namespace numi {
// Rigid sphere/capsule scenes with one world plane and no self-collision.
// Near the plane, use the runtime's pair detector with its original material
// parameters. Learn those parameters once per pair from the full collision
// driver. Geometry, distance, frame and inclusion are recomputed every stage.
class PlaneBroadphase {
  mjModel emptyPass;
  int plane = -1;
  std::vector<mjContact> material;
  std::vector<bool> known;
  std::vector<int> objects;

public:
  explicit PlaneBroadphase(const mjModel *m) : emptyPass(*m) {
    emptyPass.opt.disableflags |= mjDSBL_CONTACT;
    if (m->ngeom > 256 || m->nexclude || m->flg_surfacevel || m->nflex ||
        m->npair || m->nplugin || mjcb_contactfilter ||
        m->opt.enableflags &
            (mjENBL_OVERRIDE | mjENBL_SLEEP | mjENBL_SPECULATIVE) ||
        m->vis.global.bvactive)
      return;
    auto paired = [&](int a, int b) {
      return (m->geom_contype[a] & m->geom_conaffinity[b]) ||
             (m->geom_contype[b] & m->geom_conaffinity[a]);
    };
    int ground = -1;
    for (int i = 0; i < m->ngeom; ++i) {
      if (!m->geom_contype[i] && !m->geom_conaffinity[i])
        continue;
      if (m->geom_type[i] == mjGEOM_PLANE && m->geom_bodyid[i] == 0) {
        if (ground >= 0)
          return;
        ground = i;
      } else {
        if (m->geom_type[i] != mjGEOM_SPHERE &&
            m->geom_type[i] != mjGEOM_CAPSULE)
          return;
        for (int j : objects)
          if (paired(i, j))
            return;
        objects.push_back(i);
      }
    }
    if (ground < 0 || objects.empty())
      return;
    objects.erase(std::remove_if(objects.begin(), objects.end(),
                                 [&](int j) { return !paired(ground, j); }),
                  objects.end());
    for (int g : objects) {
      if (m->body_weldid[m->geom_bodyid[g]] == 0 || m->geom_adhesion[g] ||
          m->geom_adhesion[ground])
        return;
    }
    material.resize(m->ngeom);
    known.resize(m->ngeom);
    plane = ground;
  }
  void collide(const mjModel *m, mjData *d) {
    if (plane >= 0 &&
        !(m->opt.disableflags & (mjDSBL_CONSTRAINT | mjDSBL_CONTACT))) {
      const double *p = d->geom_xpos + plane * 3;
      const double *rot = d->geom_xmat + plane * 9;
      const double nx = rot[2], ny = rot[5], nz = rot[8];
      // The disabled collision pass resets the contact arena using its owner
      // API.
      mj_collision(&emptyPass, d);
      for (int i : objects) {
        const double *center = d->geom_xpos + 3 * i;
        const double *axis = d->geom_xmat + 9 * i;
        const double x = center[0] - p[0], y = center[1] - p[1],
                     z = center[2] - p[2];
        const double h = nx * x + ny * y + nz * z;
        const double radius = m->geom_size[3 * i];
        const double half =
            m->geom_type[i] == mjGEOM_CAPSULE ? m->geom_size[3 * i + 1] : 0;
        const double extent =
            radius +
            half * std::abs(nx * axis[2] + ny * axis[5] + nz * axis[8]);
        const double guard = 1e-13 * (1 + std::abs(x) + std::abs(y) +
                                      std::abs(z) + radius + half);
        const double margin = m->geom_margin[plane] + m->geom_margin[i] +
                              m->geom_gap[plane] + m->geom_gap[i];
        if (h > extent + margin + guard)
          continue;
        if (!known[i]) {
          mj_collision(m, d);
          for (int j = 0; j < d->ncon; ++j) {
            const auto &c = d->contact[j];
            if (c.geom[0] != plane) {
              plane = -1;
              return;
            }
            material[c.geom[1]] = c;
            known[c.geom[1]] = true;
          }
          return;
        }
        // A sphere has one support point, a capsule at most two.
        mjPreContact points[2]{};
        const int count = mjCOLLISIONFUNC[mjGEOM_PLANE][m->geom_type[i]](
            m, d, points, plane, i, margin);
        for (int j = 0; j < count; ++j) {
          auto &contact = material[i];
          contact.dist = points[j].dist;
          contact.exclude = contact.dist >= contact.includemargin;
          mju_copy3(contact.pos, points[j].pos);
          mju_copy3(contact.frame, points[j].normal);
          mju_copy3(contact.frame + 3, points[j].tangent);
          mju_makeFrame(contact.frame);
          if (mj_addContact(m, d, &contact)) {
            mj_collision(m, d);
            return;
          }
        }
      }
      return;
    }
    mj_collision(m, d);
  }
};
} // namespace numi
