#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace numi {
// Display-only stream. Model-space vertices are already scaled and centered by
// the compiler. The pose stream supplies the corresponding world transforms.
inline void writePreviewMeshes(const char *path, const mjModel *model) {
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  auto word = [&](uint32_t x) {
    out.write(reinterpret_cast<const char *>(&x), 4);
  };
  std::vector<int> slot(model->nmesh, -1), used;
  for (int g = 0; g < model->ngeom; ++g) {
    if (model->geom_type[g] != mjGEOM_MESH)
      continue;
    const int id = model->geom_dataid[g];
    if (id < 0 || id >= model->nmesh)
      throw std::runtime_error("Invalid compiled mesh.");
    if (slot[id] < 0) {
      slot[id] = used.size();
      used.push_back(id);
    }
  }
  out.write("NMP1", 4);
  word(model->ngeom);
  word(used.size());
  for (int g = 0; g < model->ngeom; ++g) {
    word(model->geom_type[g] == mjGEOM_MESH ? slot[model->geom_dataid[g]]
                                            : UINT32_MAX);
    word(model->geom_group[g]);
    const float *rgba = model->geom_rgba + 4 * g;
    const int material = model->geom_matid[g];
    if (material >= 0 && rgba[0] == .5f && rgba[1] == .5f && rgba[2] == .5f &&
        rgba[3] == 1)
      rgba = model->mat_rgba + 4 * material;
    out.write(reinterpret_cast<const char *>(rgba), 4 * sizeof(float));
  }
  uint64_t bytes = 12 + uint64_t(model->ngeom) * 24;
  constexpr uint64_t limit = 128ull << 20;
  for (int id : used) {
    const int faces = model->mesh_facenum[id];
    const uint64_t indexCount = uint64_t(faces) * 3;
    bytes += 8 + indexCount * sizeof(uint32_t);
    if (bytes > limit)
      throw std::runtime_error("Mesh preview exceeds 128 MiB.");
    // Split a vertex only where the source mesh assigns a different normal.
    std::unordered_map<uint64_t, uint32_t> lookup;
    std::vector<std::array<float, 6>> vertices;
    std::vector<uint32_t> indices;
    indices.reserve(indexCount);
    for (uint64_t i = 0; i < indexCount; ++i) {
      const auto corner = 3ull * model->mesh_faceadr[id] + i;
      const int v = model->mesh_face[corner],
                n = model->mesh_facenormal[corner];
      if (v < 0 || v >= model->mesh_vertnum[id] || n < 0 ||
          n >= model->mesh_normalnum[id])
        throw std::runtime_error("Invalid compiled mesh corner.");
      const uint64_t key = (uint64_t(v) << 32) | uint32_t(n);
      auto [entry, inserted] = lookup.try_emplace(key, vertices.size());
      if (inserted) {
        bytes += 6 * sizeof(float);
        if (bytes > limit)
          throw std::runtime_error("Mesh preview exceeds 128 MiB.");
        const float *p = model->mesh_vert + 3 * (model->mesh_vertadr[id] + v);
        const float *norm =
            model->mesh_normal + 3 * (model->mesh_normaladr[id] + n);
        vertices.push_back({p[0], p[1], p[2], norm[0], norm[1], norm[2]});
      }
      indices.push_back(entry->second);
    }
    word(vertices.size());
    word(indices.size());
    out.write(reinterpret_cast<const char *>(vertices.data()),
              vertices.size() * 6 * sizeof(float));
    out.write(reinterpret_cast<const char *>(indices.data()),
              indices.size() * sizeof(uint32_t));
  }
}
} // namespace numi
