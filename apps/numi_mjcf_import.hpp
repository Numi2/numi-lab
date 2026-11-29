#pragma once

#include <libxml/tree.h>

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace numi {

struct MJCFMotor {
    std::string name;
    std::string joint;
    double effortLimit;
};

struct MJCFMesh {
    xmlNode* element;
    std::filesystem::path path;
};

struct MJCFImport {
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> urdf{nullptr, xmlFreeDoc};
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> model{nullptr, xmlFreeDoc};
    std::vector<MJCFMesh> meshes;
    bool expandedIncludes = false;
    std::optional<std::array<double, 7>> floatingPose;
    std::vector<MJCFMotor> motors;
    float gravity = 9.81f;
    unsigned physicsSubsteps = 10;
    bool ground = false;
};

MJCFImport importMJCF(const std::filesystem::path& path);

} // namespace numi
