#pragma once

#include <libxml/tree.h>
#include "metalrobo/EngineModel.hpp"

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
    double commandLimit = 0;
    double stiffness = 0;
    double damping = 0;
    double initialPosition = 0;
    double initialCommand = 0;
};

struct MJCFMesh {
    xmlNode* element;
    std::filesystem::path path;
};

struct MJCFImport {
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> urdf{nullptr, xmlFreeDoc};
    std::unique_ptr<xmlDoc, decltype(&xmlFreeDoc)> model{nullptr, xmlFreeDoc};
    std::vector<MJCFMesh> meshes;
    std::optional<metalrobo::EngineModel> mechanics;
    std::vector<std::filesystem::path> authoredXML;
    bool expandedIncludes = false;
    std::optional<std::array<double, 7>> floatingPose;
    std::vector<MJCFMotor> motors;
    float gravity = 9.81f;
    unsigned physicsSubsteps = 10;
    bool ground = false;
    MRMaterialGPU floorMaterial{};
};

MJCFImport importMJCF(const std::filesystem::path& path);

} // namespace numi
