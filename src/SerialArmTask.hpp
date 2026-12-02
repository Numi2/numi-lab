#pragma once
#include "metalrobo/MetalWorld.hpp"
#include <array>
#include <optional>
#include <simd/simd.h>

namespace metalrobo {
// A bounded host backend for fixed-base six-hinge MJCF tasks.
class SerialArmTask {
  public:
    static std::optional<SerialArmTask> compile(const CompiledWorld&, const MetalWorldStepConfig&,
                                                std::span<const MRBodyStateGPU> scene);
    MetalWorldDiagnostics advance(const MetalWorldBatch&, const MetalWorldStepConfig&,
                                  std::span<const MRBodyStateGPU> scene, MetalWorldResult&);
    uint64_t fingerprint() const;

  private:
    static constexpr int N = 6;
    using JointVector = std::array<double, N>;
    struct ArmState {
        JointVector q{}, v{};
    };
    struct Link {
        double mass;
        simd_double3 offset, com, axis;
        simd_double3x3 frame, inertia;
    };
    struct Geometry {
        MRShapeGPU shape{};
        int link = -1;
        simd_double3 center{}, axis{}, radial{};
    };
    struct Pair {
        unsigned a, b;
        double friction, weight, time;
    };
    struct Kinematics {
        simd_double3 origin[N], axis[N];
        simd_double3x3 orientation[N];
    };
    static constexpr int maxShapes = 16;
    std::array<Geometry, maxShapes> geometry{};
    std::vector<Pair> pairs;
    unsigned shapeCount = 0;
    std::array<Link, N> links{};
    JointVector neutral{}, stiffness{}, damping{}, armature{}, effortLimit{};
    bool positionDrive = false;
    simd_double3 baseOrigin{};
    simd_double3x3 baseOrientation = matrix_identity_double3x3;
    struct Sample {
        JointVector effort{};
        std::vector<MRContactConstraintGPU> contacts;
    };
    MRStepStatusCode contactStep(ArmState&, const JointVector&, double dt, Sample*,
                                 unsigned long long&) const;
    simd_double3 gravityBias{};
    double limit[N][2]{};
    JointVector weights{};
    ArmState state{}, initial{};
    uint32_t episodeStep = 0;
    bool pendingReset = false;
    MRTaskEvidenceStateGPU evidence{};
    void dynamics(const double*, const double*, double mass[N][N], double*, Kinematics* = nullptr) const;
    static simd_double3 xyz(mr_float4);
    static JointVector solve(double mass[][N], JointVector rhs);
    JointVector referenceInverseWeights() const;
    MRStepStatusCode substep(ArmState&, const JointVector&, double dt) const;
};
} // namespace metalrobo
