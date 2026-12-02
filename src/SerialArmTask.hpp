#pragma once
#include "metalrobo/MetalWorld.hpp"
#include <array>
#include <optional>
#include <simd/simd.h>

namespace metalrobo {
// A bounded host backend for fixed-base, contact-free MJCF effort tasks.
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
    std::array<Link, N> links{};
    simd_double3 gravityBias{};
    double limit[N][2]{};
    JointVector weights{};
    ArmState state{}, initial{};
    uint32_t episodeStep = 0;
    bool pendingReset = false;
    MRTaskEvidenceStateGPU evidence{};
    void dynamics(const double*, const double*, double mass[N][N], double*) const;
    JointVector referenceInverseWeights() const;
    MRStepStatusCode substep(ArmState&, const JointVector&, double dt) const;
};
} // namespace metalrobo
