#pragma once
#include "metalrobo/c_api.h"
#include "metalrobo/MetalWorld.hpp"
namespace metalrobo {
struct TaskPack;
// Use an authored task in memory while loading the other world assets from the manifest.
MR_API MRTaskRolloutHandle* createWorldTaskRollout(const MRRunManifestC& manifest, const TaskPack& task);
// Preparing programs and the authored initial state does not integrate the world.
MR_API MetalWorldDiagnostics prepareTaskMechanicsState(MRTaskRolloutHandle *rollout);
MR_API MetalWorldDiagnostics prepareFirstTaskControl(MRTaskRolloutHandle *rollout, std::uint64_t revision);
MR_API MetalWorldDiagnostics prepareTaskPrograms(MRTaskRolloutHandle *rollout);
// Borrowed callbacks must outlive the rollout. Bind before preparing resident state.
MR_API bool bindTaskMechanics(MRTaskRolloutHandle *rollout, MetalWorldDeviceMechanicsProgram program);
MR_API uint32_t taskBodyIndex(const MRTaskRolloutHandle *rollout, const char *name);
} // namespace metalrobo
