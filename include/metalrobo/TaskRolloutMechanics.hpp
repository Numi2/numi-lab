#pragma once
#include "metalrobo/c_api.h"
#include "metalrobo/MetalWorld.hpp"
namespace metalrobo {
// Borrowed program and context must outlive the rollout and all its GPU work.
// Bind only before the first advance to preserve replay identity.
MR_API bool bindTaskMechanics(MRTaskRolloutHandle *rollout, MetalWorldDeviceMechanicsProgram program);
MR_API uint32_t taskBodyIndex(const MRTaskRolloutHandle *rollout, const char *name);
} // namespace metalrobo
