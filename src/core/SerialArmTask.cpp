#include "SerialArmTask.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace metalrobo {
using V3 = simd_double3;
using M3 = simd_double3x3;
static M3 operator*(M3 a, double s) { return M3{a.columns[0] * s, a.columns[1] * s, a.columns[2] * s}; }
static M3 operator+(M3 a, M3 b) { return simd_add(a, b); }
static M3 operator-(M3 a, M3 b) { return simd_sub(a, b); }
static M3 outer(V3 a, V3 b) { return M3{a * b.x, a * b.y, a * b.z}; }
static M3 unit() { return matrix_identity_double3x3; }
static M3 skew(V3 v) { return M3{V3{0, v.z, -v.y}, V3{-v.z, 0, v.x}, V3{v.y, -v.x, 0}}; }
static M3 transport(V3 r, V3 h) { return unit() * (2 * simd_dot(r, h)) - outer(r, h) - outer(h, r); }
void SerialArmTask::dynamics(const double* q, const double* v, double mass[N][N], double* bias,
                             Kinematics* pose) const {
    M3 orientation = baseOrientation, composite[N];
    V3 w{}, alpha{}, originAcceleration = gravityBias, position = baseOrigin;
    V3 axis[N], origin[N], offset[N], force[N], moment[N], firstMoment[N];
    double subtreeMass[N];
    for (int i = 0; i < N; ++i) {
        const Link& l = links[i];
        offset[i] = simd_mul(orientation, l.offset);
        originAcceleration += simd_cross(alpha, offset[i]) + simd_cross(w, simd_cross(w, offset[i]));
        position += offset[i];
        origin[i] = position;
        const M3 parentJoint = simd_mul(orientation, l.frame);
        axis[i] = simd_mul(parentJoint, l.axis);
        const double c = std::cos(q[i]), s = std::sin(q[i]);
        const M3 rotation = unit() * c + outer(l.axis, l.axis) * (1 - c) + skew(l.axis) * s;
        orientation = simd_mul(parentJoint, rotation);
        if (pose) {
            pose->axis[i] = axis[i];
            pose->origin[i] = origin[i];
            pose->orientation[i] = orientation;
        }
        const V3 jointOmega = axis[i] * v[i];
        alpha += simd_cross(w, jointOmega);
        w += jointOmega;
        const V3 com = simd_mul(orientation, l.com);
        const M3 inertia = simd_mul(simd_mul(orientation, l.inertia), simd_transpose(orientation));
        force[i] = l.mass * (originAcceleration + simd_cross(alpha, com) + simd_cross(w, simd_cross(w, com)));
        moment[i] =
            simd_mul(inertia, alpha) + simd_cross(w, simd_mul(inertia, w)) + simd_cross(com, force[i]);
        firstMoment[i] = l.mass * com;
        subtreeMass[i] = l.mass;
        composite[i] = inertia + unit() * simd_dot(com, firstMoment[i]) - outer(com, firstMoment[i]);
    }
    for (int i = N - 1; i >= 0; --i) {
        const V3 linear = simd_cross(axis[i], firstMoment[i]);
        const V3 angular = simd_mul(composite[i], axis[i]);
        for (int j = 0; j <= i; ++j)
            mass[i][j] = simd_dot(axis[j], angular + simd_cross(origin[i] - origin[j], linear));
        mass[i][i] += armature[i];
        bias[i] = simd_dot(axis[i], moment[i]);
        if (i > 0) {
            const V3 r = offset[i], h = firstMoment[i] + 0.5 * subtreeMass[i] * r;
            composite[i - 1] = composite[i - 1] + composite[i] + transport(r, h);
            firstMoment[i - 1] += firstMoment[i] + subtreeMass[i] * r;
            subtreeMass[i - 1] += subtreeMass[i];
            moment[i - 1] += moment[i] + simd_cross(r, force[i]);
            force[i - 1] += force[i];
        }
    }
}

// LDL^T substitution for a six-axis positive-definite inertia matrix.
SerialArmTask::JointVector SerialArmTask::solve(double m[][N], JointVector rhs) {
    JointVector diagonalInverse;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < i; ++j) {
            double a = m[i][j];
            for (int k = 0; k < j; ++k)
                a -= m[i][k] * m[j][k] * m[k][k];
            m[i][j] = a * diagonalInverse[j];
            m[i][i] -= a * m[i][j];
            rhs[i] -= m[i][j] * rhs[j];
        }
        diagonalInverse[i] = 1.0 / m[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        rhs[i] *= diagonalInverse[i];
        for (int j = i + 1; j < N; ++j)
            rhs[i] -= m[j][i] * rhs[j];
    }
    return rhs;
}

SerialArmTask::JointVector SerialArmTask::referenceInverseWeights() const {
    double mass[N][N]{}, bias[N];
    dynamics(initial.q.data(), initial.v.data(), mass, bias);
    JointVector weights;
    for (int i = 0; i < N; ++i) {
        double work[N][N];
        std::memcpy(work, mass, sizeof(work));
        JointVector unit{};
        unit[i] = 1;
        weights[i] = solve(work, unit)[i];
    }
    return weights;
}

MRStepStatusCode SerialArmTask::substep(ArmState& state, const JointVector& torque, double dt) const {
    double mass[N][N]{};
    JointVector bias, rhs, reference{}, inverseR{}, acceleration{};
    dynamics(state.q.data(), state.v.data(), mass, bias.data());
    unsigned eligible = 0;
    for (int i = 0; i < N; ++i) {
        rhs[i] = torque[i] - bias[i];
        const double bound = std::clamp(state.q[i], limit[i][0], limit[i][1]);
        const double displacement = state.q[i] - bound;
        if (displacement == 0)
            continue;
        eligible |= 1u << i;
        // Default MJCF solimp and solref for scalar limits. The MJCF importer
        // rejects custom limit parameters before cooking this task.
        const double x = std::min(1.0, std::abs(displacement) / 0.001);
        const double smooth = x < 0.5 ? 2 * x * x : 1 - 2 * (1 - x) * (1 - x);
        const double impedance = 0.9 + 0.05 * smooth;
        inverseR[i] = impedance / ((1 - impedance) * weights[i]);
        reference[i] =
            -2.0 / (0.95 * 0.02) * state.v[i] - impedance / (0.95 * 0.95 * 0.02 * 0.02) * displacement;
    }
    if (!eligible)
        acceleration = solve(mass, rhs);
    else {
        // Each active unilateral row adds one diagonal stiffness to the
        // primal system. Release a row when its implied force pulls outward.
        unsigned active = eligible;
        for (unsigned iteration = 0;; ++iteration) {
            double work[N][N];
            std::memcpy(work, mass, sizeof(work));
            JointVector adjusted = rhs;
            for (int i = 0; i < N; ++i)
                if (active & (1u << i)) {
                    work[i][i] += inverseR[i];
                    adjusted[i] += inverseR[i] * reference[i];
                }
            acceleration = solve(work, adjusted);
            unsigned next = 0;
            for (int i = 0; i < N; ++i)
                if (eligible & (1u << i)) {
                    const double sign = state.q[i] < limit[i][0] ? 1 : -1;
                    if (sign * (reference[i] - acceleration[i]) > 0)
                        next |= 1u << i;
                }
            if (next == active)
                break;
            if (iteration >= 12)
                return MR_STEP_DID_NOT_CONVERGE;
            active = next;
        }
    }
    for (int i = 0; i < N; ++i) {
        state.v[i] += dt * acceleration[i];
        state.q[i] += dt * state.v[i];
        if (!std::isfinite(state.q[i]) || std::abs(state.v[i]) > std::numeric_limits<float>::max() ||
            std::abs(state.q[i]) > std::numeric_limits<float>::max())
            return MR_STEP_NONFINITE_RESULT;
    }
    return MR_STEP_SUCCESS;
}

V3 SerialArmTask::xyz(mr_float4 v) { return V3{v.x, v.y, v.z}; }
static M3 rotation(mr_float4 q) {
    return simd_matrix3x3(
        simd_normalize(simd_quaternion(double(q.x), double(q.y), double(q.z), double(q.w))));
}

std::optional<SerialArmTask> SerialArmTask::compile(const CompiledWorld& world,
                                                    const MetalWorldStepConfig& config,
                                                    std::span<const MRBodyStateGPU> scene) {
    const auto& m = world.model();
    const auto& task = config.taskProgram;
    if (!task.valid())
        return {};
    const auto& h = task.header();
    if (m.articulations.size() != 1 || m.articulations.front().rootType != MR_ROOT_FIXED || world.nv() != N ||
        world.nq() != N || m.dofs.size() != N || world.rodCount() != 0 ||
        !m.constraintProgram.blocks.empty() || !m.actuatorProfiles.empty() ||
        config.deviceObservationProgram.valid() || config.multicopterProgram.valid() ||
        config.deviceMechanicsProgram.valid() || config.policyProgram.valid() ||
        config.ccdMode != MetalWorldCCDMode::disabled ||
        config.solverMode != MetalWorldSolverMode::temporalCone ||
        !std::ranges::all_of(scene, [](const auto& b) { return b.flagsAndIndices[0] == MR_MOTION_STATIC; }) ||
        h.schedule.w != (MR_TASK_PROGRAM_FIXED_ROOT | MR_TASK_PROGRAM_CRITIC_INCLUDES_CLEAN_HISTORY) ||
        h.schedule.y != 0 || h.schedule.z != 1 || h.schedule.x == 0 || h.counts2.z != 0 || h.counts2.w != 0 ||
        h.actuatorTerms.y != 0 || (h.actuatorTerms.w != 0 && h.actuatorTerms.w != N) ||
        !task.rewardOperators().empty() || !task.terminationOperators().empty() ||
        !task.randomizationOperators().empty() || !task.contactGroups().empty() || h.counts3.w != 0 ||
        h.visualLayout.x != 0 || h.projectile.y != 0 || !task.impactEvents().empty() ||
        !task.motionBodies().empty() || h.interaction.x != 0 || h.layout.y != 1 || h.articulation.w != 1 ||
        h.dynamics.x != 0 || simd_length(xyz(h.commandLower)) != 0 || simd_length(xyz(h.commandUpper)) != 0 ||
        task.actionBindings().size() != N || task.actorOperators().size() != N ||
        task.criticOperators().size() != N || config.timestepSeconds / config.physicsSubsteps > 0.01f)
        return {};
    std::array<mr_float4, 3> commandRanges;
    std::memcpy(commandRanges.data(), task.arena().data() + h.offsets3.y, sizeof(commandRanges));
    for (auto v : commandRanges)
        if (simd_length(xyz(v)) != 0)
            return {};
    const auto supportedObservation = [](const auto& op) {
        return op.source.x == MR_TASK_OBSERVE_JOINT_VELOCITY && op.source.y < N && op.transform.z == 0 &&
               op.auxiliary.x == MR_INVALID_INDEX;
    };
    if (!std::ranges::all_of(task.actorOperators(), supportedObservation) ||
        !std::ranges::all_of(task.criticOperators(), supportedObservation))
        return {};
    SerialArmTask arm;
    // The velocity observation operator indexes the compiled action table.
    arm.positionDrive = task.actionBindings().front().actuator.x == MR_TASK_ACTUATOR_JOINT_POSITION;
    if (!arm.positionDrive && world.eligiblePairCount() != 0)
        return {};
    unsigned seen = 0;
    for (const auto& binding : task.actionBindings()) {
        const auto idx = binding.indices;
        if (binding.actuator.x !=
                (arm.positionDrive ? MR_TASK_ACTUATOR_JOINT_POSITION : MR_TASK_ACTUATOR_JOINT_EFFORT) ||
            idx.x >= N || idx.w >= N ||
            idx.x != static_cast<unsigned>(&binding - task.actionBindings().data()) || idx.w != idx.z ||
            idx.w != idx.y || binding.parameters.w != 0 || (seen & (1u << idx.w)))
            return {};
        seen |= 1u << idx.w;
    }
    // Fixed joints upstream of the first hinge can only rotate the gravity frame.
    M3 baseFrame = unit();
    unsigned parent = m.articulations.front().rootBody;
    V3 parentCom{};
    int index = 0;
    std::vector<int> bodyLink(m.bodies.size(), -1);
    for (const auto& j : m.joints) {
        if (j.parentBody != parent)
            return {};
        const auto& body = m.bodies[j.childBody];
        if (j.childRotation.x != 0 || j.childRotation.y != 0 || j.childRotation.z != 0 ||
            j.childRotation.w != 1 || body.dampingAndSpeedLimits.x != 0 || body.dampingAndSpeedLimits.y != 0)
            return {};
        if (j.jointType == MR_JOINT_FIXED && index == 0) {
            arm.baseOrigin += simd_mul(baseFrame, parentCom + xyz(j.parentAnchor));
            baseFrame = simd_mul(baseFrame, rotation(j.parentRotation));
        } else {
            if (j.jointType != MR_JOINT_REVOLUTE || index >= N || j.nv != 1 || j.vOffset != unsigned(index) ||
                j.qOffset != unsigned(index))
                return {};
            const auto& dof = m.dofs[index];
            const unsigned required =
                MR_DOF_FLAG_ACTUATED | MR_DOF_FLAG_EFFORT_LIMIT | MR_DOF_FLAG_POSITION_LIMIT;
            const unsigned drive = arm.positionDrive ? MR_DOF_FLAG_DRIVE | MR_DOF_FLAG_AFFINE_SERVO : 0;
            if (dof.flags != (required | drive) || dof.drive.w != 0 || !(body.massAndInverseMass.x > 0) ||
                (!arm.positionDrive && (dof.drive.x != 0 || dof.drive.y != 0 || dof.drive.z != 0)))
                return {};
            arm.stiffness[index] = dof.drive.x;
            arm.damping[index] = dof.drive.y;
            arm.armature[index] = dof.drive.z;
            arm.effortLimit[index] = dof.limits.w;
            bodyLink[j.childBody] = index;
            arm.links[index] = {
                body.massAndInverseMass.x,
                parentCom + xyz(j.parentAnchor),
                -xyz(j.childAnchor),
                simd_normalize(xyz(j.axis0)),
                rotation(j.parentRotation),
                simd_transpose(M3{xyz(body.inertiaRow0), xyz(body.inertiaRow1), xyz(body.inertiaRow2)})};
            arm.limit[index][0] = dof.limits.x;
            arm.limit[index][1] = dof.limits.y;
            arm.initial.q[index] = m.defaultQ[index];
            arm.initial.v[index] = m.defaultV[index];
            ++index;
        }
        parent = j.childBody;
        parentCom = -xyz(j.childAnchor);
    }
    if (index != N)
        return {};
    if (arm.positionDrive) {
        arm.baseOrientation = baseFrame;
        arm.gravityBias = -xyz(m.world.gravityAndTimestep);
        if (m.shapes.size() > maxShapes)
            return {};
        arm.shapeCount = m.shapes.size();
        for (unsigned i = 0; i < arm.shapeCount; ++i) {
            auto& g = arm.geometry[i];
            g.shape = m.shapes[i];
            g.link = bodyLink.at(g.shape.bodyIndex);
            auto frame = rotation(g.shape.localRotation);
            g.center = xyz(g.shape.localPosition);
            if (g.link < 0) {
                const auto indices = world.sceneBodyIndices();
                const auto found = std::ranges::find(indices, g.shape.bodyIndex);
                if (found == indices.end() || g.shape.shapeType != MR_SHAPE_PLANE)
                    return {};
                const auto& body = scene[found - indices.begin()];
                auto orientation = rotation(body.orientation);
                g.center = xyz(body.position) + simd_mul(orientation, g.center);
                frame = simd_mul(orientation, frame);
            } else {
                if (g.shape.shapeType != MR_SHAPE_CAPSULE && g.shape.shapeType != MR_SHAPE_CYLINDER)
                    return {};
                g.center += arm.links[g.link].com;
            }
            g.axis = frame.columns[1];
            g.radial = frame.columns[0];
        }
        for (const auto& pair : world.eligiblePairs()) {
            unsigned a = pair.colliderA, b = pair.colliderB;
            if (arm.geometry[b].link < 0)
                std::swap(a, b);
            if (arm.geometry[a].shape.shapeType == MR_SHAPE_CYLINDER &&
                arm.geometry[b].shape.shapeType == MR_SHAPE_CYLINDER) return {};
            const auto& ma = m.materials[arm.geometry[a].shape.materialIndex];
            const auto& mb = m.materials[arm.geometry[b].shape.materialIndex];
            const double mu = std::max(ma.friction.x, mb.friction.x);
            if (!(ma.geometry.w > 0 && mb.geometry.w > 0 && mu > 0) || ma.geometry.x != 0 ||
                mb.geometry.x != 0 || ma.geometry.z + mb.geometry.z < 0 || arm.geometry[b].link < 0)
                return {};
            arm.pairs.push_back(
                {a, b, mu, ma.geometry.z + mb.geometry.z, 0.5 * (ma.geometry.w + mb.geometry.w)});
        }
    } else {
        arm.baseOrigin = {};
        arm.gravityBias = simd_mul(simd_transpose(baseFrame), -xyz(m.world.gravityAndTimestep));
    }
    arm.neutral = arm.initial.q;
    arm.weights = arm.referenceInverseWeights();
    if (h.actuatorTerms.w == N) {
        if (!arm.positionDrive)
            return {};
        float q[N];
        std::memcpy(q, task.arena().data() + h.actuatorTerms.z, sizeof(q));
        for (const auto& a : task.actionBindings())
            arm.initial.q[a.indices.z] = q[a.indices.x];
    }
    arm.state = arm.initial;
    for (double w : arm.weights)
        if (!std::isfinite(w) || !(w > 0))
            return {};
    return arm;
}

MetalWorldDiagnostics SerialArmTask::advance(const MetalWorldBatch& batch, const MetalWorldStepConfig& config,
                                             std::span<const MRBodyStateGPU> scene, MetalWorldResult& out) {
    const auto start = std::chrono::steady_clock::now();
    MetalWorldDiagnostics result;
    result.deviceName = "Apple silicon CPU";
    const auto& task = config.taskProgram;
    const auto bindings = task.actionBindings();
    const auto episodeLimit = task.header().schedule.x;
    const double dt = double(config.timestepSeconds) / config.physicsSubsteps;
    out.actorObservations.resize(batch.controlStepCount * N);
    out.criticObservations.resize(batch.controlStepCount * 2 * N);
    out.transitions.resize(batch.controlStepCount);
    out.statuses.resize(batch.controlStepCount);
    out.contactStatuses.resize(batch.controlStepCount);
    unsigned long long previousActive = 0;
    Sample sample;
    for (size_t control = 0; control < batch.controlStepCount; ++control) {
        if (pendingReset || batch.resetMasks[control]) {
            state = initial;
            previousActive = 0;
            episodeStep = 0;
            pendingReset = false;
        }
        JointVector torque{};
        MRStepStatusCode status = MR_STEP_SUCCESS;
        for (const auto& a : bindings) {
            const float raw = batch.actions[control * N + a.indices.x];
            if (!std::isfinite(raw))
                status = MR_STEP_NONFINITE_INPUT;
            torque[a.indices.w] =
                std::clamp((positionDrive ? float(neutral[a.indices.z]) : 0.f) + a.parameters.x * raw,
                           a.parameters.y, a.parameters.z);
        }
        for (int i = 0; i < N; ++i) {
            const auto read = [&](const MRTaskObservationOperatorGPU& op) {
                const auto v = state.v[bindings[op.source.y].indices.w];
                return op.transform.x * static_cast<float>(v) + op.transform.y;
            };
            const float actor = read(task.actorOperators()[i]);
            out.actorObservations[control * N + i] = actor;
            out.criticObservations[control * 2 * N + i] = actor;
            out.criticObservations[control * 2 * N + N + i] = read(task.criticOperators()[i]);
        }
        auto trial = state;
        for (unsigned step = 0; status == MR_STEP_SUCCESS && step < config.physicsSubsteps; ++step)
            if (positionDrive) {
                const bool last = step + 1 == config.physicsSubsteps;
                status = contactStep(trial, torque, dt, last ? &sample : nullptr, previousActive);
            } else {
                status = substep(trial, torque, dt);
            }
        const bool valid = status == MR_STEP_SUCCESS;
        if (valid) {
            state = trial;
            out.contactStatuses[control].activeContacts = sample.contacts.size();
            if (control + 1 == batch.controlStepCount) {
                if (config.captureContactEvidence)
                    out.contactEvidence.contacts = sample.contacts;
                if (config.publishCompactDriveEffort) {
                    const auto& measured = positionDrive ? sample.effort : torque;
                    out.finalCompactDriveEffort.assign(measured.begin(), measured.end());
                }
            }
            ++result.successfulStepCount;
        } else {
            ++result.failedStepCount;
            out.statuses[control].code = status;
            out.contactStatuses[control].code = status;
            if (result.firstFailingEnvironment == MR_INVALID_INDEX) {
                result.firstFailingEnvironment = 0;
                result.firstFailingControlStep = control;
                result.firstGPUStatusCode = status;
            }
        }
        auto& tr = out.transitions[control];
        const bool timeout = ++episodeStep >= episodeLimit;
        pendingReset = !valid || timeout;
        tr.rewardAndState.y = 1;
        tr.policyRevision = batch.policyRevision;
        tr.termination = {pendingReset, timeout, !valid,
                          !valid    ? MR_TASK_TERMINATION_PHYSICS_ERROR
                          : timeout ? MR_TASK_TERMINATION_TIMEOUT
                                    : MR_TASK_TERMINATION_CONTINUING};
        tr.episodeTrackingScore = timeout && valid ? 1 : 0;
        if (timeout && valid) {
            ++evidence.completedEpisodeCount;
            ++evidence.timeoutEpisodeCount;
        }
        if (++evidence.controlSteps % episodeLimit == 0) {
            evidence.lastCompletedEpisodeCount = evidence.completedEpisodeCount;
            evidence.lastWindow.w = evidence.completedEpisodeCount ? 1000000u : 0u;
            evidence.completedEpisodeCount = evidence.timeoutEpisodeCount = 0;
            ++evidence.evidenceWindows;
        }
    }
    if (config.publishFinalState || config.inspectionProgram.valid()) {
        out.finalQ.assign(state.q.begin(), state.q.end());
        out.finalV.assign(state.v.begin(), state.v.end());
        out.finalSceneBodies.assign(scene.begin(), scene.end());
    }
    out.evidenceState = evidence;
    result.published = true;
    result.submissionElapsedMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}
uint64_t SerialArmTask::fingerprint() const {
    uint64_t hash = 14695981039346656037ull;
    const auto add = [&](const auto& value) {
        for (auto byte : std::as_bytes(std::span{&value, 1u}))
            hash = (hash ^ std::to_integer<unsigned>(byte)) * 1099511628211ull;
    };
    add(state.q);
    add(state.v);
    add(episodeStep);
    add(pendingReset);
    add(evidence);
    return hash;
}
} // namespace metalrobo
