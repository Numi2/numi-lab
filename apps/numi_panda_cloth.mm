#include <future>
#import <CommonCrypto/CommonDigest.h>
#include <sstream>
#include <sys/resource.h>
#include "NumiTowelTrajectory.hpp"
#include "ClothCapture.hpp"
#include "metalrobo/TaskRolloutMechanics.hpp"
#include "metalrobo/LearningPacks.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
namespace fs = std::filesystem;
using namespace nc;
using namespace metalrobo;
using Pass = MetalWorldDeviceMechanicsPass;
struct Binding {
    uint32_t left, right, substep, control;
    float friction, kn, radius, padding;
};
static Buffer buf(void *p) { return (__bridge id<MTLBuffer>)p; }
struct Towel {
    Buffer initialContacts = nil;
    Device &adapter;
    ClothSolver &cloth;
    Binding binding;
    Buffer previous, backup, actual, failure, details, injectedStatus,initialPose,initialPads;
    struct Sample {
        Buffer x, receipt, gradient, reactions, pads, q, pose, repair;
    };
    std::vector<Sample> samples;
    unsigned armLinks;
    bool numerical = false, forceReject = false,needsInitialPose=true;
    Towel(Device &adapter, ClothSolver &cloth, Binding bindings, unsigned substeps)
        : adapter(adapter), cloth(cloth), binding(bindings), armLinks(std::max(bindings.left, bindings.right) + 1) {
        const uint32_t injected = 512;
        injectedStatus = adapter.allocate(sizeof(injected), &injected);
        details = adapter.allocate(32);
        failure = adapter.allocate(8);
        for (unsigned i = 0; i < substeps; ++i)
            samples.push_back({adapter.allocate(cloth.positions.length), adapter.allocate(cloth.receipt.length),
                               adapter.allocate(cloth.residual().length), adapter.allocate(cloth.reactions.length),
                               adapter.allocate(2 * sizeof(nccloth::PadMotion)), adapter.allocate(9 * 4),
                               adapter.allocate(armLinks * 32), adapter.allocate(4)});
        initialPose=adapter.allocate(armLinks*32);initialPads=adapter.allocate(cloth.pads.length);
        previous = adapter.allocate(32);
        backup = adapter.allocate(32);
        actual = adapter.allocate(2 * sizeof(nccloth::PadMotion));
    }
    void encode(const Pass &p, unsigned phase) {
        auto cmd = (__bridge id<MTLCommandBuffer>)p.commandBuffer;
        binding.control = p.controlStep;
        binding.substep = p.physicsSubstep;
        if (phase == 0) {
            if (p.physicsSubstep == 0) {
                cloth.beginTick(cmd, buf(p.resetMasks), p.controlStep);
                auto cp = [cmd blitCommandEncoder];
                [cp copyFromBuffer:previous sourceOffset:0 toBuffer:backup destinationOffset:0 size:32];
                [cp endEncoding];
            }
            adapter.encode(cmd, "towel_predict_pads", 2,
                           {buf(p.bodyPoses), previous, cloth.pads, buf(p.resetMasks)}, &binding, sizeof(binding));
            if(needsInitialPose){
                auto b=[cmd blitCommandEncoder];
                [b copyFromBuffer:buf(p.bodyPoses) sourceOffset:0 toBuffer:initialPose destinationOffset:0 size:initialPose.length];
                [b copyFromBuffer:cloth.pads sourceOffset:0 toBuffer:initialPads destinationOffset:0 size:initialPads.length];
                [b endEncoding];needsInitialPose=false;
            }
            cloth.prepare(cmd, numerical, .0005f, .03f, initialContacts);
            initialContacts = nil;
            adapter.encode(cmd, "towel_apply_wrenches", 2,
                           {cloth.reactions, cloth.status(), buf(p.bodyWrenches), buf(p.environmentStatuses)},
                           &binding, sizeof(binding));
        } else if (phase == 1) {
            adapter.encode(cmd, "towel_actual_pads", 2, {buf(p.bodyPoses), cloth.pads, actual}, &binding,
                           sizeof(binding));
            cloth.validatePads(cmd, actual);
            auto copy = [cmd blitCommandEncoder];
            auto pose = samples[p.physicsSubstep].pose;
            [copy copyFromBuffer:buf(p.bodyPoses)
                     sourceOffset:0
                         toBuffer:pose
                destinationOffset:0
                             size:pose.length];
            [copy endEncoding];
            if (forceReject && p.physicsSubstep == 2) {
                auto blit = [cmd blitCommandEncoder];
                [blit copyFromBuffer:injectedStatus
                         sourceOffset:0
                             toBuffer:cloth.status()
                    destinationOffset:0
                                 size:4];
                [blit endEncoding];
            }
            adapter.encode(cmd, "towel_latch", 1,
                           {cloth.status(), buf(p.environmentStatuses), failure, cloth.receipt,
                            cloth.lastFraction(), details},
                           &binding, sizeof(binding));
        } else {
            adapter.encode(cmd, "towel_latch", 1,
                           {cloth.status(), buf(p.environmentStatuses), failure, cloth.receipt,
                            cloth.lastFraction(), details},
                           &binding, sizeof(binding));
            cloth.commit(cmd);
            cloth.restoreTickOnFailure(cmd);
            auto &sample = samples.at(p.physicsSubstep);
            auto snapshot = [cmd blitCommandEncoder];
            for (auto [a, b] : std::array<std::pair<Buffer, Buffer>, 7>{{{cloth.positions, sample.x},
                                                                         {cloth.receipt, sample.receipt},
                                                                         {cloth.residual(), sample.gradient},
                                                                         {actual, sample.pads},
                                                                         {cloth.reactions, sample.reactions},
                                                                         {buf(p.q), sample.q},
                                                                         {cloth.repairFlag(), sample.repair}}})
                [snapshot copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:b.length];
            [snapshot endEncoding];
            adapter.encode(cmd, "towel_keep_pose", 2, {cloth.pads, previous, backup, cloth.status()});
        }
    }
    template <unsigned phase> static bool call(void *raw, const Pass &p) {
        try {
            auto &t = *static_cast<Towel *>(raw);
            if (p.environmentCount != 1 || !p.commandBuffer || !p.environmentStatuses || !p.resetMasks ||
                (phase < 2 && !p.bodyPoses))
                return false;
            t.encode(p, phase);
            return true;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return false;
        }
    }
};
static std::string digestFile(const fs::path &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("Missing simulation asset");
    std::array<char, 64*1024> chunk;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    while (f.read(chunk.data(), chunk.size()) || f.gcount()) {
        CC_SHA256_Update(&ctx, chunk.data(), static_cast<CC_LONG>(f.gcount()));
    }
    if (!f.eof() || f.bad()) throw std::runtime_error("Incomplete simulation asset");
    unsigned char sum[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(sum, &ctx);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (auto v : sum)
        out << std::setw(2) << unsigned(v);
    return out.str();
}
static std::string rigIdentity(const fs::path &root, const fs::path &proj,
                               std::string refs = NUMI_PANDA_CLOTH_ID) {
    for (const auto &p :
         {root / "NeuralCloth/NumiPandaCloth.metallib", root / "MetalRobo.metallib", proj / "tabletop.taskpack",
          proj / "tabletop.actuators", proj / "tabletop.sensors", proj / "tabletop.reality"})
        refs += digestFile(p);
    unsigned char hash[32];
    CC_SHA256(refs.data(), static_cast<CC_LONG>(refs.size()), hash);
    std::ostringstream text;
    text << std::hex << std::setfill('0');
    for (auto b : hash)
        text << std::setw(2) << unsigned(b);
    return text.str();
}
static int simulate(int argc, char **argv) {
    @autoreleasepool {
        try {
            auto launch = std::chrono::steady_clock::now();
            if (argc < 6 || argc > 12)
                throw std::runtime_error(
                    "usage: numi-panda-cloth resources Panda.numiproject fold|open|low-friction|rollback ticks "
                    "recording.json [side [iterations [stiffness [friction [actions.f32 [tangent|neural|lbfgs|vbd]]]]]]");
            fs::path root = argv[1], proj = argv[2];
            std::string scene = argv[3];
            if (scene != "fold" && scene != "open" && scene != "low-friction" && scene != "rollback")
                throw std::runtime_error("Invalid Panda experiment");
            auto integer = [](const char *x, int hi) {
                size_t used = 0;
                int v = std::stoi(x, &used);
                if (x[used] || v < 1 || v > hi)
                    throw std::runtime_error("Invalid experiment size");
                return unsigned(v);
            };
            unsigned ticks = integer(argv[4], 1800), side = argc > 6 ? integer(argv[6], 48) : 11,
                     iters = argc > 7 ? integer(argv[7], 128) : 4;
            auto number = [](const char *x) {
                size_t n = 0;
                float f = std::stof(x, &n);
                if (x[n] || !std::isfinite(f) || f < 0 || f > 10)
                    throw std::runtime_error("Invalid material");
                return f;
            };
            float stiffness = argc > 8 ? number(argv[8]) : 1.f,
                  friction = scene == "low-friction" ? .05f : (argc > 9 ? number(argv[9]) : .7f);
            if (stiffness <= 0)
                throw std::runtime_error("Invalid stiffness");
            fs::path solverLib = root / "NeuralCloth/NumiNeuralCloth.metallib",
                     adapterLib = root / "NeuralCloth/NumiPandaCloth.metallib";
            auto native = MTLCreateSystemDefaultDevice();
            Device gpu(native, @(solverLib.c_str())), adapter(native, @(adapterLib.c_str()));
            auto clothPrograms = std::async(std::launch::async, [&] {
                @autoreleasepool {
                    for (Device *device : {&gpu, &adapter})
                        for (NSString *name in device->library.functionNames)
                            device->pipeline(name.UTF8String);
                }
            });
            unsigned substeps = 4;
            if (const char *setting = std::getenv("NUMI_TOWEL_SUBSTEPS"))
                substeps = integer(setting, 32);
            std::string world = (proj / "towel.worldpack").string(), task = (proj / "tabletop.taskpack").string(),
                        act = (proj / "tabletop.actuators").string();
            std::string sensors = (proj / "tabletop.sensors").string(),
                        reality = (proj / "tabletop.reality").string(),
                        lib = (root / "MetalRobo.metallib").string();
            auto identities = std::async(std::launch::async, [&] {
                return std::array<std::string,3>{digestFile(world), digestFile(solverLib), rigIdentity(root, proj)};
            });
            std::array<float, 9> initial = {0, .4664f, 0, -2.3697f, 0, 2.8233f, .7853982f, .0195f, .0195f};
            if (scene == "open")
                initial[7] = initial[8] = .039f;
            TaskPack stagedTask;
            auto decoded = readTaskPack(task, stagedTask);
            if (!decoded.succeeded())
                throw std::runtime_error(decoded.message);
            stagedTask.initialActionPositions.assign(initial.begin(), initial.end());
            stagedTask.maximumEpisodeSteps = std::max(2000u, stagedTask.maximumEpisodeSteps);
            stagedTask.id = "panda_towel_experimental";
            MRRunManifestC m{};
            m.profile.environment_count = 1;
            m.profile.physics_substeps = substeps;
            m.profile.control_timestep_seconds = .02f;
            m.profile.velocity_iterations = 4;
            m.profile.final_velocity_iterations = 2;
            m.profile.disable_task_terminations = 1;
            m.profile.materialize_articulated_contact_responses = 1;
            m.profile.seed = 43210;
            m.source = MR_RUN_SOURCE_WORLD_PACK;
            m.world_pack_path = world.c_str();
            m.task_pack_path = task.c_str();
            m.robot_actuator_pack_path = act.c_str();
            m.sensor_program_pack_path = sensors.c_str();
            m.reality_program_pack_path = reality.c_str();
            m.metallib_path = lib.c_str();
            std::unique_ptr<MRTaskRolloutHandle, decltype(&mr_task_rollout_destroy)> handle(
                createWorldTaskRollout(m, stagedTask), mr_task_rollout_destroy);
            if (!handle)
                throw std::runtime_error(mr_last_error());
            auto h = handle.get();
            // The layout includes live context statistics. Read it before the startup worker locks that context.
            auto layout = mr_task_rollout_layout(h);
            auto programs = std::async(std::launch::async, [h] {
                return prepareTaskPrograms(h);
            });
            Material material;
            material.shear *= stiffness;
            material.bulk *= stiffness;
            material.bending *= stiffness;
            Mesh mesh = square(side, .4f, material);
            // Unpinned 40 cm towel, initially staged with an upright 8 cm hem between the jaws.
            // The rest lengths and the zero rest dihedral angles remain those of the flat towel.
            for (auto &x : mesh.rest) {
                float s = x.y + .2f;
                x.x += .496f;
                x.y = std::max(0.f, s - .08f);
                x.z = .0015f - x.w * 9.81f / 180.f + std::max(0.f, .08f - s);
            }
            const float dt = .02f / float(substeps);
            FrictionLaw law = FrictionLaw::fixedDistance;
            if (const char *value = std::getenv("NUMI_TOWEL_FRICTION_LAW")) {
                const std::string choice(value);
                if (choice == "fixed-speed") law = FrictionLaw::fixedSpeed;
                else if (choice != "fixed-distance") throw std::runtime_error("Unknown towel friction law");
            }
            const char *modeEnv = std::getenv("NUMI_TOWEL_MODE");
            std::string mode = argc > 11 ? argv[11] : (modeEnv ? modeEnv : "tangent");
            if (mode != "neural" && mode != "lbfgs" && mode != "vbd" && mode != "tangent")
                throw std::runtime_error("Unknown cloth optimizer");
            ClothSolver cloth(gpu, mesh, (root / "NeuralCloth/nedo-fp32.bin").string(), iters, dt, 96,
                              mode == "tangent" ? ProposalMode::fixedTangent : ProposalMode::configurable, law);
            cloth.usePooledPairBudget();
            if (const char *v = std::getenv("NUMI_TOWEL_NEWTON"))
                cloth.newtonEnabled = std::string(v) != "0";
            if (const char *v = std::getenv("NUMI_TOWEL_LEARNED_ITERATIONS"))
                cloth.learnedIterations = integer(v, 8);
            cloth.assembled = mode != "vbd";
            cloth.newtonFirst = mode == "tangent";
            cloth.vertexOnly = mode == "vbd";
            // The GPU checks convergence every four sweeps and skips subsequent blocks once
            // accepted. Allow one extra block for contact transitions in coupled tangent solves.
            if (mode == "tangent")
                cloth.repairSweeps = 16;
            if (const char *value = std::getenv("NUMI_TOWEL_REPAIR_SWEEPS"))
                cloth.repairSweeps = integer(value, 128);
            unsigned left = taskBodyIndex(h, "panda_leftfinger"), right = taskBodyIndex(h, "panda_rightfinger");
            if (layout.nq != 9 || layout.action_count != 9 || left == UINT32_MAX || right == UINT32_MAX)
                throw std::runtime_error("Panda finger binding failed");
            Towel t(adapter, cloth, {left, right, 0, 0, friction, 650, .0065f, 0}, substeps);
            t.forceReject = scene == "rollback";
            t.numerical = mode == "lbfgs";
            if (!bindTaskMechanics(h,
                                   {&t, Towel::call<0>, Towel::call<2>, 0x50414e4441434c01ULL, Towel::call<1>}) ||
                mr_task_rollout_set_state_readback(h, t.forceReject))
                throw std::runtime_error("Could not bind native towel");
            auto scenePreparation = std::async(std::launch::async, [&] {
                auto ready = programs.get();
                return ready.succeeded() ? prepareTaskMechanicsState(h) : ready;
            });
            clothPrograms.get();
            if (std::getenv("NUMI_MAC_PROFILE_PIPELINES"))
                std::fprintf(stderr, "Cloth archive hits: %zu/%lu solver, %zu/%lu adapter\n",
                             gpu.archiveHits, (unsigned long)gpu.library.functionNames.count,
                             adapter.archiveHits, (unsigned long)adapter.library.functionNames.count);
            auto queue = [native newCommandQueue];
            auto prepared = [queue commandBuffer];
            t.initialContacts = cloth.prepareContacts(prepared);
            Buffer initialX=gpu.allocate(cloth.positions.length,mesh.rest.data());
            Buffer initialReceipt=gpu.allocate(cloth.receipt.length),initialReactions=gpu.allocate(cloth.reactions.length);
            for (Device *owner : {&gpu, &adapter}) owner->requestResidency();
            auto graphPreparation=std::async(std::launch::async,[&] {
                @autoreleasepool {
                    auto ready=scenePreparation.get();
                    return ready.succeeded()?prepareFirstTaskControl(h,1):ready;
                }
            });
            // The authored control clip contains commands only. Edited and older projects can regenerate it.
            auto hashes = identities.get();
            fs::path controlPath;
            if (argc>10) {
                controlPath=argv[10];
            } else {
                std::ifstream receipt(proj/"towel-fold.sha256");
                std::string worldHash, inputHash;
                auto baked=proj/"towel-fold.actions.f32";
                if (receipt>>worldHash>>inputHash && worldHash==hashes[0] &&
                    fs::is_regular_file(baked) && fs::file_size(baked)==350u*9u*sizeof(float) &&
                    digestFile(baked)==inputHash) controlPath=baked;
            }
            std::vector<float> clip;
            if (!controlPath.empty()) {
                const auto &path=controlPath;
                auto bytes = fs::file_size(path);
                if (!bytes || bytes % 36 || bytes > 20 * 1024 * 1024)
                    throw std::runtime_error("Invalid action clip");
                clip.resize(bytes / 4);
                std::ifstream stream(path, std::ios::binary);
                if (!stream.read((char *)clip.data(), bytes) ||
                    !std::all_of(clip.begin(), clip.end(), [](float f) { return std::isfinite(f); }))
                    throw std::runtime_error("Invalid actions");
            } else {
                MRWorldPack pack;
                auto loaded = readWorldPack(world, pack);
                if (!loaded.succeeded())
                    throw std::runtime_error(loaded.message);
                clip=towelmotion::defaultFoldClip(pack.family.worldTemplate.engineModel);
            }
            Capture capture(argv[5], mesh, "panda-" + scene, dt, material,
                            mode, friction, iters,
                            substeps, cloth.repairSweeps, hashes[0], hashes[1],
                            cloth.newtonEnabled, cloth.learnedIterations, hashes[2], law);
            auto firstGraph = graphPreparation.get();
            if (!firstGraph.succeeded()) throw std::runtime_error(firstGraph.message);
            // Submit fixed scene preparation next to its first consumer, after the CPU has
            // encoded that graph. No control input is evaluated by this setup command.
            [prepared commit];
            [prepared waitUntilCompleted];
            if (prepared.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error("Initial cloth contact graph failed");
            std::vector<double> times, gpuMs, subMs, recordedMs;
            unsigned repairs = 0;
            double firstRecorded = 0, coldRecorded = 0, coldGpu = 0, coldSubmit = 0, cold = 0, firstTick = 0, maxLoad = 0, peakLift = 0;
            unsigned failed = 0, worldStatus = 0, completed = 0;
            for (unsigned i = 0; i < ticks; ++i) {
                @autoreleasepool {
                    auto recordStart = std::chrono::steady_clock::now();
                    auto a = clip.data() + 9 * std::min<size_t>(i, clip.size() / 9 - 1);
                    std::array<float, 9> u;
                    std::copy_n(a, 9, u.begin());
                    if (scene == "open")
                        u[7] = u[8] = (.039f - .0195f) / .04f;
                    MRTaskRolloutAdvanceC out{};
                    auto start = std::chrono::steady_clock::now();
                    if (mr_task_rollout_advance(h, u.data(), 9, nullptr, 0, 1, 1, 0, &out))
                        throw std::runtime_error(mr_last_error());
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                                    .count();
                    if (i) {
                        times.push_back(ms);
                        gpuMs.push_back(out.gpu_milliseconds);
                        subMs.push_back(out.submission_milliseconds);
                    } else {
                        cold = ms;
                        coldGpu = out.gpu_milliseconds;
                        coldSubmit = out.submission_milliseconds;
                        firstTick =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launch)
                                .count();
                    }
                    if(!i)capture.frame(cloth,initial.data(),9,nullptr,0,t.initialPads,initialX,initialReceipt,nil,
                        initialReactions,(const simd_float4*)t.initialPose.contents,t.armLinks);
                    if (out.failed_environment_steps) {
                        worldStatus = out.first_gpu_status_code;
                        ++failed;
                        break;
                    }
                    ++completed;
                    for (auto &sample : t.samples) {
                        repairs += *(const uint32_t *)sample.repair.contents != 0;
                        capture.frame(cloth, (const float *)sample.q.contents, 9, u.data(), 9, sample.pads,
                                      sample.x, sample.receipt, sample.gradient, sample.reactions,
                                      (const simd_float4 *)sample.pose.contents, t.armLinks);
                        auto pads = (const nccloth::PadResult *)sample.reactions.contents;
                        for (int j = 0; j < 2; ++j)
                            maxLoad = std::max(maxLoad, double(simd_length(pads[j].force.xyz)));
                        auto pos = (const simd_float4 *)sample.x.contents;
                        for (size_t j = 0; j < mesh.rest.size(); ++j)
                            peakLift = std::max(peakLift, double(pos[j].z - mesh.rest[j].z));
                    }
                    if (!i) {
                        auto recorded = std::chrono::steady_clock::now();
                        coldRecorded = std::chrono::duration<double,std::milli>(recorded-recordStart).count();
                        firstRecorded = std::chrono::duration<double,std::milli>(recorded-launch).count();
                    }
                    if (i) recordedMs.push_back(std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now()-recordStart).count());
                }
            }
            capture.finish();
            auto p95 = [](std::vector<double> &v) {
                std::sort(v.begin(), v.end());
                return v.empty() ? 0 : v[size_t(std::ceil(.95 * v.size())) - 1];
            };
            double gpuP95 = p95(gpuMs), submitP95 = p95(subMs), wallP95 = p95(times);
            auto receipt = *(Receipt *)cloth.receipt.contents;
            struct rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            bool clothRestored = true, rigidRestored = true;
            if (t.forceReject && failed) {
                const auto *q = mr_task_rollout_final_q(h);
                const auto *v = static_cast<const simd_float4 *>(cloth.velocity.contents);
                clothRestored =
                    std::memcmp(mesh.rest.data(), cloth.positions.contents, cloth.positions.length) == 0;
                for (size_t i = 0; i < mesh.rest.size(); ++i)
                    clothRestored = clothRestored && simd_length(v[i]) == 0;
                rigidRestored = q != nullptr && std::equal(initial.begin(), initial.end(), q);
            }
            std::cout << "{\"rolledBackCloth\":" << (t.forceReject && clothRestored ? "true" : "false")
                      << ",\"rolledBackPanda\":" << (t.forceReject && rigidRestored ? "true" : "false")
                      << ",\"peakProcessMiB\":" << double(usage.ru_maxrss) / (1024 * 1024)
                      << ",\"startupThroughFirstRecordedTickMs\":" << firstRecorded
                      << ",\"startupThroughFirstTickMs\":" << firstTick << ",\"device\":\""
                      << native.name.UTF8String << "\",\"experiment\":\"" << scene
                      << "\",\"completedTicks\":" << completed << ",\"physicsSubsteps\":" << substeps
                      << ",\"requestedTicks\":" << ticks << ",\"clothSteps\":" << receipt.steps
                      << ",\"failedTicks\":" << failed << ",\"worldStatus\":" << worldStatus
                      << ",\"failedMotionM\":" << ((float *)t.details.contents)[3]
                      << ",\"worstNode\":" << ((uint32_t *)t.details.contents)[6]
                      << ",\"failedPeakN\":" << ((float *)t.details.contents)[5]
                      << ",\"failedInitialRms\":" << ((float *)t.details.contents)[0]
                      << ",\"failedRms\":" << ((float *)t.details.contents)[1]
                      << ",\"failedFraction\":" << ((float *)t.details.contents)[2]
                      << ",\"firstClothFailure\":" << ((uint32_t *)t.failure.contents)[0]
                      << ",\"failingSubstep\":" << ((uint32_t *)t.failure.contents)[1]
                      << ",\"clothStatus\":" << receipt.status << ",\"peakPadForceN\":" << maxLoad
                      << ",\"coldRecordedTickMs\":" << coldRecorded << ",\"coldGpuMs\":" << coldGpu << ",\"coldSubmissionMs\":" << coldSubmit
                      << ",\"peakLiftM\":" << peakLift << ",\"coldTickMs\":" << cold
                      << ",\"repairSubsteps\":" << repairs
                      << ",\"gpuAllocatedMiB\":" << double(native.currentAllocatedSize) / (1024 * 1024)
                      << ",\"p95GpuMs\":" << gpuP95 << ",\"p95SubmissionMs\":" << submitP95
                      << ",\"p95RecordedTickMs\":" << p95(recordedMs) << ",\"p95TickMs\":" << wallP95 << "}\n";
            return t.forceReject
                       ? !(failed == 1 && completed == 0 && receipt.steps == 0 && clothRestored && rigidRestored)
                       : int(failed != 0);
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 2;
        }
    }
}

#include "NumiTowelReplay.inc"
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc == 6 && std::string(argv[3]) == "--replay")
                return replayPanda(argv);
            return simulate(argc, argv);
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 2;
        }
    }
}
