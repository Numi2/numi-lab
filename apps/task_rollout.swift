import Foundation
import Darwin
import AppKit
import CryptoKit

// Diagnostics must never own process lifetime. FileHandle.write raises an
// Objective-C exception when an inherited stderr pipe closes; POSIX write with
// SIGPIPE ignored turns that ordinary launcher teardown into a bounded error.
private func writeDiagnostic(_ message: String) {
    let bytes = Array((message + "\n").utf8)
    bytes.withUnsafeBytes { raw in
        guard var base = raw.baseAddress else { return }
        var remaining = raw.count
        while remaining > 0 {
            let written = Darwin.write(STDERR_FILENO, base, remaining)
            if written > 0 {
                remaining -= written
                base = base.advanced(by: written)
            } else if written < 0 && errno == EINTR {
                continue
            } else {
                break
            }
        }
    }
}

private struct SplitMix64 {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var value = state
        value =
            (value ^ (value >> 30)) &*
            0xbf58476d1ce4e5b9
        value =
            (value ^ (value >> 27)) &*
            0x94d049bb133111eb
        return value ^ (value >> 31)
    }

    mutating func signedUnit() -> Float {
        let value = UInt32(truncatingIfNeeded: next() >> 40)
        return 2 * Float(value) / Float(1 << 24) - 1
    }
}

private func fingerprintWord(
    _ value: UInt64,
    byteCount: Int,
    into hash: inout UInt64
) {
    for byte in 0..<byteCount {
        hash ^= (value >> UInt64(8 * byte)) & 0xff
        hash &*= 1_099_511_628_211
    }
}

private func fingerprint(
    _ batch: MetalRoboPolicyRolloutBatch,
    into hash: inout UInt64
) {
    for sample in 0..<batch.sampleCount {
        let slices: [(values: [Float], width: Int)] = [
            (
                batch.actorObservations,
                batch.actorObservationCount
            ),
            (
                batch.criticObservations,
                batch.criticObservationCount
            ),
            (batch.latents, batch.actionCount),
            (batch.logProbabilities, 1),
            (batch.values, 1),
        ]
        for slice in slices {
            let lower = sample * slice.width
            for value in slice.values[
                lower..<(lower + slice.width)
            ] {
                fingerprintWord(
                    UInt64(value.bitPattern),
                    byteCount: 4,
                    into: &hash
                )
            }
        }
        let transition = batch.transitions[sample]
        for value in [
            transition.reward,
            transition.trackingScore,
            transition.rootHeight,
            transition.tilt,
            transition.taskReward,
            transition.baseReward,
            transition.jointVelocityReward,
            transition.jointAccelerationReward,
            transition.controlReward,
            transition.postureReward,
            transition.energyReward,
            transition.contactReward,
        ] {
            fingerprintWord(
                UInt64(value.bitPattern),
                byteCount: 4,
                into: &hash
            )
        }
        fingerprintWord(
            transition.done ? 1 : 0,
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            transition.timeout ? 1 : 0,
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            transition.physicsError ? 1 : 0,
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.terminationReason),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            transition.policyRevision,
            byteCount: 8,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.timeoutBootstrapValue.bitPattern),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.episodeTrackingScore.bitPattern),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.difficultyBand),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.terrainLevel),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.impactSequenceIndex),
            byteCount: 4,
            into: &hash
        )
        fingerprintWord(
            UInt64(transition.impactEventFlags),
            byteCount: 4,
            into: &hash
        )
    }
}

private struct Options {
    static let defaultPhysicsSubsteps = 4
    static let defaultVelocityIterations = 4
    static let defaultFinalVelocityIterations = 2
    enum BundledRobotSource {
        case unitreeG1, numifly, numiflyForwardFlight, numiflyNoLegs, frankaPickPlace
        case px4X500, px4X500FlightDemo
    }

    var environments = 32
    var steps = 48
    var repeats = 20
    var replayEachRepeat = false
    var chunk = 8
    var physicsSubsteps = defaultPhysicsSubsteps
    private(set) var hasAuthoredPhysicsSubsteps = false
    var velocityIterations = defaultVelocityIterations
    var finalVelocityIterations = defaultFinalVelocityIterations
    var surface = MetalRoboLocomotionSurface.terrain
    var unitreeG1Task = MetalRoboUnitreeG1Task.velocity
    var bundledRobotSource = BundledRobotSource.unitreeG1
    var measuredDoveTask: MetalRoboMeasuredSurfaceTask?
    var measuredDoveManifest: String?
    var numiflyFlight = false
    var numiflyForwardFlight = false
    var numiflyNoLegsFlight = false
    var numiflyWingManifest =
        "assets/numifly/maeda-wing-pack-v1/manifest.json"
    var seed: UInt64 = 20_260_731
    var metallib = "build/shaders/MetalRobo.metallib"
    var verbose = false
    var nativePolicy = false
    var zeroActions = false
    var actionStream: String?
    var actionClip: String?
    var loopActionClip = false
    var scheduledResets = true
    var policyPack: String?
    var rolloutPack: String?
    var interactionPack: String?
    var interactionClip: String?
    var worldPack: String?
    var taskPack: String?
    var robotActuatorPack: String?
    var sensorProgramPack: String?
    var realityProgramPack: String?
    var urdf: String?
    var srdf: String?
    var dynamicSpheres: [MetalRoboDynamicSphere] = []
    var disableTaskTerminations = false
    var materializeArticulatedContactResponses = false
    var minimumDifficultyBand: Int?
    var maximumDifficultyBand: Int?
    var interactionResetOnly = false
    var interactionStudentAuthority: Float?
    var interactionResetPhaseFraction: Float?
    var interactionResetPhaseProbability: Float?
    var interactionResetMaximumPhase: Float?
    var interactionPushMaximumVelocity: Float?
    var interactionPushIntervalSeconds: Float?
    var stateTrace: String?
    var outcomeTrace: String?
    var observationTrace: String?
    var driveEffortTrace: String?
    var replayBackend = ProcessInfo.processInfo.environment["NUMI_MAC_REPLAY_BACKEND"]
    var replayPauseControl: Int?
    var replaySelection: NumiWindowReplaySelection?
    var contactTrace: String?
    var contactForceTrace: String?
    var contactBody: String?
    var stateTraceEnvironment = 0
    var motionFeatureTrace: String?
    var motionFeatureTraceEnvironment = 0
    var g1VisualPackDirectory: String?
    var ballVisualPackDirectory: String?
    var visualEnvironmentPack: String?
    var visualObservationConfig: String?
    var inspectionScene: String?
    var inspectionWidth = 640
    var inspectionHeight = 360
    var windowRobotID: String?
    var windowChoiceID: String?
    var captureDirectory: String?
    var captureWidth = 480
    var captureHeight = 270
    var captureStride = 1
    var capturePolicyCamera = false

    init(arguments: [String], validateAtEnd: Bool = true) throws {
        var index = 1
        while index < arguments.count {
            let option = arguments[index]
            func value() throws -> String {
                guard index + 1 < arguments.count else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "\(option) requires a value."
                    )
                }
                return arguments[index + 1]
            }
            switch option {
            case "--envs":
                environments = try Self.integer(value(), option)
                index += 1
            case "--steps":
                steps = try Self.integer(value(), option)
                index += 1
            case "--repeats":
                repeats = try Self.integer(value(), option)
                index += 1
            case "--replay-each-repeat":
                replayEachRepeat = true
            case "--chunk":
                chunk = try Self.integer(value(), option)
                index += 1
            case "--physics-substeps":
                physicsSubsteps = try Self.integer(value(), option)
                hasAuthoredPhysicsSubsteps = true
                index += 1
            case "--velocity-iterations":
                velocityIterations = try Self.integer(value(), option)
                index += 1
            case "--final-velocity-iterations":
                finalVelocityIterations = try Self.integer(value(), option)
                index += 1
            case "--seed":
                guard let parsed = UInt64(try value()) else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--seed requires an unsigned integer."
                    )
                }
                seed = parsed
                index += 1
            case "--metallib":
                metallib = try value()
                index += 1
            case "--scene":
                switch try value() {
                case "ground":
                    surface = .ground
                case "terrain":
                    surface = .terrain
                default:
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--scene must be ground or terrain."
                    )
                }
                index += 1
            case "--task":
                switch try value() {
                case "velocity":
                    unitreeG1Task = .velocity
                case "disturbance-recovery":
                    unitreeG1Task = .disturbanceRecovery
                case "supine-get-up":
                    unitreeG1Task = .supineGetUpDiscovery
                case "developmental-recovery":
                    unitreeG1Task = .developmentalRecovery
                case "adult-locomotion":
                    unitreeG1Task = .adultLocomotion
                case "g1-legs-locomotion":
                    unitreeG1Task = .g1LegsLocomotion
                case "ball-recovery":
                    unitreeG1Task = .ballDisturbanceRecovery
                case "ball-dodge":
                    unitreeG1Task = .ballDodge
                case "dove-trim":
                    measuredDoveTask = .flightTrim
                case "dove-drop-recovery":
                    measuredDoveTask = .fatalDropRecovery
                case "dove-cruise":
                    measuredDoveTask = .cruise
                case "dove-food-navigation":
                    measuredDoveTask = .foodNavigation
                case "numifly-flight":
                    numiflyFlight = true
                    bundledRobotSource = .numifly
                case "numifly-forward-flight":
                    numiflyForwardFlight = true
                    bundledRobotSource = .numiflyForwardFlight
                case "numifly-no-legs-flight":
                    numiflyNoLegsFlight = true
                    bundledRobotSource = .numiflyNoLegs
                default:
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--task must be a bundled G1 task, numifly-flight, numifly-forward-flight, numifly-no-legs-flight, dove-trim, dove-drop-recovery, dove-cruise, or dove-food-navigation."
                    )
                }
                index += 1
            case "--robot-source":
                switch try value() {
                case "unitree-g1": bundledRobotSource = .unitreeG1
                case "numifly": bundledRobotSource = .numifly
                case "numifly-forward-flight":
                    bundledRobotSource = .numiflyForwardFlight
                case "numifly-no-legs":
                    bundledRobotSource = .numiflyNoLegs
                case "franka-panda": bundledRobotSource = .frankaPickPlace
                case "px4-x500": bundledRobotSource = .px4X500
                case "px4-x500-flight-demo": bundledRobotSource = .px4X500FlightDemo
                default:
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--robot-source must be unitree-g1, numifly, numifly-forward-flight, numifly-no-legs, franka-panda, px4-x500, or px4-x500-flight-demo."
                    )
                }
                index += 1
            case "--verbose":
                verbose = true
            case "--native-policy":
                nativePolicy = true
            case "--zero-actions":
                zeroActions = true
            case "--action-stream":
                actionStream = try value()
                actionClip = nil
                loopActionClip = false
                index += 1
            case "--action-clip":
                actionClip = try value()
                actionStream = nil
                loopActionClip = false
                index += 1
            case "--loop-action-clip":
                loopActionClip = true
            case "--metal-effort":
                replayBackend = "legacy"
            case "--no-scheduled-resets":
                scheduledResets = false
            case "--continue-after-termination", "--disable-task-terminations":
                disableTaskTerminations = true
            case "--materialize-articulated-contact-responses":
                materializeArticulatedContactResponses = true
            case "--minimum-difficulty-band":
                minimumDifficultyBand = try Self.integer(value(), option)
                index += 1
            case "--maximum-difficulty-band":
                maximumDifficultyBand = try Self.integer(value(), option)
                index += 1
            case "--interaction-reset-only":
                interactionResetOnly = true
            case "--interaction-student-authority":
                guard let parsed = Float(try value()),
                      parsed.isFinite,
                      parsed >= 0,
                      parsed <= 1
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-student-authority must be in [0, 1]."
                    )
                }
                interactionStudentAuthority = parsed
                index += 1
            case "--interaction-reset-phase-fraction":
                guard let parsed = Float(try value()),
                      parsed.isFinite,
                      parsed >= 0,
                      parsed <= 1
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-reset-phase-fraction must be in [0, 1]."
                    )
                }
                interactionResetPhaseFraction = parsed
                index += 1
            case "--interaction-reset-phase-probability":
                guard let parsed = Float(try value()),
                      parsed.isFinite,
                      parsed >= 0,
                      parsed <= 1
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-reset-phase-probability must be in [0, 1]."
                    )
                }
                interactionResetPhaseProbability = parsed
                index += 1
            case "--interaction-reset-maximum-phase":
                guard let parsed = Float(try value()),
                      parsed.isFinite,
                      parsed >= 0,
                      parsed <= 1
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-reset-maximum-phase must be in [0, 1]."
                    )
                }
                interactionResetMaximumPhase = parsed
                index += 1
            case "--interaction-push-maximum-velocity":
                guard let parsed = Float(try value()), parsed.isFinite,
                      parsed >= 0
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-push-maximum-velocity must be finite and nonnegative."
                    )
                }
                interactionPushMaximumVelocity = parsed
                index += 1
            case "--interaction-push-interval-seconds":
                guard let parsed = Float(try value()), parsed.isFinite,
                      parsed > 0
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--interaction-push-interval-seconds must be finite and positive."
                    )
                }
                interactionPushIntervalSeconds = parsed
                index += 1
            case "--policy-pack":
                policyPack = try value()
                index += 1
            case "--rollout-pack":
                rolloutPack = try value()
                index += 1
            case "--interaction-pack":
                interactionPack = try value()
                index += 1
            case "--interaction-clip":
                interactionClip = try value()
                index += 1
            case "--world-pack":
                worldPack = try value()
                index += 1
            case "--dove-manifest":
                measuredDoveManifest = try value()
                index += 1
            case "--numifly-wing-manifest":
                numiflyWingManifest = try value()
                index += 1
            case "--task-pack":
                taskPack = try value()
                index += 1
            case "--robot-actuator-pack":
                robotActuatorPack = try value()
                index += 1
            case "--sensor-program-pack":
                sensorProgramPack = try value()
                index += 1
            case "--reality-program-pack":
                realityProgramPack = try value()
                index += 1
            case "--urdf":
                urdf = try value()
                index += 1
            case "--srdf":
                srdf = try value()
                index += 1
            case "--ball":
                let fields = try value().split(separator: ",")
                let values = fields.compactMap(Float.init)
                guard values.count == 8 || values.count == 9 else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--ball requires x,y,z,vx,vy,vz,radius,mass[,launch_step]."
                    )
                }
                guard values.allSatisfy(\.isFinite),
                      values[6] > 0,
                      values[7] > 0,
                      values.count == 8 ||
                        (values[8] >= 0 &&
                         values[8] <= Float(0x00ff_ffff) &&
                         values[8].rounded() == values[8])
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--ball values must be finite with positive radius and mass."
                    )
                }
                dynamicSpheres.append(
                    MetalRoboDynamicSphere(
                        position: SIMD3(values[0], values[1], values[2]),
                        linearVelocity: SIMD3(
                            values[3], values[4], values[5]
                        ),
                        radius: values[6],
                        mass: values[7],
                        launchStep:
                            values.count == 9
                            ? UInt32(values[8])
                            : 0
                    )
                )
                index += 1
            case "--outcome-trace":
                outcomeTrace = try value()
                index += 1
            case "--observation-trace":
                observationTrace = try value()
                index += 1
            case "--drive-effort-trace":
                driveEffortTrace = try value()
                index += 1
            case "--pause-at-control":
                replayPauseControl = try Self.integer(value(), option)
                index += 1
            case "--state-trace":
                stateTrace = try value()
                index += 1
            case "--contact-trace":
                contactTrace = try value()
                index += 1
            case "--contact-force-trace":
                contactForceTrace = try value()
                index += 1
            case "--contact-body":
                contactBody = try value()
                index += 1
            case "--state-trace-environment":
                stateTraceEnvironment = try Self.integer(value(), option)
                index += 1
            case "--motion-feature-trace":
                motionFeatureTrace = try value()
                index += 1
            case "--motion-feature-trace-environment":
                motionFeatureTraceEnvironment = try Self.integer(
                    value(), option
                )
                index += 1
            case "--g1-visual-pack-dir":
                g1VisualPackDirectory = try value()
                index += 1
            case "--ball-visual-pack-dir":
                ballVisualPackDirectory = try value()
                index += 1
            case "--visual-environment-pack":
                visualEnvironmentPack = try value()
                index += 1
            case "--visual-observation-config":
                visualObservationConfig = try value()
                index += 1
            case "--window-scene":
                inspectionScene = try value()
                index += 1
            case "--window-width":
                inspectionWidth = try Self.integer(value(), option)
                index += 1
            case "--window-height":
                inspectionHeight = try Self.integer(value(), option)
                index += 1
            case "--window-robot-id":
                windowRobotID = try value()
                index += 1
            case "--window-choice-id":
                windowChoiceID = try value()
                index += 1
            case "--capture-dir":
                captureDirectory = try value()
                index += 1
            case "--capture-width":
                captureWidth = try Self.integer(value(), option)
                index += 1
            case "--capture-height":
                captureHeight = try Self.integer(value(), option)
                index += 1
            case "--capture-stride":
                captureStride = try Self.integer(value(), option)
                index += 1
            case "--capture-policy-camera":
                capturePolicyCamera = true
            default:
                throw MetalRoboTaskRolloutError.invalidShape(
                    "Unknown option \(option)."
                )
            }
            index += 1
        }
        if validateAtEnd { try validate() }
    }

    mutating func configurePresentation(for scene: NumiWindowSceneChoice) {
        inspectionScene = scene.visualObservationURL.path
        windowRobotID = scene.robotID
        windowChoiceID = scene.id
    }

    func validate() throws {
        guard environments > 0,
              steps > 0,
              repeats > 0,
              chunk > 0,
              physicsSubsteps > 0,
              velocityIterations > 0,
              finalVelocityIterations >= 0
        else {
            throw MetalRoboTaskRolloutError.invalidShape(
                "envs, steps, repeats, chunk, physics substeps, and velocity iterations must be positive; final velocity iterations must be non-negative."
            )
        }
        if (minimumDifficultyBand == nil) !=
            (maximumDifficultyBand == nil) ||
            (minimumDifficultyBand ?? 0) < 0 ||
            (minimumDifficultyBand ?? 0) >
                (maximumDifficultyBand ?? 0)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "difficulty-band overrides require an ordered non-negative minimum and maximum."
            )
        }
        if nativePolicy && policyPack != nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--native-policy and --policy-pack are mutually exclusive."
            )
        }
        if zeroActions && (nativePolicy || policyPack != nil) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--zero-actions cannot be combined with a compiled policy."
            )
        }
        if actionStream != nil &&
            (zeroActions || nativePolicy || policyPack != nil)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--action-stream cannot be combined with another action source."
            )
        }
        if actionClip != nil &&
            (actionStream != nil || nativePolicy || policyPack != nil || zeroActions ||
             (repeats != 1 && !replayEachRepeat) || scheduledResets)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--action-clip requires --no-scheduled-resets and no other action source. " +
                "Use --replay-each-repeat to time the same clip repeatedly."
            )
        }
        if replayEachRepeat && (actionClip == nil || loopActionClip) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--replay-each-repeat requires a fixed --action-clip."
            )
        }
        if loopActionClip && actionClip == nil {
            throw MetalRoboTaskRolloutError.invalidShape("--loop-action-clip requires --action-clip.")
        }
        if rolloutPack != nil &&
            !nativePolicy && policyPack == nil
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--rollout-pack requires --native-policy or --policy-pack."
            )
        }
        if worldPack != nil && urdf != nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--world-pack and --urdf are mutually exclusive."
            )
        }
        if (measuredDoveTask == nil) != (measuredDoveManifest == nil) ||
            (measuredDoveTask != nil &&
             (worldPack != nil || urdf != nil || interactionPack != nil))
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Dove tasks require --dove-manifest and cannot be combined with imported or interaction mechanics."
            )
        }
        let anyNumifly = bundledRobotSource == .numifly ||
            bundledRobotSource == .numiflyForwardFlight ||
            bundledRobotSource == .numiflyNoLegs
        let matchingNumiflyTask =
            (bundledRobotSource == .numifly && numiflyFlight &&
             !numiflyForwardFlight && !numiflyNoLegsFlight) ||
            (bundledRobotSource == .numiflyForwardFlight &&
             numiflyForwardFlight && !numiflyFlight && !numiflyNoLegsFlight) ||
            (bundledRobotSource == .numiflyNoLegs &&
             numiflyNoLegsFlight && !numiflyFlight && !numiflyForwardFlight)
        if anyNumifly != matchingNumiflyTask ||
            (anyNumifly &&
             (measuredDoveTask != nil || measuredDoveManifest != nil ||
              worldPack != nil || urdf != nil || interactionPack != nil))
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Numifly variants require their matching flight task and cannot be combined with dove, imported, world-pack, or interaction mechanics."
            )
        }
        if (interactionPack == nil) != (interactionClip == nil) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Interaction tracking requires both --interaction-pack and --interaction-clip."
            )
        }
        if let interactionPack,
           interactionPack.isEmpty || interactionClip?.isEmpty != false
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "InteractionPack path and clip identity cannot be empty."
            )
        }
        if interactionResetOnly && interactionPack == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--interaction-reset-only requires an InteractionPack."
            )
        }
        if interactionStudentAuthority != nil && interactionPack == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--interaction-student-authority requires an InteractionPack."
            )
        }
        if interactionResetPhaseFraction != nil && interactionPack == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--interaction-reset-phase-fraction requires an InteractionPack."
            )
        }
        if (interactionResetPhaseProbability != nil ||
            interactionResetMaximumPhase != nil) && interactionPack == nil
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Interaction reset curriculum options require an InteractionPack."
            )
        }
        if (interactionPushMaximumVelocity == nil) !=
            (interactionPushIntervalSeconds == nil)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Interaction push requires both velocity and interval options."
            )
        }
        if interactionPushMaximumVelocity != nil && interactionPack == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Interaction push requires an InteractionPack."
            )
        }
        if interactionPack != nil &&
            (worldPack != nil ||
             (unitreeG1Task != .velocity &&
              unitreeG1Task != .ballDodge &&
              unitreeG1Task != .supineGetUpDiscovery))
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "InteractionPack evaluation supports imported URDF owner packs or bundled G1 velocity, ball-dodge, and supine-get-up mechanics; it cannot be combined with a WorldPack."
            )
        }
        let importing = worldPack != nil || urdf != nil
        let ownerArtifacts = [
            taskPack, robotActuatorPack, sensorProgramPack, realityProgramPack,
        ]
        if importing != ownerArtifacts.allSatisfy({ $0 != nil }) ||
            (!importing && ownerArtifacts.contains(where: { $0 != nil }))
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Imported mechanics require --task-pack, --robot-actuator-pack, --sensor-program-pack, and --reality-program-pack."
            )
        }
        if srdf != nil && urdf == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--srdf requires --urdf."
            )
        }
        if (contactTrace != nil || contactForceTrace != nil) &&
            (environments != 1 || repeats != 1 || chunk != 1)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Contact traces require --envs 1 --repeats 1 --chunk 1."
            )
        }
        if let contactBody, contactBody.isEmpty || (contactTrace == nil && contactForceTrace == nil) {
            throw MetalRoboTaskRolloutError.invalidShape("--contact-body requires a name and a contact trace.")
        }
        if contactForceTrace != nil && contactBody == nil {
            throw MetalRoboTaskRolloutError.invalidShape("--contact-force-trace requires --contact-body.")
        }
        if (outcomeTrace != nil || observationTrace != nil) && repeats != 1 {
            throw MetalRoboTaskRolloutError.invalidShape("Outcome and observation traces require --repeats 1.")
        }
        if driveEffortTrace != nil && (repeats != 1 || chunk != 1) {
            throw MetalRoboTaskRolloutError.invalidShape("--drive-effort-trace requires --repeats 1 --chunk 1.")
        }
        if let replayPauseControl, replayPauseControl < 1 || actionClip == nil {
            throw MetalRoboTaskRolloutError.invalidShape("--pause-at-control requires a positive control and an action clip.")
        }
        if stateTrace != nil && (repeats != 1 || chunk != 1) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--state-trace requires --repeats 1 --chunk 1."
            )
        }
        if stateTrace == nil && stateTraceEnvironment != 0 {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--state-trace-environment requires --state-trace."
            )
        }
        if stateTraceEnvironment < 0 ||
            stateTraceEnvironment >= environments {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--state-trace-environment must select an active environment."
            )
        }
        if motionFeatureTrace != nil &&
            (repeats != 1 || chunk != 1) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--motion-feature-trace requires --repeats 1 --chunk 1."
            )
        }
        if motionFeatureTrace == nil &&
            motionFeatureTraceEnvironment != 0 {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--motion-feature-trace-environment requires --motion-feature-trace."
            )
        }
        if motionFeatureTraceEnvironment < 0 ||
            motionFeatureTraceEnvironment >= environments {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--motion-feature-trace-environment must select an active environment."
            )
        }
        if g1VisualPackDirectory == nil && ballVisualPackDirectory != nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--ball-visual-pack-dir requires --g1-visual-pack-dir."
            )
        }
        if visualObservationConfig != nil &&
            (g1VisualPackDirectory != nil ||
             ballVisualPackDirectory != nil ||
             visualEnvironmentPack != nil)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--visual-observation-config cannot be combined with legacy visual preset options."
            )
        }
        if g1VisualPackDirectory != nil &&
            ((unitreeG1Task != .ballDisturbanceRecovery &&
              unitreeG1Task != .ballDodge &&
              unitreeG1Task != .supineGetUpDiscovery &&
              unitreeG1Task != .developmentalRecovery) ||
             worldPack != nil || urdf != nil)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "The bundled visual preset requires --task supine-get-up, developmental-recovery, ball-recovery, or ball-dodge."
            )
        }
        if (unitreeG1Task == .ballDisturbanceRecovery ||
            unitreeG1Task == .ballDodge) &&
            g1VisualPackDirectory != nil &&
            ballVisualPackDirectory == nil
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Ball-task visualization requires --ball-visual-pack-dir."
            )
        }
        if captureDirectory != nil &&
            (environments != 1 || chunk != 1 ||
             (g1VisualPackDirectory == nil &&
              visualObservationConfig == nil) ||
             captureWidth <= 0 || captureHeight <= 0 ||
             captureStride <= 0)
        {
            throw MetalRoboTaskRolloutError.invalidShape(
                "Native capture requires one environment, chunk 1, a visual observation, positive dimensions, and a positive stride."
            )
        }
        if capturePolicyCamera && captureDirectory == nil {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--capture-policy-camera requires --capture-dir."
            )
        }
        if inspectionScene != nil &&
            (inspectionWidth <= 0 || inspectionHeight <= 0) {
            throw MetalRoboTaskRolloutError.invalidShape(
                "--window-width and --window-height must be positive."
            )
        }
    }

    private static func integer(
        _ value: String,
        _ option: String
    ) throws -> Int {
        guard let parsed = Int(value) else {
            throw MetalRoboTaskRolloutError.invalidShape(
                "\(option) requires an integer."
            )
        }
        return parsed
    }
}

private func makeVisualObservation(
    options: Options
) throws -> MetalRoboTaskVisualObservationConfiguration? {
    if let path = options.visualObservationConfig {
        var observation = try
            MetalRoboTaskVisualObservationConfiguration.loadArtifact(
                at: URL(fileURLWithPath: path)
            )
        if options.captureDirectory != nil {
            observation.captureWidth = UInt32(options.captureWidth)
            observation.captureHeight = UInt32(options.captureHeight)
            observation.capturePolicyCamera =
                options.capturePolicyCamera
        }
        return observation
    }
    guard let directory = options.g1VisualPackDirectory else {
        return nil
    }
    let robotDirectory = URL(fileURLWithPath: directory)
    let environment = options.visualEnvironmentPack.map {
        URL(fileURLWithPath: $0)
    }
    var observation: MetalRoboTaskVisualObservationConfiguration
    if let ballDirectory = options.ballVisualPackDirectory {
        observation = try .unitreeG1BallRecovery(
            robotPackDirectory: robotDirectory,
            ballPackDirectory: URL(fileURLWithPath: ballDirectory),
            environmentPackURL: environment
        )
    } else {
        observation = try .unitreeG1(
            robotPackDirectory: robotDirectory,
            environmentPackURL: environment
        )
    }
    if options.captureDirectory != nil {
        observation.captureWidth = UInt32(options.captureWidth)
        observation.captureHeight = UInt32(options.captureHeight)
        observation.capturePolicyCamera = options.capturePolicyCamera
    }
    return observation
}

private func makeInspectionVisual(
    options: Options
) throws -> MetalRoboTaskVisualObservationConfiguration? {
    guard let path = options.inspectionScene else {
        return nil
    }
    var inspection = try MetalRoboTaskVisualObservationConfiguration.loadArtifact(
        at: URL(fileURLWithPath: path)
    )
    inspection.width = UInt32(options.inspectionWidth)
    inspection.height = UInt32(options.inspectionHeight)
    if inspection.maximumRetainedBytes == 0,
       UInt64(inspection.width) * UInt64(inspection.height) > 1280 * 720 {
        // Leave room for the larger tile and image buffers alongside scene geometry.
        inspection.maximumRetainedBytes = 384 * 1024 * 1024
    }
    // Inspection is a presentation path, never a media-export configuration.
    inspection.captureWidth = 0
    inspection.captureHeight = 0
    inspection.capturePolicyCamera = false
    return inspection
}

private func writeCaptureFrame(
    _ frame: (width: Int, height: Int, values: [Float]),
    index: Int,
    directory: URL
) throws {
    var data = Data("P6\n\(frame.width) \(frame.height)\n255\n".utf8)
    var pixels = [UInt8](
        repeating: 0,
        count: frame.width * frame.height * 3
    )
    for pixel in 0..<(frame.width * frame.height) {
        for channel in 0..<3 {
            let linear = max(
                0,
                0.62 * frame.values[pixel * 4 + channel]
            )
            let mapped = min(
                1,
                max(
                    0,
                    linear * (2.51 * linear + 0.03) /
                        (linear * (2.43 * linear + 0.59) + 0.14)
                )
            )
            let display = Foundation.pow(Double(mapped), 1.0 / 2.2)
            pixels[pixel * 3 + channel] = UInt8(
                min(255, max(0, Int(display * 255 + 0.5)))
            )
        }
    }
    data.append(contentsOf: pixels)
    let name = String(format: "frame-%06d.ppm", index)
    try data.write(to: directory.appendingPathComponent(name))
}

private func readActionStream(
    path: String,
    expectedCount: Int
) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let byteCount = expectedCount.multipliedReportingOverflow(
        by: MemoryLayout<Float>.stride
    )
    guard expectedCount > 0,
          !byteCount.overflow,
          data.count == byteCount.partialValue
    else {
        throw MetalRoboTaskRolloutError.invalidShape(
            "--action-stream must contain exactly \(expectedCount) little-endian Float32 values."
        )
    }
    var values = [Float](repeating: 0, count: expectedCount)
    let copied = values.withUnsafeMutableBufferPointer { buffer in
        data.copyBytes(to: UnsafeMutableRawBufferPointer(buffer))
    }
    guard copied == data.count,
          values.allSatisfy(\.isFinite)
    else {
        throw MetalRoboTaskRolloutError.invalidShape(
            "--action-stream contains an invalid Float32 value."
        )
    }
    return values
}

private func readActionClip(path: String, actionCount: Int) throws -> [Float] {
    let url = URL(fileURLWithPath: path)
    let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
    let stride = actionCount * MemoryLayout<Float>.stride
    guard values.isRegularFile == true, let size = values.fileSize,
          stride > 0, size >= stride, size <= 4 * 1024 * 1024,
          size % stride == 0
    else {
        throw MetalRoboTaskRolloutError.invalidShape(
            "--action-clip must have complete action frames and be at most 4 MiB."
        )
    }
    let clip = try readActionStream(path: path, expectedCount: size / MemoryLayout<Float>.stride)
    guard clip.allSatisfy({ abs($0) <= 1 }) else {
        throw MetalRoboTaskRolloutError.invalidShape(
            "--action-clip values must be in [-1, 1]."
        )
    }
    return clip
}

private func makeContext(
    options: Options
) throws -> (MetalRoboTaskRolloutContext, String) {
    let visualSensor = try makeVisualObservation(options: options)
    let inspectionVisual = try makeInspectionVisual(options: options)
    let dynamicSpheres = options.dynamicSpheres.isEmpty &&
        options.unitreeG1Task == .ballDodge
        ? MetalRoboDynamicSphere.g1BallDodgeDefaults
        : options.unitreeG1Task == .ballDisturbanceRecovery &&
            options.dynamicSpheres.isEmpty
            ? MetalRoboDynamicSphere.g1BallRecoveryDefaults
            : options.dynamicSpheres
    let configuration = MetalRoboTaskRolloutConfiguration(
        environmentCount: UInt32(options.environments),
        surface: options.surface,
        physicsSubsteps: UInt32(options.physicsSubsteps),
        velocityIterations: UInt32(options.velocityIterations),
        finalVelocityIterations:
            UInt32(options.finalVelocityIterations),
        seed: options.seed,
        dynamicSpheres: dynamicSpheres,
        disableTaskTerminations: options.disableTaskTerminations,
        materializeArticulatedContactResponses:
            options.materializeArticulatedContactResponses,
        difficultyBandRange:
            options.minimumDifficultyBand.map {
                UInt32($0)...UInt32(options.maximumDifficultyBand!)
            },
        interactionReferenceMode: options.interactionResetOnly
            ? .resetOnly
            : .taskDefault,
        interactionStudentAuthority:
            options.interactionStudentAuthority,
        interactionResetPhaseFraction:
            options.interactionResetPhaseFraction,
        interactionResetPhaseProbability:
            options.interactionResetPhaseProbability,
        interactionResetMaximumPhase:
            options.interactionResetMaximumPhase,
        interactionPush: options.interactionPushMaximumVelocity.map {
            (maximumVelocity: $0,
             intervalSeconds: options.interactionPushIntervalSeconds!)
        },
        unitreeG1Task: options.unitreeG1Task
    )
    if let doveManifest = options.measuredDoveManifest,
       let doveTask = options.measuredDoveTask
    {
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: .measuredDove(
                        manifest: URL(fileURLWithPath: doveManifest),
                        task: doveTask
                    ),
                    sensorsAndPhysics: configuration,
                    inspectionVisual: inspectionVisual
                ),
                metallibPath: options.metallib
            ),
            "measured_dove"
        )
    }
    if options.bundledRobotSource == .numifly ||
       options.bundledRobotSource == .numiflyForwardFlight ||
       options.bundledRobotSource == .numiflyNoLegs {
        let noLegs = options.bundledRobotSource == .numiflyNoLegs
        let forwardFlight =
            options.bundledRobotSource == .numiflyForwardFlight
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: noLegs
                        ? .numiflyNoLegs(
                            wingManifest: URL(
                                fileURLWithPath: options.numiflyWingManifest
                            )
                        )
                        : (forwardFlight
                            ? .numiflyForwardFlight(
                                wingManifest: URL(
                                    fileURLWithPath: options.numiflyWingManifest
                                )
                            )
                            : .numifly(
                            wingManifest: URL(
                                fileURLWithPath: options.numiflyWingManifest
                            )
                        )),
                    sensorsAndPhysics: configuration,
                    visualSensor: visualSensor,
                    inspectionVisual: inspectionVisual
                ),
                metallibPath: options.metallib
            ),
            noLegs ? "numifly_no_legs"
                : (forwardFlight ? "numifly_forward_flight" : "numifly")
        )
    }
    if options.urdf == nil && options.worldPack == nil &&
       options.interactionPack == nil &&
       options.bundledRobotSource != .unitreeG1 {
        let (source, name): (MetalRoboRunSource, String) = switch options.bundledRobotSource {
        case .frankaPickPlace: (.frankaPickPlace, "franka_pick_place")
        case .px4X500FlightDemo: (.px4X500FlightDemo, "px4_x500_flight_demo")
        default: (.px4X500, "px4_x500")
        }
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: source,
                    sensorsAndPhysics: configuration,
                    visualSensor: visualSensor,
                    inspectionVisual: inspectionVisual
                ),
                metallibPath: options.metallib
            ),
            name
        )
    }
    if let interactionPack = options.interactionPack,
       let interactionClip = options.interactionClip,
       options.urdf == nil
    {
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: .unitreeG1,
                    sensorsAndPhysics: configuration,
                    visualSensor: visualSensor,
                    inspectionVisual: inspectionVisual,
                    teacher: MetalRoboTeacherSource(
                        pack: URL(fileURLWithPath: interactionPack),
                        clipID: interactionClip
                    )
                ),
                metallibPath: options.metallib
            ),
            "bundled_g1_interaction"
        )
    }
    if let worldPack = options.worldPack,
       let taskPack = options.taskPack,
       let actuatorPack = options.robotActuatorPack,
       let sensorPack = options.sensorProgramPack,
       let realityPack = options.realityProgramPack
    {
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: .worldPack(
                        world: URL(fileURLWithPath: worldPack),
                        taskPack: URL(fileURLWithPath: taskPack),
                        actuatorPack: URL(fileURLWithPath: actuatorPack),
                        sensorPack: URL(fileURLWithPath: sensorPack),
                        realityPack: URL(fileURLWithPath: realityPack)
                    ),
                    sensorsAndPhysics: configuration,
                    visualSensor: visualSensor,
                    inspectionVisual: inspectionVisual
                ),
                metallibPath: options.metallib
            ),
            "world_pack"
        )
    }
    if let urdf = options.urdf,
       let taskPack = options.taskPack,
       let actuatorPack = options.robotActuatorPack,
       let sensorPack = options.sensorProgramPack,
       let realityPack = options.realityProgramPack
    {
        return (
            try MetalRoboTaskRolloutContext(
                manifest: MetalRoboRunManifest(
                    source: .importedURDF(
                        urdf: URL(fileURLWithPath: urdf),
                        srdf: options.srdf.map {
                            URL(fileURLWithPath: $0)
                        },
                        taskPack: URL(fileURLWithPath: taskPack),
                        actuatorPack: URL(fileURLWithPath: actuatorPack),
                        sensorPack: URL(fileURLWithPath: sensorPack),
                        realityPack: URL(fileURLWithPath: realityPack)
                    ),
                    sensorsAndPhysics: configuration,
                    visualSensor: visualSensor,
                    inspectionVisual: inspectionVisual,
                    teacher: options.interactionPack.flatMap { pack in
                        options.interactionClip.map {
                            MetalRoboTeacherSource(
                                pack: URL(fileURLWithPath: pack),
                                clipID: $0
                            )
                        }
                    }
                ),
                metallibPath: options.metallib
            ),
            "urdf"
        )
    }
    return (
        try MetalRoboTaskRolloutContext(
            manifest: MetalRoboRunManifest(
                source: .unitreeG1,
                sensorsAndPhysics: configuration,
                visualSensor: visualSensor,
                inspectionVisual: inspectionVisual
            ),
            metallibPath: options.metallib
        ),
        "bundled_g1"
    )
}

private func actions(
    startStep: Int,
    stepCount: Int,
    environmentCount: Int,
    actionCount: Int,
    generator: inout SplitMix64
) -> [Float] {
    var result = [Float](
        repeating: 0,
        count: stepCount * environmentCount * actionCount
    )
    for step in 0..<stepCount {
        let globalStep = startStep + step
        for environment in 0..<environmentCount {
            for joint in 0..<actionCount {
                let phase =
                    0.071 * Double(globalStep) +
                    0.113 * Double(environment) +
                    0.173 * Double(joint)
                let value =
                    0.28 * Float(sin(phase)) +
                    0.04 * generator.signedUnit()
                let index =
                    (step * environmentCount + environment) *
                    actionCount + joint
                result[index] = min(max(value, -1), 1)
            }
        }
    }
    return result
}

private func masks(
    startStep: Int,
    stepCount: Int,
    environmentCount: Int,
    pending: inout [Bool]
) -> [UInt32] {
    var result = [UInt32](
        repeating: 0,
        count: stepCount * environmentCount
    )
    for step in 0..<stepCount {
        let globalStep = startStep + step
        for environment in 0..<environmentCount {
            let requested =
                (step == 0 && pending[environment]) ||
                (
                    globalStep > 0 &&
                    (globalStep + 37 * environment) % 257 == 0
                )
            if requested {
                result[step * environmentCount + environment] = 1
                pending[environment] = false
            }
        }
    }
    return result
}

private func processWindowRequests(
    from context: MetalRoboTaskRolloutContext,
    to window: NumiWindowBridge?,
    loadPolicy: ((URL) throws -> UInt64)? = nil
) throws {
    guard let window else {
        return
    }
    guard !window.isClosed else {
        _ = window.waitForDeliveryDrain(timeout: 5)
        throw NumiWindowError.closed
    }
    func drainPresentationForTransition() throws {
        guard window.waitForDeliveryDrain(timeout: 5) else {
            if window.isClosed { throw NumiWindowError.closed }
            throw MetalRoboTaskRolloutError.native(
                "Numi Window could not retire the displayed frame."
            )
        }
    }
    if let sceneID = window.takeSceneSelection() {
        // Scene and policy changes both rebuild through the same serialized
        // transaction. The current Metal world unwinds before its replacement
        // is created, so robot switching never overlaps two native runtimes.
        try drainPresentationForTransition()
        throw NumiWindowError.reconfigure(NumiWindowPolicySelection(
            choiceID: sceneID,
            policyURL: nil
        ))
    }
    if let training = window.takeTrainingRequest() {
        try drainPresentationForTransition()
        throw NumiWindowError.train(training)
    }
    if let enabled = window.takePendingNativeInspectionEnabled() {
        try context.setInspectionEnabled(enabled)
    }
    if let camera = window.takeCameraControl() {
        try context.setInspectionCamera(
            translation: camera.translation,
            orientation: camera.orientation
        )
        if window.isSimulationPaused && window.acceptsFrames {
            try context.redrawInspection()
            if let frame = try context.acquireInspectionFrame() {
                window.publish(frame: frame, context: context)
            }
        }
    }
    func install(_ url: URL) {
        guard let loadPolicy else {
            window.reportPolicyStatus("policy reload unavailable")
            return
        }
        do {
            let revision = try loadPolicy(url)
            window.reportPolicyInstalled(url, revision: revision)
        } catch {
            // Native policy installation is transactional: a failed load
            // leaves the currently rendered policy intact.
            window.reportPolicyRejected(error)
        }
    }
    let latestRequested = window.takeLatestPolicyReloadRequest()
    if let selected = window.takePolicySelection() {
        try drainPresentationForTransition()
        throw NumiWindowError.reconfigure(selected)
    } else if latestRequested {
        guard let selected = window.selectedPolicy else {
            window.reportPolicyStatus("select a policy first")
            return
        }
        install(selected)
    }
}

private func publishInspectionFrame(
    from context: MetalRoboTaskRolloutContext,
    to window: NumiWindowBridge?,
    loadPolicy: ((URL) throws -> UInt64)? = nil
) throws {
    try processWindowRequests(
        from: context,
        to: window,
        loadPolicy: loadPolicy
    )
    guard let window else { return }
    guard window.acceptsFrames else {
        if window.isClosed {
            throw NumiWindowError.closed
        }
        // Occlusion gates only presentation. Simulation pause is handled by
        // the scheduler before it submits the next native advance.
        return
    }
    guard let frame = try context.acquireInspectionFrame() else {
        return
    }
    window.publish(frame: frame, context: context)
}

@main
private enum TaskRolloutMain {
    private static func windowOptions(
        for choice: NumiWindowSceneChoice,
        preserving baseline: Options,
        defaultPhysicsSubsteps: Int,
        policyOverride: URL? = nil,
        replay: NumiWindowReplaySelection? = nil
    ) throws -> Options {
        var options = try Options(
            arguments: [CommandLine.arguments[0]] + choice.launchArguments,
            validateAtEnd: false
        )
        options.configurePresentation(for: choice)
        options.nativePolicy = false
        options.actionStream = nil
        options.policyPack = policyOverride?.path
        if policyOverride != nil {
            options.actionClip = nil
            options.loopActionClip = false
        }
        // The new world owns its authored clip or an explicitly selected policy.
        options.zeroActions = options.actionClip == nil && options.policyPack == nil
        options.inspectionWidth = baseline.inspectionWidth
        options.inspectionHeight = baseline.inspectionHeight
        options.metallib = baseline.metallib
        options.environments = baseline.environments
        options.steps = baseline.steps
        options.repeats = baseline.repeats
        options.chunk = baseline.chunk
        options.velocityIterations = baseline.velocityIterations
        options.finalVelocityIterations = baseline.finalVelocityIterations
        options.seed = baseline.seed
        if let replay {
            options.actionClip = replay.actionClip.path
            options.loopActionClip = false
            options.zeroActions = false
            options.seed = replay.seed
            options.replayPauseControl = replay.control
            options.replaySelection = replay
            options.replayBackend = replay.physicsBackend ?? "legacy"
        }
        if !options.hasAuthoredPhysicsSubsteps {
            options.physicsSubsteps = defaultPhysicsSubsteps
        }
        try options.validate()
        return options
    }

    private struct WindowTrainingResult {
        let runDirectory: URL
        let deploymentPolicy: URL?
        let selection: String
    }

    private static func trainingProgressSummary(
        in runDirectory: URL,
        updates: Int
    ) -> String? {
        let log = runDirectory.appendingPathComponent("stderr.log")
        guard let contents = try? String(contentsOf: log, encoding: .utf8),
              let line = contents.split(separator: "\n").last(where: {
                  $0.hasPrefix("update=")
              })
        else { return nil }
        var fields: [String: String] = [:]
        for token in line.split(separator: " ") {
            let pair = token.split(separator: "=", maxSplits: 1)
            if pair.count == 2 {
                fields[String(pair[0])] = String(pair[1])
            }
        }
        let update = fields["update"] ?? "?"
        let reward = fields["reward"].map { " · reward \($0)" } ?? ""
        return "training update \(update)/\(updates)\(reward)"
    }

    private static func runTraining(
        _ request: NumiWindowTrainingRequest,
        window: NumiWindowBridge
    ) throws -> WindowTrainingResult {
        let fileManager = FileManager.default
        let inheritedEnvironment = ProcessInfo.processInfo.environment
        let workspace = URL(
            fileURLWithPath: inheritedEnvironment["NUMI_WORKSPACE_ROOT"] ??
                fileManager.currentDirectoryPath,
            isDirectory: true
        )
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
            .replacingOccurrences(of: "-", with: "")
        let safeTask = request.taskID.map {
            $0.isLetter || $0.isNumber || $0 == "-" ? $0 : "-"
        }
        let runDirectory = workspace
            .appendingPathComponent(".numi/runs", isDirectory: true)
            .appendingPathComponent(
                "window-train-\(stamp)-\(String(safeTask))-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString.prefix(8))",
                isDirectory: true
            )
        try fileManager.createDirectory(
            at: runDirectory,
            withIntermediateDirectories: true
        )

        var arguments = ["train"] + request.trainingArguments
        arguments += [
            "--envs", String(request.environments),
            "--steps", String(request.stepsPerUpdate),
            "--updates", String(request.updates),
            "--chunk", String(request.chunk),
            "--seed", String(request.seed),
            "--minimum-difficulty-band",
            String(request.minimumDifficultyBand),
            "--maximum-difficulty-band",
            String(request.maximumDifficultyBand),
            "--checkpoint-directory",
            runDirectory.appendingPathComponent("checkpoints").path,
            "--checkpoint-interval", String(request.checkpointInterval),
        ]
        if let startingPolicyURL = request.startingPolicyURL {
            arguments += ["--policy-pack", startingPolicyURL.path]
        } else {
            let identifier = "numi_window_\(request.robotID)_\(request.taskID)"
                .replacingOccurrences(of: "-", with: "_")
            arguments += ["--initialize-policy", identifier]
        }

        var environment = inheritedEnvironment
        environment["NUMI_RUN_DIR"] = runDirectory.path
        environment["NUMI_BUILD_DIR"] = environment["NUMI_WINDOW_BUILD_DIR"] ??
            workspace.appendingPathComponent(".numi/build/window").path
        environment["NUMI_SELECTION_ENVS"] = String(
            min(32, request.environments)
        )
        let process = Process()
        let dispatcher = environment["NUMI_LAB_ROOT"].map {
            URL(fileURLWithPath: $0).appendingPathComponent("tools/numi")
        }
        if let dispatcher, fileManager.isExecutableFile(atPath: dispatcher.path) {
            process.executableURL = dispatcher
        } else {
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            arguments.insert("numi", at: 0)
        }
        process.arguments = arguments
        process.environment = environment
        process.currentDirectoryURL = workspace
        let stdoutURL = runDirectory.appendingPathComponent("stdout.log")
        let stderrURL = runDirectory.appendingPathComponent("stderr.log")
        guard fileManager.createFile(
                  atPath: stdoutURL.path,
                  contents: nil
              ),
              fileManager.createFile(
                  atPath: stderrURL.path,
                  contents: nil
              ),
              let stdout = try? FileHandle(forWritingTo: stdoutURL),
              let stderr = try? FileHandle(forWritingTo: stderrURL)
        else {
            throw MetalRoboTaskRolloutError.native(
                "training log files could not be created"
            )
        }
        defer {
            try? stdout.close()
            try? stderr.close()
        }
        process.standardOutput = stdout
        process.standardError = stderr
        window.reportTrainingStatus(
            "training started · \(request.taskName) · artifacts \(runDirectory.lastPathComponent)",
            active: true,
            artifactsURL: runDirectory
        )
        let completion = try NumiChildProcess(launching: process)
        var lastSummary: String?
        while process.isRunning {
            if window.isClosed {
                process.terminate()
                break
            }
            if let summary = trainingProgressSummary(
                in: runDirectory,
                updates: request.updates
            ), summary != lastSummary {
                lastSummary = summary
                window.reportTrainingStatus(summary, active: true)
            }
            if completion.wait(for: .milliseconds(500)) { break }
        }
        completion.wait()
        guard process.terminationStatus == 0 else {
            throw MetalRoboTaskRolloutError.native(
                "training exited with status \(process.terminationStatus); artifacts: \(runDirectory.path)"
            )
        }
        let deployment = runDirectory.appendingPathComponent(
            "deployment.policypack"
        )
        var deploymentPolicy: URL?
        var selection = "experiment complete · review physical results"
        let selectionURL = runDirectory.appendingPathComponent(
            "selection/selection.json"
        )
        if let data = try? Data(contentsOf: selectionURL),
           let object = try? JSONSerialization.jsonObject(with: data)
                as? [String: Any],
           let selected = object["selected"] as? String {
            let evidenceName: String
            if selected == "candidate",
               let label = object["selected_candidate_label"] as? String {
                evidenceName = label
            } else {
                evidenceName = "incumbent"
            }
            let evidenceURL = runDirectory
                .appendingPathComponent("selection", isDirectory: true)
                .appendingPathComponent("\(evidenceName).evidence.json")
            var physicallyQualified = false
            if let evidenceData = try? Data(contentsOf: evidenceURL),
               let evidence = try? JSONSerialization.jsonObject(
                    with: evidenceData
               ) as? [String: Any] {
                let failedSteps = (evidence["failed_environment_steps"]
                    as? NSNumber)?.intValue ?? Int.max
                let balanceFailures =
                    (evidence["height_or_tilt_termination_count"]
                        as? NSNumber)?.intValue ?? Int.max
                let meanTilt = (evidence["mean_tilt"]
                    as? NSNumber)?.doubleValue ?? .infinity
                let cleanHorizon =
                    (evidence["clean_horizon_environment_rate"]
                        as? NSNumber)?.doubleValue ?? 0
                let minimumHeight = (evidence[
                    "minimum_root_height_by_environment"
                ] as? [NSNumber])?.map(\.doubleValue).min() ?? 0
                physicallyQualified = failedSteps == 0 &&
                    balanceFailures == 0 && meanTilt <= 0.35 &&
                    cleanHorizon >= 0.5 && minimumHeight >= 0.55
            }
            if physicallyQualified,
               fileManager.fileExists(atPath: deployment.path) {
                deploymentPolicy = deployment
                selection = selected == "candidate"
                    ? "new policy passed balance qualification"
                    : "starting policy passed balance qualification"
            } else {
                selection =
                    "experiment complete · policy still falls · not loaded"
            }
        }
        return WindowTrainingResult(
            runDirectory: runDirectory,
            deploymentPolicy: deploymentPolicy,
            selection: selection
        )
    }

    private static func run(
        options: Options,
        window: NumiWindowBridge?,
        onFirstPresented: ((NumiWindowPolicyContract) -> Void)? = nil,
        onRestartPresented: (() -> Void)? = nil,
        onReplayCheckpoint: ((Int, [Float]) throws -> Void)? = nil
    ) throws {
            guard window?.isClosed != true else {
                throw NumiWindowError.closed
            }
            let (context, worldSource) =
                try makeContext(options: options)
            if numiWindowAppResources() != nil &&
                options.velocityIterations == Options.defaultVelocityIterations &&
                options.finalVelocityIterations == Options.defaultFinalVelocityIterations &&
                options.replayBackend != "metal-general" &&
                (options.replayBackend == "cpu-serial-arm" || options.replayBackend == "metal-compact-articulation" ||
                 ProcessInfo.processInfo.environment["NUMI_MAC_GENERAL_ARTICULATION"] != "1") {
                try context.preferCompactArticulation()
                if options.replayBackend == nil || options.replayBackend == "cpu-serial-arm", let pack = options.worldPack,
                   let settings = try? NumiRobotProject.read(from: URL(fileURLWithPath: pack).deletingLastPathComponent()),
                   settings.source_format == "mjcf", settings.profile == nil {
                    try context.preferSerialArm()
                }
            }
            guard window?.isClosed != true else {
                throw NumiWindowError.closed
            }
            let visualObservationEnabled =
                context.visualSceneFingerprint != 0
            let activeContract = NumiWindowPolicyContract(
                version: 1,
                worldFingerprint: context.layout.worldFingerprint,
                taskFingerprint: context.layout.taskFingerprint,
                observationFingerprint:
                    context.layout.observationFingerprint,
                actionFingerprint: context.layout.actionFingerprint
            )
            if options.motionFeatureTrace != nil &&
                context.layout.motionFeatureCount == 0 {
                throw MetalRoboTaskRolloutError.invalidShape(
                    "--motion-feature-trace requires a compiled task motion program."
                )
            }
            let needsStateTrace = options.stateTrace != nil || options.captureDirectory != nil
            var stateReadbackEnabled = needsStateTrace
            if stateReadbackEnabled { try context.setStateReadback(true) }
            if options.driveEffortTrace != nil { try context.setCompactDriveReadback(true) }
            let streamedActions: [Float]? = try options.actionStream.map {
                let layout = context.layout
                let stepEnvironments = options.environments
                    .multipliedReportingOverflow(by: options.steps)
                let samples = stepEnvironments.partialValue
                    .multipliedReportingOverflow(by: options.repeats)
                let elements = samples.partialValue
                    .multipliedReportingOverflow(by: layout.actionCount)
                guard !stepEnvironments.overflow,
                      !samples.overflow,
                      !elements.overflow
                else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "--action-stream dimensions overflow Int."
                    )
                }
                return try readActionStream(
                    path: $0,
                    expectedCount: elements.partialValue
                )
            }
            let actionClip = try options.actionClip.map { path in
                let width = context.layout.actionCount
                var actions = try readActionClip(path: path, actionCount: width)
                if let replay = options.replaySelection {
                    guard replay.actionCount == width, replay.control <= actions.count / width else {
                        throw MetalRoboTaskRolloutError.invalidShape("Replay action layout does not match the project.")
                    }
                    if let branch = replay.branch, (0..<width).contains(branch.index) {
                        for index in stride(from: replay.control * width + branch.index,
                                            to: actions.count, by: width) {
                            actions[index] = branch.value
                        }
                    }
                }
                return actions
            }
            let clipStepCount = actionClip.map { $0.count / context.layout.actionCount }
            if let pauseControl = options.replayPauseControl,
               window == nil || pauseControl > (clipStepCount ?? 0) {
                throw MetalRoboTaskRolloutError.invalidShape(
                    "The replay checkpoint must be within an action clip in the viewer."
                )
            }
            var usesCompiledPolicy =
                options.nativePolicy || options.policyPack != nil
            if let policyPack = options.policyPack {
                try context.loadPolicy(
                    at: URL(fileURLWithPath: policyPack)
                )
            } else if options.nativePolicy {
                let layout = context.layout
                let hiddenCount = 64
                try context.setPolicy(
                    MetalRoboPolicyPack(
                        id: "native_rollout_zero_policy",
                        revision: 7,
                        contractVersion: 1,
                        worldFingerprint: layout.worldFingerprint,
                        taskFingerprint: layout.taskFingerprint,
                        observationFingerprint:
                            layout.observationFingerprint,
                        actionFingerprint: layout.actionFingerprint,
                        layers: [
                            .init(
                                inputCount:
                                    layout.actorObservationCount,
                                outputCount: hiddenCount,
                                activation: .tanh,
                                weights: [Float](
                                    repeating: 0,
                                    count:
                                        layout.actorObservationCount *
                                        hiddenCount
                                ),
                                bias: [Float](
                                    repeating: 0,
                                    count: hiddenCount
                                )
                            ),
                            .init(
                                inputCount: hiddenCount,
                                outputCount: layout.actionCount,
                                activation: .identity,
                                weights: [Float](
                                    repeating: 0,
                                    count:
                                        hiddenCount *
                                        layout.actionCount
                                ),
                                bias: [Float](
                                    repeating: 0,
                                    count: layout.actionCount
                                )
                            ),
                        ],
                        criticLayers: [
                            .init(
                                inputCount:
                                    layout.criticObservationCount,
                                outputCount: hiddenCount,
                                activation: .elu,
                                weights: [Float](
                                    repeating: 0,
                                    count:
                                        layout.criticObservationCount *
                                        hiddenCount
                                ),
                                bias: [Float](
                                    repeating: 0,
                                    count: hiddenCount
                                )
                            ),
                            .init(
                                inputCount: hiddenCount,
                                outputCount: 1,
                                activation: .identity,
                                weights: [Float](
                                    repeating: 0,
                                    count: hiddenCount
                                ),
                                bias: [0]
                            ),
                        ],
                        actionLogStandardDeviation: [Float](
                            repeating: -2,
                            count: layout.actionCount
                        )
                    )
                )
            }
            var installedPolicyRevision: UInt64 = 0
            if usesCompiledPolicy {
                _ = try context.advanceWithPolicy(
                    resetMasks: [UInt32](
                        repeating: 0,
                        count: options.environments
                    ),
                    controlStepCount: 1
                )
                // Policy warm-up validates the resident inference path but is
                // not an authored task reset. Do not expose this transient
                // pose as the window's first successful configuration frame.
                try processWindowRequests(
                    from: context,
                    to: window,
                    loadPolicy: { url in
                            try context.loadPolicy(
                                at: url
                            )
                            usesCompiledPolicy = true
                            installedPolicyRevision =
                                context.installedPolicyRevision
                            return installedPolicyRevision
                    }
                )
                let revisions = try context.transitions(
                    controlStepCount: 1
                ).map(\.policyRevision)
                guard let revision = revisions.first,
                      revision != 0,
                      revisions.allSatisfy({ $0 == revision })
                else {
                    throw MetalRoboTaskRolloutError.native(
                        "Native policy revision was not attached to transitions."
                    )
                }
                installedPolicyRevision = revision
                let policyLogProbabilities =
                    try context.policyLogProbabilities(
                        controlStepCount: 1
                    )
                let policyValues =
                    try context.policyValues(
                        controlStepCount: 1
                    )
                let policyLatents =
                    try context.policyLatents(
                        controlStepCount: 1
                    )
                guard
                    policyLogProbabilities
                        .allSatisfy(\.isFinite),
                    policyValues.allSatisfy(\.isFinite),
                    policyLatents.allSatisfy(\.isFinite)
                else {
                    throw MetalRoboTaskRolloutError.native(
                        "Native policy produced non-finite PPO records."
                    )
                }
                if options.nativePolicy {
                    let currentLayout = context.layout
                    let logStandardDeviation = -2.0
                    let standardDeviation =
                        Foundation.exp(logStandardDeviation)
                    let halfLogTwoPi =
                        0.5 * Foundation.log(2 * Double.pi)
                    for environment in 0..<options.environments {
                        var expected = 0.0
                        let base =
                            environment *
                            currentLayout.actionCount
                        for action in
                            0..<currentLayout.actionCount
                        {
                            let latent = Double(
                                policyLatents[base + action]
                            )
                            let normal =
                                latent / standardDeviation
                            let gaussian =
                                -0.5 * normal * normal -
                                logStandardDeviation -
                                halfLogTwoPi
                            expected += gaussian
                        }
                        guard abs(
                            expected -
                            Double(
                                policyLogProbabilities[
                                    environment
                                ]
                            )
                        ) < 2.0e-3,
                              abs(policyValues[environment]) <
                                  1.0e-6
                        else {
                            throw MetalRoboTaskRolloutError.native(
                                "Native stochastic-policy record disagrees with the reference distribution."
                            )
                        }
                    }
                }
            } else {
                _ = try context.advance(
                    normalizedActions: [Float](
                        repeating: 0,
                        count:
                            options.environments *
                            context.layout.actionCount
                    ),
                    resetMasks: [UInt32](
                        repeating: 0,
                        count: options.environments
                    ),
                    controlStepCount: 1
                )
                try processWindowRequests(
                    from: context,
                    to: window,
                    loadPolicy: { url in
                            try context.loadPolicy(
                                at: url
                            )
                            usesCompiledPolicy = true
                            installedPolicyRevision =
                                context.installedPolicyRevision
                            return installedPolicyRevision
                    }
                )
            }
            try context.reset(seed: options.seed)
            let baseline = context.layout
            var generator = SplitMix64(seed: options.seed)
            var pending = [Bool](
                // A newly initialized resident world contains model defaults,
                // not the task's authored reset distribution. Publish an
                // explicit reset on the first control step just as training
                // does; otherwise aerial and recovery tasks begin from stale
                // model poses until the first periodic reset.
                repeating: options.scheduledResets,
                count: options.environments
            )
            var globalStep = 0
            var totalResets = 0
            var maximumContacts = 0
            var maximumManifolds = 0
            var stageHighWater: [String: Int] = [:]
            var failedSteps = 0
            var policySampleCount = 0
            var transitionCount = 0
            var minimumDifficultyBand = UInt32.max
            var maximumDifficultyBand: UInt32 = 0
            var terminationCount = 0
            var rewardSum = 0.0
            var trackingSum = 0.0
            var rootHeightSum = 0.0
            var tiltSum = 0.0
            var maximumRootHeight = 0.0
            var maximumTilt = 0.0
            var standingStepCount = 0
            var restoredStepCount = 0
            var recoveryBraceStepCount = 0
            var trunkClearStepCount = 0
            var footSupportStepCount = 0
            var supportTransferStepCount = 0
            var recoveryRiseStepCount = 0
            var quietStandStepCount = 0
            var transitionCountByDifficultyBand: [UInt32: Int] = [:]
            var rootHeightSumByDifficultyBand: [UInt32: Double] = [:]
            var tiltSumByDifficultyBand: [UInt32: Double] = [:]
            var recoveryPhaseCountsByDifficultyBand:
                [UInt32: [String: Int]] = [:]
            var taskRewardSum = 0.0
            var baseRewardSum = 0.0
            var jointVelocityRewardSum = 0.0
            var jointAccelerationRewardSum = 0.0
            var controlRewardSum = 0.0
            var postureRewardSum = 0.0
            var energyRewardSum = 0.0
            var contactRewardSum = 0.0
            var dodgeLinkClearanceRewardSum = 0.0
            var dodgeEvasionRewardSum = 0.0
            var dodgeMissRewardSum = 0.0
            var dodgeSafeStillnessRewardSum = 0.0
            var dodgeSafeActionRateRewardSum = 0.0
            var dodgeCBFCorrectionRewardSum = 0.0
            var dodgeCBFBufferRewardSum = 0.0
            var dodgePredictedClearanceRewardSum = 0.0
            let reportsDodgeRewardBreakdown =
                options.worldPack == nil && options.urdf == nil &&
                options.unitreeG1Task == .ballDodge
            var terminationReasonCounts: [String: Int] = [:]
            var terminationCountByEnvironment = [Int](
                repeating: 0,
                count: options.environments
            )
            var transitionCountByEnvironment = [Int](
                repeating: 0,
                count: options.environments
            )
            var trackingSumByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var rootHeightSumByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var minimumRootHeightByEnvironment = [Double](
                repeating: .infinity,
                count: options.environments
            )
            var tiltSumByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var maximumTiltByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var physicsErrorCountByEnvironment = [Int](
                repeating: 0,
                count: options.environments
            )
            var initialForwardPositionByEnvironment = [Double](
                repeating: .nan,
                count: options.environments
            )
            var maximumForwardProgressByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var finalForwardProgressByEnvironment = [Double](
                repeating: 0.0,
                count: options.environments
            )
            var footSupportStepCountByEnvironment = [Int](
                repeating: 0,
                count: options.environments
            )
            var initialPelvisHeightByEnvironment = [Double](
                repeating: .nan,
                count: options.environments
            )
            var minimumPelvisHeightByEnvironment = [Double](
                repeating: .infinity,
                count: options.environments
            )
            var finalPelvisHeightByEnvironment = [Double](
                repeating: .nan,
                count: options.environments
            )
            var initialKneeFlexionByEnvironment = [Double](
                repeating: .nan,
                count: options.environments
            )
            var maximumLeftKneeFlexionByEnvironment = [Double](
                repeating: -.infinity,
                count: options.environments
            )
            var maximumRightKneeFlexionByEnvironment = [Double](
                repeating: -.infinity,
                count: options.environments
            )
            var finalKneeFlexionByEnvironment = [Double](
                repeating: .nan,
                count: options.environments
            )
            var tracedFootSupportStepCount = 0
            var tracedInitialPelvisHeight: Double?
            var tracedMinimumPelvisHeight = Double.infinity
            var tracedFinalPelvisHeight: Double?
            var tracedInitialKneeFlexion: Double?
            var tracedMaximumLeftKneeFlexion = -Double.infinity
            var tracedMaximumRightKneeFlexion = -Double.infinity
            var tracedFinalKneeFlexion: Double?
            let impactSpheres =
                options.unitreeG1Task == .ballDodge &&
                options.dynamicSpheres.isEmpty
                ? MetalRoboDynamicSphere.g1BallDodgeDefaults
                : options.unitreeG1Task == .ballDisturbanceRecovery &&
                options.dynamicSpheres.isEmpty
                ? MetalRoboDynamicSphere.g1BallRecoveryDefaults
                : options.dynamicSpheres
            let supportsG1SquatEvidence =
                options.stateTrace != nil &&
                (options.unitreeG1Task == .supineGetUpDiscovery ||
                 options.unitreeG1Task == .developmentalRecovery) &&
                options.worldPack == nil && options.urdf == nil
            let supportsG1ForwardEvidence =
                options.stateTrace != nil &&
                (options.unitreeG1Task == .velocity ||
                 options.unitreeG1Task == .adultLocomotion ||
                 options.unitreeG1Task == .g1LegsLocomotion) &&
                options.worldPack == nil && options.urdf == nil
            var impactTouches = [Int](
                repeating: 0,
                count: impactSpheres.count
            )
            var impactContacts = impactTouches
            var impactRecoveries = impactTouches
            var impactMisses = impactTouches
            var impactActiveSteps = impactTouches
            var impactPeakTilt = [Double](
                repeating: 0.0,
                count: impactSpheres.count
            )
            var impactMinimumHeight = [Double](
                repeating: .infinity,
                count: impactSpheres.count
            )
            var impactSequenceEnabledSteps = 0
            var policyRolloutFingerprint:
                UInt64 = 1_469_598_103_934_665_603
            let outcomeSchema = context.outcomeSchema
            var outcomeTraceData = Data()
            var observationTraceData = Data()
            var driveEffortTraceData = Data()
            var outcomeSums = [Double](
                repeating: 0,
                count: outcomeSchema.count
            )
            var outcomeSampleCount = 0
            var collectedPolicyBatches:
                [MetalRoboPolicyRolloutBatch] = []
            var stateTraceLines: [String] = []
            if options.stateTrace != nil {
                let traceLayout = context.layout
                stateTraceLines.append(
                    "# step nq=\(traceLayout.configurationCount) " +
                    "scene_bodies=\(traceLayout.sceneBodyCount) " +
                    "scene_stride=13 timestep=0.02 " +
                    "environment=\(options.stateTraceEnvironment)"
                )
            }
            var contactTraceLines = [
                "tick\tactive_contacts\tpeak_normal_force_n\tbody_a\tbody_b",
            ]
            var contactForceTraceLines = [
                "tick\tselected_body\tother_body\tworld_force_x_n\tworld_force_y_n\tworld_force_z_n\tnormal_force_n",
            ]
            var motionFeatureTraceLines: [String] = []
            if options.motionFeatureTrace != nil {
                let traceLayout = context.layout
                motionFeatureTraceLines.append(
                    "# step feature_count=\(traceLayout.motionFeatureCount) " +
                    "contract=anchor_relative_body_com_position_xyz_plus_rotation6d " +
                    "environment=\(options.motionFeatureTraceEnvironment)"
                )
            }
            let captureDirectory = options.captureDirectory.map {
                URL(fileURLWithPath: $0, isDirectory: true)
            }
            if let captureDirectory {
                try FileManager.default.createDirectory(
                    at: captureDirectory,
                    withIntermediateDirectories: true
                )
            }
            let clock = ContinuousClock()
            let start = clock.now
            // A live window is a presentation sidecar, not a rollout
            // collector. Keep its hot loop free of the training-only policy,
            // transition, outcome and status readbacks below. Those materialize
            // large Swift arrays every chunk and can keep unified memory and
            // the GPU saturated for the entire million-step preview.
            let interactivePreview = window != nil &&
                options.rolloutPack == nil &&
                options.stateTrace == nil &&
                options.outcomeTrace == nil &&
                options.observationTrace == nil &&
                options.driveEffortTrace == nil &&
                options.contactTrace == nil &&
                options.contactForceTrace == nil &&
                options.motionFeatureTrace == nil &&
                options.captureDirectory == nil &&
                !options.verbose
            var firstPreviewFrameHeld = false
            var restartAwaitingPresentation = false
            var previewRecovery = NumiPreviewRecovery()
            var nextStateSample = 0.0
            var contactReadbackEnabled = false
            let profilePlayback = interactivePreview &&
                ProcessInfo.processInfo.environment["NUMI_MAC_PROFILE_PLAYBACK"] == "1"
            var playbackSteps: Int64 = 0
            var previewDeadline: Double?
            var playbackStart: (wall: Double, presented: UInt64, steps: Int64)?

            var repeatElapsedSeconds: [Double] = []
            if options.replayEachRepeat && window != nil {
                throw MetalRoboTaskRolloutError.invalidShape(
                    "--replay-each-repeat requires a headless rollout."
                )
            }
            for repeatIndex in 0..<options.repeats {
                if options.replayEachRepeat && repeatIndex != 0 {
                    try context.reset(seed: options.seed)
                    globalStep = 0
                }
                let repeatStart = clock.now
                var completed = 0
                while completed < options.steps {
                    try processWindowRequests(
                        from: context,
                        to: window,
                        loadPolicy: { url in
                            try context.loadPolicy(at: url)
                            usesCompiledPolicy = true
                            installedPolicyRevision =
                                context.installedPolicyRevision
                            return installedPolicyRevision
                        }
                    )
                    if let window, window.takeRestartRequest() ||
                        (interactivePreview && previewRecovery.consecutiveFailures == 0 &&
                         options.loopActionClip && !usesCompiledPolicy &&
                         !window.isSimulationPaused && globalStep >= (clipStepCount ?? Int.max)) {
                        guard interactivePreview, streamedActions == nil else {
                            window.reportPolicyStatus("Restart is unavailable during this run")
                            continue
                        }
                        guard window.waitForDeliveryDrain(timeout: 5) else {
                            if window.isClosed { throw NumiWindowError.closed }
                            throw MetalRoboTaskRolloutError.native(
                                "The previous frame did not finish before restart."
                            )
                        }
                        try context.reset(seed: options.seed)
                        generator = SplitMix64(seed: options.seed)
                        pending = [Bool](repeating: options.scheduledResets,
                                         count: options.environments)
                        globalStep = 0
                        completed = 0
                        previewRecovery = NumiPreviewRecovery()
                        previewDeadline = nil
                        restartAwaitingPresentation = onRestartPresented != nil
                    }
                    let singleStep = window?.takeStepRequest() == true
                    if window?.isSimulationPaused == true && !singleStep {
                        previewDeadline = nil
                        window?.waitWhileSimulationPaused()
                        continue
                    }
                    let batchLimit = min(singleStep ? 1 : options.chunk, options.steps - completed)
                    let clipRemaining = window == nil ? nil : clipStepCount.map { $0 - globalStep }
                    let clipLimit = if let clipRemaining, clipRemaining > 0 {
                        min(batchLimit, clipRemaining)
                    } else {
                        batchLimit
                    }
                    let checkpointRemaining = options.replayPauseControl.map { $0 - globalStep }
                    let stepCount = if let checkpointRemaining, checkpointRemaining > 0 {
                        min(clipLimit, checkpointRemaining)
                    } else {
                        clipLimit
                    }
                    let reachesCheckpoint = checkpointRemaining == stepCount
                    let endsClip = !usesCompiledPolicy && clipRemaining == stepCount
                    let now = CFAbsoluteTimeGetCurrent()
                    let sampleState = reachesCheckpoint || endsClip || (window?.wantsStateSamples == true &&
                        (singleStep || now >= nextStateSample))
                    if stateReadbackEnabled != (needsStateTrace || sampleState) {
                        stateReadbackEnabled = needsStateTrace || sampleState
                        try context.setStateReadback(stateReadbackEnabled)
                    }
                    let sampleContacts = options.contactTrace != nil || options.contactForceTrace != nil ||
                        (sampleState && options.environments == 1)
                    if contactReadbackEnabled != sampleContacts {
                        try context.setContactReadback(sampleContacts)
                        contactReadbackEnabled = sampleContacts
                    }
                    let presentationBeforeAdvance =
                        window?.presentationCount ?? 0
                    // The window rollout occupies one long-lived GCD block.
                    // Drain Objective-C and Metal autoreleased temporaries at
                    // every explicit submission/publication boundary instead
                    // of retaining them for the million-step preview.
                    try autoreleasepool {
                    let previewChunkStart = interactivePreview
                        ? ProcessInfo.processInfo.systemUptime
                        : 0
                    let resetBatch = options.scheduledResets
                        ? masks(
                            startStep: globalStep,
                            stepCount: stepCount,
                            environmentCount: options.environments,
                            pending: &pending
                        )
                        : []
                    let advance: MetalRoboTaskRolloutAdvance
                    if usesCompiledPolicy {
                        advance = try context.advanceWithPolicy(
                            resetMasks: resetBatch,
                            controlStepCount: stepCount,
                            policyRevision:
                                installedPolicyRevision,
                            evaluateFinalPolicy:
                                options.rolloutPack != nil &&
                                repeatIndex + 1 ==
                                    options.repeats &&
                                completed + stepCount ==
                                    options.steps
                        )
                    } else {
                        let actionBatch: [Float]
                        if let streamedActions {
                            let actionCount = context.layout.actionCount
                            let start = globalStep * options.environments *
                                actionCount
                            let end = start + stepCount *
                                options.environments * actionCount
                            actionBatch = Array(streamedActions[start..<end])
                        } else if let actionClip {
                            let width = context.layout.actionCount
                            let frameCount = actionClip.count / width
                            if options.environments == 1 && globalStep + stepCount <= frameCount {
                                let start = globalStep * width
                                let end = start + stepCount * width
                                actionBatch = Array(actionClip[start..<end])
                            } else {
                                var batch: [Float] = []
                                batch.reserveCapacity(stepCount * options.environments * width)
                                for step in 0..<stepCount {
                                    let start = min(globalStep + step, frameCount - 1) * width
                                    let row = actionClip[start..<(start + width)]
                                    for _ in 0..<options.environments {
                                        batch.append(contentsOf: row)
                                    }
                                }
                                actionBatch = batch
                            }
                        } else if options.zeroActions {
                            actionBatch = [Float](
                                repeating: 0,
                                count:
                                    stepCount *
                                    options.environments *
                                    context.layout.actionCount
                            )
                        } else {
                            actionBatch = actions(
                                startStep: globalStep,
                                stepCount: stepCount,
                                environmentCount:
                                    options.environments,
                                actionCount:
                                    context.layout.actionCount,
                                generator: &generator
                            )
                        }
                        advance = try context.advance(
                            normalizedActions: actionBatch,
                            resetMasks: resetBatch,
                            controlStepCount: stepCount,
                            policyRevision: 1
                        )
                    }
                    let accepted = advance.firstGPUStatusCode == 0 && advance.failedEnvironmentSteps == 0
                    let contactSample: MetalRoboTaskContactSample?
                    if accepted && (options.contactTrace != nil || (sampleState && options.environments == 1)) {
                        if options.contactTrace != nil {
                            contactSample = try context.contactSample(body: options.contactBody)
                        } else {
                            contactSample = try? context.contactSample()
                        }
                    } else {
                        contactSample = nil
                    }
                    if options.contactTrace != nil, let sample = contactSample {
                        let fields = [
                            String(globalStep + stepCount), String(sample.active),
                            String(sample.peakNormalForce), sample.bodyA ?? "", sample.bodyB ?? "",
                        ]
                        contactTraceLines.append(fields.joined(separator: "\t"))
                    }
                    if accepted, options.contactForceTrace != nil, let body = options.contactBody {
                        let tick = String(globalStep + stepCount)
                        let forces = try context.contactForces(on: body)
                        if forces.isEmpty {
                            contactForceTraceLines.append([tick, body, "", "0", "0", "0", "0"].joined(separator: "\t"))
                        }
                        for contact in forces {
                            let force = contact.worldForceNewtons
                            let fields = [
                                tick, body, contact.otherBody,
                                String(force.x), String(force.y), String(force.z), String(contact.normalForceNewtons),
                            ]
                            contactForceTraceLines.append(fields.joined(separator: "\t"))
                        }
                    }
                    if sampleState, accepted, let window {
                        let q = Array(try context.finalConfiguration().prefix(context.layout.configurationCount))
                        let scene = Array(try context.finalSceneStates().prefix(3))
                        window.reportStateSample(
                            step: globalStep + stepCount, q: q,
                            contact: contactSample, position: scene
                        )
                        nextStateSample = now + 0.2
                    }
                    let failedPreview = interactivePreview && !accepted
                    if !failedPreview {
                        try publishInspectionFrame(
                            from: context,
                            to: window,
                            loadPolicy: { url in
                                try context.loadPolicy(at: url)
                                usesCompiledPolicy = true
                                installedPolicyRevision = context.installedPolicyRevision
                                return installedPolicyRevision
                            }
                        )
                    }
                    if interactivePreview && !firstPreviewFrameHeld && !failedPreview {
                        // A configuration becomes current only after the
                        // drawable command buffer for its authored reset frame
                        // completes. Queue submission or an arbitrary sleep is
                        // not evidence that the user can see the new world.
                        guard window?.waitForPresentation(
                            after: presentationBeforeAdvance,
                            timeout: 5
                        ) == true else {
                            throw MetalRoboTaskRolloutError.native(
                                "Numi Window did not present its first frame."
                            )
                        }
                        firstPreviewFrameHeld = true
                        onFirstPresented?(activeContract)
                    }
                    if restartAwaitingPresentation {
                        guard advance.firstGPUStatusCode == 0,
                              advance.failedEnvironmentSteps == 0,
                              window?.waitForPresentation(
                                after: presentationBeforeAdvance, timeout: 5
                              ) == true else {
                            throw MetalRoboTaskRolloutError.native(
                                "The restarted simulation did not present an accepted frame."
                            )
                        }
                        restartAwaitingPresentation = false
                        onRestartPresented?()
                    }
                    if interactivePreview {
                        if failedPreview {
                            failedSteps += advance.failedEnvironmentSteps
                            let failedTick = advance.firstFailingControlStep < UInt32(stepCount)
                                ? globalStep + Int(advance.firstFailingControlStep) + 1 : globalStep + 1
                            let detail = "Physics status \(advance.firstGPUStatusCode) at tick \(failedTick)"
                            if previewRecovery.canRetryFailure() {
                                if advance.firstFailingEnvironment < UInt32(pending.count) {
                                    pending[Int(advance.firstFailingEnvironment)] = true
                                } else {
                                    pending = [Bool](repeating: true, count: pending.count)
                                }
                                window?.reportPolicyStatus("\(detail) · retrying")
                            } else {
                                guard firstPreviewFrameHeld else {
                                    throw MetalRoboTaskRolloutError.native(detail)
                                }
                                window?.pauseAfterPhysicsFailure("\(detail) · paused")
                            }
                        } else if previewRecovery.didAcceptStep() {
                            window?.reportPolicyStatus("Physics recovered")
                        }
                        totalResets += advance.hostRequestedResets
                        maximumContacts = max(
                            maximumContacts,
                            advance.maximumActiveContacts
                        )
                        maximumManifolds = max(
                            maximumManifolds,
                            advance.maximumManifolds
                        )
                        completed += stepCount
                        globalStep += stepCount
                        if accepted && reachesCheckpoint {
                            window?.pauseAfterReplay(at: globalStep)
                            if let onReplayCheckpoint {
                                guard window?.waitForPresentation(after: presentationBeforeAdvance, timeout: 5) == true
                                else { throw MetalRoboTaskRolloutError.native("The replay checkpoint did not present.") }
                                try onReplayCheckpoint(globalStep,
                                    context.finalConfiguration() + context.finalSceneStates())
                            }
                        } else if endsClip && !options.loopActionClip && accepted {
                            window?.pauseAfterReplay()
                        }

                        // Match simulated time to wall time. Rendering already
                        // drops stale frames transactionally, but without this
                        // pacing the hidden physics loop still monopolizes the
                        // shared Apple GPU and can destabilize WindowServer.
                        if singleStep {
                            previewDeadline = nil
                        } else {
                            let duration = Double(stepCount) * 0.02
                            // Carry short scheduling delays across chunks. Bound
                            // catch-up so a stalled render cannot cause a long burst.
                            let start = max(previewDeadline ?? previewChunkStart, previewChunkStart - duration)
                            let deadline = start + duration
                            previewDeadline = deadline
                            let remaining = deadline - ProcessInfo.processInfo.systemUptime
                            if remaining > 0 { Thread.sleep(forTimeInterval: remaining) }
                        }
                        if profilePlayback, let window {
                            playbackSteps += Int64(stepCount)
                            let now = ProcessInfo.processInfo.systemUptime
                            let presented = window.presentationCount
                            if let start = playbackStart, now - start.wall >= 5 {
                                writeDiagnostic(String(format:
                                    "playback %dx%d wall=%.3f frames=%llu steps=%lld failed=%llu",
                                    options.inspectionWidth, options.inspectionHeight,
                                    now - start.wall, presented - start.presented,
                                    playbackSteps - start.steps, UInt64(failedSteps)))
                                playbackStart = (now, presented, playbackSteps)
                            } else if playbackStart == nil {
                                playbackStart = (now, presented, playbackSteps)
                            }
                        }
                        return
                    }
                    let statuses = try context.statusCodes(
                        controlStepCount: stepCount
                    )
                    if let failed = statuses.firstIndex(where: { $0 != 0 }) {
                        throw MetalRoboTaskRolloutError.native(
                            "GPU status \(statuses[failed]) at control tick " +
                            "\(globalStep + failed / options.environments + 1), " +
                            "environment \(failed % options.environments)."
                        )
                    }
                    if let captureDirectory,
                       globalStep % options.captureStride == 0 {
                        try writeCaptureFrame(
                            context.visualRGBA(),
                            index: globalStep,
                            directory: captureDirectory
                        )
                    }
                    let observedTransitions:
                        [MetalRoboTaskTransition]
                    if usesCompiledPolicy {
                        let policyBatch =
                            try context.policyRolloutBatch(
                                controlStepCount: stepCount
                            )
                        guard policyBatch.transitions
                            .allSatisfy({
                                $0.policyRevision ==
                                    installedPolicyRevision
                            })
                        else {
                            throw MetalRoboTaskRolloutError.native(
                                "Policy revision changed inside a collected rollout batch."
                            )
                        }
                        fingerprint(
                            policyBatch,
                            into: &policyRolloutFingerprint
                        )
                        policySampleCount +=
                            policyBatch.sampleCount
                        if options.rolloutPack != nil {
                            collectedPolicyBatches.append(
                                policyBatch
                            )
                        }
                        observedTransitions =
                            policyBatch.transitions
                    } else {
                        observedTransitions =
                            try context.transitions(
                                controlStepCount: stepCount
                            )
                    }
                    let typedOutcomes = try context.outcomeValues(
                        controlStepCount: stepCount
                    )
                    guard typedOutcomes.count ==
                            observedTransitions.count * outcomeSchema.count
                    else {
                        throw MetalRoboTaskRolloutError.native(
                            "Task-authored outcome shape is inconsistent."
                        )
                    }
                    if options.driveEffortTrace != nil {
                        let effort = try context.finalCompactDriveEffort()
                        effort.withUnsafeBytes { driveEffortTraceData.append(contentsOf: $0) }
                    }
                    if options.observationTrace != nil {
                        let observations = try context.actorObservations(controlStepCount: stepCount)
                        observations.withUnsafeBytes { observationTraceData.append(contentsOf: $0) }
                    }
                    if options.outcomeTrace != nil {
                        // The Mac runtime is little-endian. Samples follow control and environment order.
                        typedOutcomes.withUnsafeBytes { outcomeTraceData.append(contentsOf: $0) }
                    }
                    for transitionIndex in observedTransitions.indices {
                        let base = transitionIndex * outcomeSchema.count
                        for outcomeIndex in outcomeSchema.indices {
                            outcomeSums[outcomeIndex] += Double(
                                typedOutcomes[base + outcomeIndex]
                            )
                        }
                    }
                    outcomeSampleCount += observedTransitions.count
                    if options.motionFeatureTrace != nil {
                        let featureCount = context.layout.motionFeatureCount
                        let features = try context.motionFeatures(
                            controlStepCount: stepCount
                        )
                        let environment =
                            options.motionFeatureTraceEnvironment
                        for localStep in 0..<stepCount {
                            let base =
                                (localStep * options.environments + environment) *
                                featureCount
                            let payload = features[
                                base..<(base + featureCount)
                            ].map {
                                String(format: "%.9g", $0)
                            }.joined(separator: "\t")
                            motionFeatureTraceLines.append(
                                "\(globalStep + localStep + 1)\t\(payload)"
                            )
                        }
                    }
                    for (transitionIndex, transition) in
                        observedTransitions.enumerated()
                    {
                        let transitionEnvironment =
                            transitionIndex % options.environments
                        transitionCount += 1
                        transitionCountByEnvironment[
                            transitionEnvironment
                        ] += 1
                        trackingSumByEnvironment[
                            transitionEnvironment
                        ] += Double(transition.trackingScore)
                        rootHeightSumByEnvironment[
                            transitionEnvironment
                        ] += Double(transition.rootHeight)
                        minimumRootHeightByEnvironment[
                            transitionEnvironment
                        ] = min(
                            minimumRootHeightByEnvironment[
                                transitionEnvironment
                            ],
                            Double(transition.rootHeight)
                        )
                        tiltSumByEnvironment[
                            transitionEnvironment
                        ] += Double(transition.tilt)
                        maximumTiltByEnvironment[
                            transitionEnvironment
                        ] = max(
                            maximumTiltByEnvironment[
                                transitionEnvironment
                            ],
                            Double(transition.tilt)
                        )
                        if transition.physicsError {
                            physicsErrorCountByEnvironment[
                                transitionEnvironment
                            ] += 1
                        }
                        let difficultyBand = transition.difficultyBand
                        transitionCountByDifficultyBand[
                            difficultyBand,
                            default: 0
                        ] += 1
                        rootHeightSumByDifficultyBand[
                            difficultyBand,
                            default: 0
                        ] += Double(transition.rootHeight)
                        tiltSumByDifficultyBand[
                            difficultyBand,
                            default: 0
                        ] += Double(transition.tilt)
                        minimumDifficultyBand = min(
                            minimumDifficultyBand,
                            transition.difficultyBand
                        )
                        maximumDifficultyBand = max(
                            maximumDifficultyBand,
                            transition.difficultyBand
                        )
                        rewardSum += Double(transition.reward)
                        trackingSum +=
                            Double(transition.trackingScore)
                        rootHeightSum +=
                            Double(transition.rootHeight)
                        tiltSum += Double(transition.tilt)
                        maximumRootHeight = max(
                            maximumRootHeight,
                            Double(transition.rootHeight)
                        )
                        maximumTilt = max(
                            maximumTilt,
                            Double(transition.tilt)
                        )
                        if transition.impactEventFlags &
                            (UInt32(1) << 31) != 0 {
                            standingStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["standing", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 30) != 0 {
                            restoredStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["restored", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 29) != 0 {
                            recoveryBraceStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["brace", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 28) != 0 {
                            trunkClearStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["trunk_clear", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 27) != 0 {
                            footSupportStepCount += 1
                            footSupportStepCountByEnvironment[
                                transitionEnvironment
                            ] += 1
                            if transitionEnvironment ==
                                options.stateTraceEnvironment {
                                tracedFootSupportStepCount += 1
                            }
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["foot_support", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 26) != 0 {
                            supportTransferStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["support_transfer", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 25) != 0 {
                            recoveryRiseStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["rise", default: 0] += 1
                        }
                        if transition.impactEventFlags &
                            (UInt32(1) << 24) != 0 {
                            quietStandStepCount += 1
                            recoveryPhaseCountsByDifficultyBand[
                                difficultyBand,
                                default: [:]
                            ]["quiet_stand", default: 0] += 1
                        }
                        taskRewardSum +=
                            Double(transition.taskReward)
                        baseRewardSum +=
                            Double(transition.baseReward)
                        jointVelocityRewardSum +=
                            Double(transition.jointVelocityReward)
                        jointAccelerationRewardSum +=
                            Double(transition.jointAccelerationReward)
                        controlRewardSum +=
                            Double(transition.controlReward)
                        postureRewardSum +=
                            Double(transition.postureReward)
                        energyRewardSum +=
                            Double(transition.energyReward)
                        contactRewardSum +=
                            Double(transition.contactReward)
                        if reportsDodgeRewardBreakdown {
                            dodgeLinkClearanceRewardSum += Double(
                                transition.taskOutcomeChannel0
                            )
                            dodgeEvasionRewardSum += Double(
                                transition.taskOutcomeChannel1
                            )
                            dodgeMissRewardSum += Double(
                                transition.taskOutcomeChannel2
                            )
                            dodgeSafeStillnessRewardSum += Double(
                                transition.taskOutcomeChannel3
                            )
                            dodgeSafeActionRateRewardSum += Double(
                                transition.taskOutcomeChannel4
                            )
                            dodgeCBFCorrectionRewardSum += Double(
                                transition.taskOutcomeChannel5
                            )
                            dodgeCBFBufferRewardSum += Double(
                                transition.taskOutcomeChannel6
                            )
                            dodgePredictedClearanceRewardSum += Double(
                                transition.taskOutcomeChannel7
                            )
                        }
                        if transition.impactSequenceIndex > 0 {
                            let impact = Int(
                                transition.impactSequenceIndex - 1
                            )
                            if impact < impactSpheres.count {
                                impactActiveSteps[impact] += 1
                                impactPeakTilt[impact] = max(
                                    impactPeakTilt[impact],
                                    Double(transition.tilt)
                                )
                                impactMinimumHeight[impact] = min(
                                    impactMinimumHeight[impact],
                                    Double(transition.rootHeight)
                                )
                                if transition.impactEventFlags & 1 != 0 {
                                    impactTouches[impact] += 1
                                }
                                if transition.impactEventFlags & 16 != 0 {
                                    impactContacts[impact] += 1
                                }
                                if transition.impactEventFlags & 2 != 0 {
                                    impactRecoveries[impact] += 1
                                }
                                if transition.impactEventFlags & 4 != 0 {
                                    impactMisses[impact] += 1
                                }
                            }
                        }
                        if transition.impactEventFlags & 8 != 0 {
                            impactSequenceEnabledSteps += 1
                        }
                        if transition.done {
                            terminationCount += 1
                            terminationCountByEnvironment[
                                transitionEnvironment
                            ] += 1
                            let reason = String(
                                transition.terminationReason
                            )
                            terminationReasonCounts[
                                reason,
                                default: 0
                            ] += 1
                        }
                    }
                    totalResets += advance.hostRequestedResets
                    maximumContacts = max(
                        maximumContacts,
                        advance.maximumActiveContacts
                    )
                    maximumManifolds = max(
                        maximumManifolds,
                        advance.maximumManifolds
                    )
                    for (stage, count) in
                        advance.stageHighWater
                    {
                        stageHighWater[stage] = max(
                            stageHighWater[stage, default: 0],
                            count
                        )
                    }
                    failedSteps += advance.failedEnvironmentSteps
                    if options.stateTrace != nil {
                        let traceLayout = context.layout
                        let environment = options.stateTraceEnvironment
                        let allConfigurations =
                            try context.finalConfiguration()
                        if supportsG1ForwardEvidence &&
                            traceLayout.configurationCount >= 7
                        {
                            for metricEnvironment in
                                0..<options.environments
                            {
                                let metricBase = metricEnvironment *
                                    traceLayout.configurationCount
                                let position = Double(
                                    allConfigurations[metricBase]
                                )
                                if !initialForwardPositionByEnvironment[
                                    metricEnvironment
                                ].isFinite {
                                    initialForwardPositionByEnvironment[
                                        metricEnvironment
                                    ] = position
                                }
                                let origin = initialForwardPositionByEnvironment[
                                    metricEnvironment
                                ]
                                let progress = position - origin
                                maximumForwardProgressByEnvironment[
                                    metricEnvironment
                                ] = max(
                                    maximumForwardProgressByEnvironment[
                                        metricEnvironment
                                    ],
                                    progress
                                )
                                finalForwardProgressByEnvironment[
                                    metricEnvironment
                                ] = progress
                            }
                        }
                        if supportsG1SquatEvidence &&
                            traceLayout.configurationCount > 16 {
                            for metricEnvironment in
                                0..<options.environments
                            {
                                let metricBase = metricEnvironment *
                                    traceLayout.configurationCount
                                let pelvisHeight = Double(
                                    allConfigurations[metricBase + 2]
                                )
                                let leftKnee = Double(
                                    allConfigurations[metricBase + 10]
                                )
                                let rightKnee = Double(
                                    allConfigurations[metricBase + 16]
                                )
                                let kneeFlexion =
                                    0.5 * (leftKnee + rightKnee)
                                if initialPelvisHeightByEnvironment[
                                    metricEnvironment
                                ].isNaN {
                                    initialPelvisHeightByEnvironment[
                                        metricEnvironment
                                    ] = pelvisHeight
                                    initialKneeFlexionByEnvironment[
                                        metricEnvironment
                                    ] = kneeFlexion
                                }
                                minimumPelvisHeightByEnvironment[
                                    metricEnvironment
                                ] = min(
                                    minimumPelvisHeightByEnvironment[
                                        metricEnvironment
                                    ],
                                    pelvisHeight
                                )
                                maximumLeftKneeFlexionByEnvironment[
                                    metricEnvironment
                                ] = max(
                                    maximumLeftKneeFlexionByEnvironment[
                                        metricEnvironment
                                    ],
                                    leftKnee
                                )
                                maximumRightKneeFlexionByEnvironment[
                                    metricEnvironment
                                ] = max(
                                    maximumRightKneeFlexionByEnvironment[
                                        metricEnvironment
                                    ],
                                    rightKnee
                                )
                                finalPelvisHeightByEnvironment[
                                    metricEnvironment
                                ] = pelvisHeight
                                finalKneeFlexionByEnvironment[
                                    metricEnvironment
                                ] = kneeFlexion
                            }
                        }
                        let qStart =
                            environment * traceLayout.configurationCount
                        let qEnd =
                            qStart + traceLayout.configurationCount
                        let configuration = Array(
                            allConfigurations[qStart..<qEnd]
                        )
                        let allSceneStates =
                            try context.finalSceneStates()
                        let sceneStride =
                            traceLayout.sceneBodyCount * 13
                        let sceneStart = environment * sceneStride
                        let sceneEnd = sceneStart + sceneStride
                        let scene = Array(
                            allSceneStates[sceneStart..<sceneEnd]
                        )
                        let values = configuration + scene
                        if configuration.count > 16 {
                            let pelvisHeight =
                                Double(configuration[2])
                            let leftKnee =
                                Double(configuration[10])
                            let rightKnee =
                                Double(configuration[16])
                            let kneeFlexion =
                                0.5 * (leftKnee + rightKnee)
                            if tracedInitialPelvisHeight == nil {
                                tracedInitialPelvisHeight = pelvisHeight
                                tracedInitialKneeFlexion = kneeFlexion
                            }
                            tracedMinimumPelvisHeight = min(
                                tracedMinimumPelvisHeight,
                                pelvisHeight
                            )
                            tracedMaximumLeftKneeFlexion = max(
                                tracedMaximumLeftKneeFlexion,
                                leftKnee
                            )
                            tracedMaximumRightKneeFlexion = max(
                                tracedMaximumRightKneeFlexion,
                                rightKnee
                            )
                            tracedFinalPelvisHeight = pelvisHeight
                            tracedFinalKneeFlexion = kneeFlexion
                        }
                        let payload = values.map {
                            String(format: "%.9g", $0)
                        }.joined(separator: "\t")
                        stateTraceLines.append(
                            "\(globalStep + stepCount)\t\(payload)"
                        )
                    }
                    completed += stepCount
                    globalStep += stepCount
                    }
                }
                if options.replayEachRepeat {
                    let elapsed = repeatStart.duration(to: clock.now).components
                    repeatElapsedSeconds.append(
                        Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
                    )
                }
                if options.verbose {
                    let elapsed =
                        repeatStart.duration(to: clock.now)
                    let measuredSubmissions =
                        context.layout.submissionCount -
                        baseline.submissionCount
                    print(
                        "repeat=\(repeatIndex + 1) " +
                        "seconds=\(elapsed.components.seconds) " +
                        "submissions=\(measuredSubmissions)"
                    )
                }
            }

            let collectionEnd = clock.now
            let collectionLayout = context.layout
            if let path = options.outcomeTrace {
                try outcomeTraceData.write(to: URL(fileURLWithPath: path), options: .atomic)
            }
            if let path = options.observationTrace {
                try observationTraceData.write(to: URL(fileURLWithPath: path), options: .atomic)
            }
            if let path = options.driveEffortTrace {
                try driveEffortTraceData.write(to: URL(fileURLWithPath: path), options: .atomic)
            }
            if let stateTrace = options.stateTrace {
                try (stateTraceLines.joined(separator: "\n") + "\n")
                    .write(
                        to: URL(fileURLWithPath: stateTrace),
                        atomically: true,
                        encoding: .utf8
                    )
            }
            if let contactTrace = options.contactTrace {
                try (contactTraceLines.joined(separator: "\n") + "\n")
                    .write(to: URL(fileURLWithPath: contactTrace), atomically: true, encoding: .utf8)
            }
            if let path = options.contactForceTrace {
                try (contactForceTraceLines.joined(separator: "\n") + "\n")
                    .write(to: URL(fileURLWithPath: path), atomically: true, encoding: .utf8)
            }
            if let motionFeatureTrace = options.motionFeatureTrace {
                try (motionFeatureTraceLines.joined(separator: "\n") + "\n")
                    .write(
                        to: URL(fileURLWithPath: motionFeatureTrace),
                        atomically: true,
                        encoding: .utf8
                    )
            }
            var rolloutPackBytes = 0
            if let rolloutPack = options.rolloutPack {
                let batch =
                    try MetalRoboPolicyRolloutBatch
                        .concatenating(
                            collectedPolicyBatches
                        )
                let bootstrapValues =
                    try context.bootstrapPolicyValues()
                let outputURL = URL(
                    fileURLWithPath: rolloutPack
                )
                try context.writePolicyRolloutPack(
                    batch,
                    bootstrapValues: bootstrapValues,
                    id: "swift_native_task_rollout",
                    to: outputURL
                )
                let attributes =
                    try FileManager.default.attributesOfItem(
                        atPath: outputURL.path
                    )
                rolloutPackBytes =
                    (attributes[.size] as? NSNumber)?
                        .intValue ?? 0
            }

            let elapsed = start.duration(to: collectionEnd)
            let seconds =
                Double(elapsed.components.seconds) +
                Double(elapsed.components.attoseconds) / 1e18
            let layout = collectionLayout
            let environmentSteps =
                options.environments *
                options.steps *
                options.repeats
            let impactMetrics: [[String: Any]] =
                impactSpheres.indices.map { impact in
                    [
                        "sequence_index": impact + 1,
                        "mass_kg": impactSpheres[impact].mass,
                        "touch_count": impactTouches[impact],
                        "contact_count": impactContacts[impact],
                        "recovery_count": impactRecoveries[impact],
                        "miss_count": impactMisses[impact],
                        "active_steps": impactActiveSteps[impact],
                        "peak_tilt": impactPeakTilt[impact],
                        "minimum_root_height":
                            impactMinimumHeight[impact].isFinite
                            ? impactMinimumHeight[impact]
                            : 0.0,
                    ]
                }
            let anyLinkProjectileHitCount =
                impactContacts.reduce(0, +)
            let cleanProjectileMissCount = impactMisses.reduce(0, +)
            let completedProjectileTrialCount =
                anyLinkProjectileHitCount + cleanProjectileMissCount
            let balanceFailureCount =
                (terminationReasonCounts[
                    String(MetalRoboTaskTerminationReason.height.rawValue)
                ] ?? 0) +
                (terminationReasonCounts[
                    String(MetalRoboTaskTerminationReason.tilt.rawValue)
                ] ?? 0)
            let evidence = try context.evidenceTelemetry()
            let recoveryPhaseRatesByDifficultyBand: [String: Any] =
                Dictionary(
                    uniqueKeysWithValues:
                        transitionCountByDifficultyBand.keys.sorted().map {
                            band in
                            let count = max(
                                transitionCountByDifficultyBand[band] ?? 0,
                                1
                            )
                            let phases =
                                recoveryPhaseCountsByDifficultyBand[band] ?? [:]
                            return (
                                String(band),
                                [
                                    "transition_count": count,
                                    "mean_root_height":
                                        (rootHeightSumByDifficultyBand[band] ?? 0) /
                                        Double(count),
                                    "mean_tilt":
                                        (tiltSumByDifficultyBand[band] ?? 0) /
                                        Double(count),
                                    "brace": Double(phases["brace"] ?? 0) /
                                        Double(count),
                                    "trunk_clear":
                                        Double(phases["trunk_clear"] ?? 0) /
                                        Double(count),
                                    "foot_support":
                                        Double(phases["foot_support"] ?? 0) /
                                        Double(count),
                                    "support_transfer":
                                        Double(phases["support_transfer"] ?? 0) /
                                        Double(count),
                                    "rise": Double(phases["rise"] ?? 0) /
                                        Double(count),
                                    "standing":
                                        Double(phases["standing"] ?? 0) /
                                        Double(count),
                                    "quiet_stand":
                                        Double(phases["quiet_stand"] ?? 0) /
                                        Double(count),
                                    "restored":
                                        Double(phases["restored"] ?? 0) /
                                        Double(count),
                                ] as [String: Any]
                            )
                        }
                )
            let cleanHorizonEnvironmentCount =
                terminationCountByEnvironment.filter { $0 == 0 }.count
            let forwardEvidenceAvailable =
                supportsG1ForwardEvidence &&
                initialForwardPositionByEnvironment.allSatisfy {
                    $0.isFinite
                }
            let meanPeakForwardProgress = forwardEvidenceAvailable
                ? maximumForwardProgressByEnvironment.reduce(0.0, +) /
                    Double(max(options.environments, 1))
                : 0.0
            let meanFinalForwardProgress = forwardEvidenceAvailable
                ? finalForwardProgressByEnvironment.reduce(0.0, +) /
                    Double(max(options.environments, 1))
                : 0.0
            let squatCycleEvidenceByEnvironment: [[String: Any]] =
                (0..<options.environments).map { environment in
                    let available = supportsG1SquatEvidence &&
                        initialPelvisHeightByEnvironment[
                            environment
                        ].isFinite &&
                        minimumPelvisHeightByEnvironment[
                            environment
                        ].isFinite &&
                        finalPelvisHeightByEnvironment[
                            environment
                        ].isFinite &&
                        initialKneeFlexionByEnvironment[
                            environment
                        ].isFinite &&
                        maximumLeftKneeFlexionByEnvironment[
                            environment
                        ].isFinite &&
                        maximumRightKneeFlexionByEnvironment[
                            environment
                        ].isFinite &&
                        finalKneeFlexionByEnvironment[
                            environment
                        ].isFinite
                    let initialPelvis = available
                        ? initialPelvisHeightByEnvironment[environment]
                        : 0.0
                    let minimumPelvis = available
                        ? minimumPelvisHeightByEnvironment[environment]
                        : 0.0
                    let finalPelvis = available
                        ? finalPelvisHeightByEnvironment[environment]
                        : 0.0
                    let initialKnee = available
                        ? initialKneeFlexionByEnvironment[environment]
                        : 0.0
                    let finalKnee = available
                        ? finalKneeFlexionByEnvironment[environment]
                        : 0.0
                    let pelvisExcursion = initialPelvis - minimumPelvis
                    let kneeExcursion = available
                        ? min(
                            maximumLeftKneeFlexionByEnvironment[
                                environment
                            ],
                            maximumRightKneeFlexionByEnvironment[
                                environment
                            ]
                        ) - initialKnee
                        : 0.0
                    let returned = available &&
                        abs(finalPelvis - initialPelvis) <= 0.05 &&
                        abs(finalKnee - initialKnee) <= 0.08
                    return [
                        "environment": environment,
                        "available": available,
                        "termination_count":
                            terminationCountByEnvironment[environment],
                        "pelvis_descent": pelvisExcursion,
                        "bilateral_knee_excursion": kneeExcursion,
                        "bilateral_support_rate": Double(
                            footSupportStepCountByEnvironment[environment]
                        ) / Double(max(options.steps * options.repeats, 1)),
                        "returned_to_initial_pose": returned,
                        "completed": available &&
                            terminationCountByEnvironment[environment] == 0 &&
                            pelvisExcursion >= 0.02 &&
                            kneeExcursion >= 0.10 &&
                            returned,
                    ]
                }
            let completedSquatCycleEnvironments =
                squatCycleEvidenceByEnvironment.compactMap { evidence in
                    evidence["completed"] as? Bool == true
                        ? evidence["environment"] as? Int
                        : nil
                }
            let tracedStateAvailable =
                supportsG1SquatEvidence &&
                tracedInitialPelvisHeight != nil &&
                tracedInitialKneeFlexion != nil &&
                tracedFinalPelvisHeight != nil &&
                tracedFinalKneeFlexion != nil &&
                tracedMinimumPelvisHeight.isFinite &&
                tracedMaximumLeftKneeFlexion.isFinite &&
                tracedMaximumRightKneeFlexion.isFinite
            let initialPelvisHeight = tracedInitialPelvisHeight ?? 0.0
            let finalPelvisHeight = tracedFinalPelvisHeight ?? 0.0
            let initialKneeFlexion = tracedInitialKneeFlexion ?? 0.0
            let finalKneeFlexion = tracedFinalKneeFlexion ?? 0.0
            let pelvisDescent = tracedStateAvailable
                ? initialPelvisHeight - tracedMinimumPelvisHeight
                : 0.0
            let bilateralKneeExcursion = tracedStateAvailable
                ? min(
                    tracedMaximumLeftKneeFlexion,
                    tracedMaximumRightKneeFlexion
                ) - initialKneeFlexion
                : 0.0
            let returnedToInitialPose = tracedStateAvailable &&
                abs(finalPelvisHeight - initialPelvisHeight) <= 0.05 &&
                abs(finalKneeFlexion - initialKneeFlexion) <= 0.08
            let tracedTerminationCount =
                terminationCountByEnvironment[
                    options.stateTraceEnvironment
                ]
            let squatCycleEvidence: [String: Any] = [
                "available": tracedStateAvailable,
                "environment": options.stateTraceEnvironment,
                "termination_count": tracedTerminationCount,
                "initial_pelvis_height": initialPelvisHeight,
                "minimum_pelvis_height": tracedStateAvailable
                    ? tracedMinimumPelvisHeight : 0.0,
                "final_pelvis_height": finalPelvisHeight,
                "pelvis_descent": pelvisDescent,
                "initial_mean_knee_flexion": initialKneeFlexion,
                "maximum_left_knee_flexion": tracedStateAvailable
                    ? tracedMaximumLeftKneeFlexion : 0.0,
                "maximum_right_knee_flexion": tracedStateAvailable
                    ? tracedMaximumRightKneeFlexion : 0.0,
                "bilateral_knee_excursion": bilateralKneeExcursion,
                "final_mean_knee_flexion": finalKneeFlexion,
                "bilateral_support_rate":
                    Double(tracedFootSupportStepCount) /
                    Double(max(options.steps * options.repeats, 1)),
                "returned_to_initial_pose": returnedToInitialPose,
                "completed": tracedStateAvailable &&
                    tracedTerminationCount == 0 &&
                    pelvisDescent >= 0.02 &&
                    bilateralKneeExcursion >= 0.10 &&
                    returnedToInitialPose,
            ]
            var output: [String: Any] = [
                "benchmark": "swift_native_task_rollout",
                "benchmark_seed": NSNumber(value: options.seed),
                "task": context.taskID,
                "run_fingerprint": String(context.layout.runFingerprint),
                "robot_fingerprint": String(
                    context.layout.robotFingerprint
                ),
                "sensor_fingerprint": String(
                    context.layout.sensorFingerprint
                ),
                "reality_fingerprint": String(
                    context.layout.realityFingerprint
                ),
                "teacher_fingerprint": String(
                    context.layout.teacherFingerprint
                ),
                "world_fingerprint": String(layout.worldFingerprint),
                "task_fingerprint": String(layout.taskFingerprint),
                "observation_fingerprint":
                    String(layout.observationFingerprint),
                "action_fingerprint": String(layout.actionFingerprint),
                "actor_observation_count": layout.actorObservationCount,
                "action_count": layout.actionCount,
                "drive_effort_count": options.driveEffortTrace == nil ? 0 : layout.velocityCount,
                "outcome_trace_channels": options.outcomeTrace == nil ? [] : outcomeSchema.map(\.id),
                "outcomes": Dictionary(uniqueKeysWithValues:
                    outcomeSchema.enumerated().map { index, descriptor in
                        (
                            descriptor.id,
                            [
                                "mean": outcomeSampleCount == 0
                                    ? 0.0
                                    : outcomeSums[index] /
                                        Double(outcomeSampleCount),
                                "unit": descriptor.unit,
                                "direction": descriptor.direction,
                            ] as [String: Any]
                        )
                    }
                ),
                "world_source": worldSource,
                "action_source":
                    options.policyPack != nil
                    ? "policy_pack"
                    : options.nativePolicy
                    ? "compiled_policy"
                    : options.zeroActions
                    ? "zero"
                    : options.actionClip != nil
                    ? "authored_action_clip"
                    : options.actionStream != nil
                    ? "foundation_action_stream"
                    : "host_stream",
                "action_stream": options.actionStream ?? "",
                "action_clip": options.actionClip ?? "",
                "action_clip_sha256": actionClip.map { values in
                    values.withUnsafeBufferPointer { buffer in
                        SHA256.hash(data: Data(buffer: buffer))
                            .map { String(format: "%02x", $0) }.joined()
                    }
                } ?? "",
                "device": context.deviceName,
                "physics_backend": context.physicsBackend,
                "task_graph": context.physicsBackend == "cpu-serial-arm" ? "cpu" : context.usedCompactTaskGraph ? "resident" : "per-control",
                "solver_mode": context.physicsBackend == "cpu-serial-arm" ? "compliant_joint_limits" : context.physicsBackend == "metal-compact-articulation"
                    ? "compact_temporal_cone" : "temporal_cone",
                "articulated_contact_responses": context.physicsBackend == "cpu-serial-arm" ? "no_collision_pairs" :
                    context.physicsBackend == "metal-compact-articulation"
                    ? "shared_ldlt"
                    : (options.materializeArticulatedContactResponses
                        ? "materialized_inverse_aba" : "streamed_inverse_aba"),
                "scene":
                    options.surface == .terrain
                    ? "terrain"
                    : "ground",
                "dynamic_sphere_count":
                    options.unitreeG1Task == .ballDodge &&
                    options.dynamicSpheres.isEmpty
                    ? MetalRoboDynamicSphere.g1BallDodgeDefaults.count
                    : options.unitreeG1Task == .ballDisturbanceRecovery &&
                    options.dynamicSpheres.isEmpty
                    ? MetalRoboDynamicSphere.g1BallRecoveryDefaults.count
                    : options.dynamicSpheres.count,
                "impact_sequence_metrics": impactMetrics,
                "impact_sequence_enabled_steps":
                    impactSequenceEnabledSteps,
                "compiled_impact_event_count":
                    context.impactEventCount,
                "visual_observation":
                    visualObservationEnabled,
                "visual_scene_fingerprint":
                    context.visualSceneFingerprint,
                "visual_observation_config":
                    options.visualObservationConfig ?? "",
                "state_trace": options.stateTrace ?? "",
                "contact_body": options.contactBody ?? "",
                "motion_feature_trace":
                    options.motionFeatureTrace ?? "",
                "environments": options.environments,
                "steps_per_repeat": options.steps,
                "maximum_episode_steps":
                    layout.maximumEpisodeSteps,
                "repeats": options.repeats,
                "control_steps_per_submission": options.chunk,
                "physics_substeps": options.physicsSubsteps,
                "velocity_iterations": options.velocityIterations,
                "final_velocity_iterations":
                    options.finalVelocityIterations,
                "minimum_sampled_difficulty_band":
                    minimumDifficultyBand,
                "maximum_sampled_difficulty_band":
                    maximumDifficultyBand,
                "physical_evidence": [
                    "control_steps": evidence.controlSteps,
                    "evidence_windows": evidence.evidenceWindows,
                    "pending_completed_episode_count":
                        evidence.pendingCompletedEpisodeCount,
                    "pending_timeout_episode_count":
                        evidence.pendingTimeoutEpisodeCount,
                    "last_completed_episode_count":
                        evidence.lastCompletedEpisodeCount,
                    "last_contact_rate": evidence.lastContactRate,
                    "last_clean_miss_rate":
                        evidence.lastCleanMissRate,
                    "last_balance_failure_rate":
                        evidence.lastBalanceFailureRate,
                    "last_mean_tracking_per_million":
                        evidence.lastMeanTrackingPerMillion,
                ],
                "submission_count":
                    NSNumber(
                        value:
                            layout.submissionCount -
                            baseline.submissionCount
                    ),
                "environment_control_steps_per_second":
                    Double(environmentSteps) / seconds,
                "elapsed_seconds": seconds,
                "repeat_elapsed_seconds": repeatElapsedSeconds,
                "gpu_milliseconds":
                    layout.totalGPUMilliseconds -
                    baseline.totalGPUMilliseconds,
                "submission_milliseconds":
                    layout.totalSubmissionMilliseconds -
                    baseline.totalSubmissionMilliseconds,
                "retained_buffer_bytes":
                    layout.retainedBufferBytes,
                "immutable_private_bytes":
                    layout.immutablePrivateBytes,
                "persistent_state_private_bytes":
                    layout.persistentStatePrivateBytes,
                "transient_private_bytes":
                    layout.transientPrivateBytes,
                "shared_boundary_bytes":
                    layout.sharedBoundaryBytes,
                "peak_aliased_bytes":
                    layout.peakAliasedBytes,
                "host_requested_resets": totalResets,
                "scheduled_resets": options.scheduledResets,
                "maximum_active_contacts": maximumContacts,
                "maximum_manifolds": maximumManifolds,
                "stage_high_water": stageHighWater,
                "failed_environment_steps": failedSteps,
                "termination_count": terminationCount,
                "termination_reason_counts":
                    terminationReasonCounts,
                "termination_count_by_environment":
                    terminationCountByEnvironment,
                "physics_error_count_by_environment":
                    physicsErrorCountByEnvironment,
                "mean_tracking_score_by_environment":
                    trackingSumByEnvironment.enumerated().map {
                        environment, sum in
                        sum / Double(
                            max(
                                transitionCountByEnvironment[
                                    environment
                                ],
                                1
                            )
                        )
                    },
                "mean_root_height_by_environment":
                    rootHeightSumByEnvironment.enumerated().map {
                        environment, sum in
                        sum / Double(
                            max(
                                transitionCountByEnvironment[
                                    environment
                                ],
                                1
                            )
                        )
                    },
                "minimum_root_height_by_environment":
                    minimumRootHeightByEnvironment.map {
                        $0.isFinite ? $0 : 0.0
                    },
                "mean_tilt_by_environment":
                    tiltSumByEnvironment.enumerated().map {
                        environment, sum in
                        sum / Double(
                            max(
                                transitionCountByEnvironment[
                                    environment
                                ],
                                1
                            )
                        )
                    },
                "maximum_tilt_by_environment":
                    maximumTiltByEnvironment,
                "clean_horizon_environment_count":
                    cleanHorizonEnvironmentCount,
                "clean_horizon_environment_rate":
                    Double(cleanHorizonEnvironmentCount) /
                    Double(max(options.environments, 1)),
                "forward_progress_available": forwardEvidenceAvailable,
                "mean_peak_forward_progress_m":
                    meanPeakForwardProgress,
                "mean_final_forward_progress_m":
                    meanFinalForwardProgress,
                "maximum_forward_progress_m":
                    forwardEvidenceAvailable
                    ? maximumForwardProgressByEnvironment.max() ?? 0.0
                    : 0.0,
                "peak_forward_progress_by_environment_m":
                    forwardEvidenceAvailable
                    ? maximumForwardProgressByEnvironment
                    : [],
                "final_forward_progress_by_environment_m":
                    forwardEvidenceAvailable
                    ? finalForwardProgressByEnvironment
                    : [],
                "squat_cycle_evidence": squatCycleEvidence,
                "squat_cycle_completed_environment_count":
                    completedSquatCycleEnvironments.count,
                "squat_cycle_completed_environment_rate":
                    Double(completedSquatCycleEnvironments.count) /
                    Double(max(options.environments, 1)),
                "squat_cycle_completed_environments":
                    completedSquatCycleEnvironments,
                "squat_cycle_evidence_by_environment":
                    squatCycleEvidenceByEnvironment,
                "any_link_projectile_hit_count":
                    anyLinkProjectileHitCount,
                "clean_projectile_miss_count":
                    cleanProjectileMissCount,
                "completed_projectile_trial_count":
                    completedProjectileTrialCount,
                "any_link_dodge_rate":
                    Double(cleanProjectileMissCount) /
                    Double(max(completedProjectileTrialCount, 1)),
                "any_link_projectile_hit_rate":
                    Double(anyLinkProjectileHitCount) /
                    Double(max(completedProjectileTrialCount, 1)),
                "height_or_tilt_termination_count":
                    balanceFailureCount,
                "mean_reward":
                    rewardSum / Double(max(transitionCount, 1)),
                "mean_tracking_score":
                    trackingSum /
                    Double(max(transitionCount, 1)),
                "mean_root_height":
                    rootHeightSum /
                    Double(max(transitionCount, 1)),
                "mean_tilt":
                    tiltSum / Double(max(transitionCount, 1)),
                "maximum_root_height": maximumRootHeight,
                "maximum_tilt": maximumTilt,
                "standing_step_count": standingStepCount,
                "restored_step_count": restoredStepCount,
                "recovery_brace_step_count":
                    recoveryBraceStepCount,
                "trunk_clear_step_count": trunkClearStepCount,
                "foot_support_step_count": footSupportStepCount,
                "support_transfer_step_count":
                    supportTransferStepCount,
                "recovery_rise_step_count": recoveryRiseStepCount,
                "quiet_stand_step_count": quietStandStepCount,
                "recovery_phase_rates": [
                    "brace": Double(recoveryBraceStepCount) /
                        Double(max(transitionCount, 1)),
                    "trunk_clear": Double(trunkClearStepCount) /
                        Double(max(transitionCount, 1)),
                    "foot_support": Double(footSupportStepCount) /
                        Double(max(transitionCount, 1)),
                    "support_transfer":
                        Double(supportTransferStepCount) /
                        Double(max(transitionCount, 1)),
                    "rise": Double(recoveryRiseStepCount) /
                        Double(max(transitionCount, 1)),
                    "quiet_stand": Double(quietStandStepCount) /
                        Double(max(transitionCount, 1)),
                ],
                "recovery_phase_rates_by_difficulty_band":
                    recoveryPhaseRatesByDifficultyBand,
                "mean_task_reward":
                    taskRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_base_reward":
                    baseRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_joint_velocity_reward":
                    jointVelocityRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_joint_acceleration_reward":
                    jointAccelerationRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_control_reward":
                    controlRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_posture_reward":
                    postureRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_energy_reward":
                    energyRewardSum /
                    Double(max(transitionCount, 1)),
                "mean_contact_reward":
                    contactRewardSum /
                    Double(max(transitionCount, 1)),
                "policy_sample_count": policySampleCount,
                "policy_rollout_fingerprint":
                    usesCompiledPolicy
                    ? String(policyRolloutFingerprint)
                    : "",
                "rollout_pack": options.rolloutPack ?? "",
                "rollout_pack_bytes": rolloutPackBytes,
            ]
            if reportsDodgeRewardBreakdown {
                let sampleCount = Double(max(transitionCount, 1))
                output["mean_dodge_link_clearance_reward"] =
                    dodgeLinkClearanceRewardSum / sampleCount
                output["mean_dodge_evasion_reward"] =
                    dodgeEvasionRewardSum / sampleCount
                output["mean_dodge_miss_reward"] =
                    dodgeMissRewardSum / sampleCount
                output["mean_dodge_safe_stillness_reward"] =
                    dodgeSafeStillnessRewardSum / sampleCount
                output["mean_dodge_safe_action_rate_reward"] =
                    dodgeSafeActionRateRewardSum / sampleCount
                output["mean_dodge_cbf_correction_reward"] =
                    dodgeCBFCorrectionRewardSum / sampleCount
                output["mean_dodge_cbf_buffer_reward"] =
                    dodgeCBFBufferRewardSum / sampleCount
                output["mean_dodge_predicted_clearance_reward"] =
                    dodgePredictedClearanceRewardSum / sampleCount
            }
            let data = try JSONSerialization.data(
                withJSONObject: output,
                options: [.prettyPrinted, .sortedKeys]
            )
            print(String(decoding: data, as: UTF8.self))
    }

    static func main() {
        _ = signal(SIGPIPE, SIG_IGN)
        let startedAt = ProcessInfo.processInfo.systemUptime
        let resources = numiWindowAppResources()
        var rawArguments = CommandLine.arguments
        if resources != nil {
            rawArguments.removeAll { $0.hasPrefix("-psn_") }
        }
        let bundleCheck = resources != nil && Array(rawArguments.dropFirst()) == ["--check"]
        let checkProject = bundleCheck ? ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_PROJECT"]
            .map { URL(fileURLWithPath: $0) } : nil
        let bundleDefault = resources != nil && (rawArguments.count == 1 || bundleCheck)
        do {
            let args = Array(rawArguments.dropFirst())
            if args.first == "--check-network-measurements" || args.first == "--check-recording-study-window" {
                var args = args
                let mapping = try NetworkMeasurement.Mapping.takingOption(from: &args)
                guard args.count == 4 || (args.first == "--check-recording-study-window" && args.count == 5) else {
                    throw NetworkError("Supply a network, a recording CSV and a snapshot path.")
                }
                let model = try NetworkProject.read(URL(fileURLWithPath:args[1]))
                try MainActor.assumeIsolated {
                    try NumiNetworkWindow.checkMeasurement(model, csv:URL(fileURLWithPath:args[2]), snapshot:URL(fileURLWithPath:args[3]), settings:args.first == "--check-recording-study-window", cutoff:args.count == 5 ? Double(args[4]) : nil, mapping:mapping)
                }
                return
            }
            if args.first == "--check-experiment-library", args.count == 2 {
                try MainActor.assumeIsolated { try NumiStartWindow.checkLibrary(image: URL(fileURLWithPath: args[1])) }
                return
            }
            if args.first=="--check-saved-towel", args.count==2, let resources {
                try MainActor.assumeIsolated { try checkSavedTowel(resources, URL(fileURLWithPath:args[1])) }
                return
            }
            if args.first=="--check-towel-live", args.count==2, let resources {
                try MainActor.assumeIsolated { try checkLiveTowel(resources, URL(fileURLWithPath:args[1])) }
                return
            }
            if args.first == "--check-towel-refinement", args.count == 3, let resources {
                try MainActor.assumeIsolated {
                    try checkTowelRefinement(resources, URL(fileURLWithPath: args[1]), URL(fileURLWithPath: args[2]))
                }
                return
            }
            if args.first == "--compare-towel-steps", args.count == 3 {
                let first = try TowelStepComparison.read(URL(fileURLWithPath: args[1]))
                let second = try TowelStepComparison.read(URL(fileURLWithPath: args[2]))
                let result = try TowelStepComparison.compare(first, second)
                print(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
                return
            }
            if args.first == "--export-towel-measurement", args.count == 3, let resources {
                let url = URL(fileURLWithPath: args[1])
                guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 256*1024*1024
                else { throw CocoaError(.fileReadTooLarge) }
                try PandaMeasurementKit.write(recording: Data(contentsOf: url), resources: resources,
                                             to: URL(fileURLWithPath: args[2]))
                return
            }
            if args.first == "--compare-towel-trial", args.count == 4, let resources {
                let paths = args.dropFirst().map { URL(fileURLWithPath: $0) }
                _ = try PandaMeasurementKit.compare(fold: paths[0], plan: paths[1],
                                                    resources: resources, destination: paths[2])
                print(paths[2].appendingPathComponent("Fingertip comparison.json").path)
                return
            }
            if args.first=="--check-towel-forces",args.count==4 {
                try MainActor.assumeIsolated { try checkTowelForces(URL(fileURLWithPath:args[1]),URL(fileURLWithPath:args[2]),URL(fileURLWithPath:args[3])) }
                return
            }
            if args.first=="--check-towel-view",(args.count==3 || args.count==4) {
                try MainActor.assumeIsolated {try checkTowelViewer(URL(fileURLWithPath:args[1]),URL(fileURLWithPath:args[2]),
                    args.count==4 ? URL(fileURLWithPath:args[3]):nil)}
                return
            }
            if args.first == "--benchmark-workbench-window" {
                try MainActor.assumeIsolated { try benchmarkMechanismWindow(args) }
                return
            }
            if try BenchProject.command(args) { return }
            if try JointEffortRecord.command(args) { return }
            if args.first=="--joint-effort" {
                guard let resources else { throw NetworkError("Run joint-effort analysis from the installed Mac app.") }
                let process=Process()
                process.executableURL=resources.deletingLastPathComponent().appending(path:"Helpers/metalrobo_numi_window_catalog_compile")
                process.arguments=args
                try NumiChildProcess.run(process)
                if process.terminationStatus != 0 { exit(process.terminationStatus) }
                return
            }
            if try DesignStudy.command(args) { return }
            if try NetworkTrace.command(args) { return }
            if try NumiReplay.runCommand(Array(rawArguments.dropFirst())) { return }
            if bundleDefault, let resources {
                let standard = ProcessInfo.processInfo.environment["NUMI_MAC_RENDER_720P"] == "1"
                rawArguments = [rawArguments[0], "--window-default",
                                "--metallib", resources.appending(path: "MetalRobo.metallib").path,
                                "--envs", "1", "--steps", "1000000", "--chunk", "2",
                                "--repeats", "1", "--window-width", standard ? "1280" : "1920",
                                "--window-height", standard ? "720" : "1080"]
            }
            // A project's authored timestep belongs to its scene. Carry
            // the launch override or engine default into other scenes.
            let explicitSubsteps = rawArguments.lastIndex(of: "--physics-substeps")
                .flatMap { rawArguments.dropFirst($0 + 1).first }.flatMap { Int($0) }
            let defaultPhysicsSubsteps = explicitSubsteps ?? Options.defaultPhysicsSubsteps
            var sceneChoices = numiWindowSceneCatalog()
            let headlessScene = rawArguments.contains("--headless")
            rawArguments.removeAll { $0 == "--headless" }
            var openedScene: NumiWindowSceneChoice?
            if let index = rawArguments.firstIndex(of: "--scene-file") {
                guard index + 1 < rawArguments.count,
                      let choice = numiWindowReadScene(
                        at: URL(fileURLWithPath: rawArguments[index + 1])
                      )
                else {
                    throw MetalRoboTaskRolloutError.invalidShape("Could not open the Numi scene file.")
                }
                rawArguments.removeSubrange(index...(index + 1))
                sceneChoices.removeAll { $0.id == choice.id }
                sceneChoices.append(choice)
                openedScene = choice
                if let resources, !rawArguments.contains("--metallib") {
                    rawArguments += ["--metallib", resources.appending(path: "MetalRobo.metallib").path]
                }
                // Scene arguments are defaults. Explicit run options such as trace or seed come last.
                rawArguments.insert(contentsOf: [
                    "--envs", "1", "--repeats", "1",
                    "--steps", headlessScene ? "400" : "1000000",
                    "--chunk", headlessScene ? "1" : "4",
                ] + choice.launchArguments, at: 1)
            } else if headlessScene {
                throw MetalRoboTaskRolloutError.invalidShape("--headless requires --scene-file.")
            }
            let useCatalogDefault = rawArguments.contains("--window-default")
            rawArguments.removeAll(where: { $0 == "--window-default" })
            var initialSceneID: String? = openedScene?.id
            if useCatalogDefault {
                let starter = bundleDefault ? sceneChoices.first { $0.id == "px4-x500-hover" } : nil
                guard let choice = starter ?? numiWindowPreferredSceneChoice(sceneChoices) else {
                    throw MetalRoboTaskRolloutError.invalidShape(
                        "numi window has no robot/scene catalog. Import a robot or pass a visual scene."
                    )
                }
                rawArguments.insert(contentsOf: choice.launchArguments, at: 1)
                openedScene = choice
                initialSceneID = choice.id
            }
            var parsedOptions = try Options(arguments: rawArguments, validateAtEnd: false)
            if let openedScene, !headlessScene || useCatalogDefault {
                parsedOptions.configurePresentation(for: openedScene)
            }
            try parsedOptions.validate()
            let options = parsedOptions
            guard options.inspectionScene != nil else {
                try run(options: options, window: nil)
                return
            }
            if initialSceneID == nil, let choiceID = options.windowChoiceID {
                initialSceneID = choiceID
            }
            if initialSceneID == nil, let scene = options.inspectionScene {
                let selected = URL(fileURLWithPath: scene).standardizedFileURL
                initialSceneID = sceneChoices.first(where: {
                    $0.visualObservationURL.standardizedFileURL == selected
                })?.id
            }
            let policyChoices = numiWindowPolicyCatalog(
                sceneChoices: sceneChoices
            )
            let runtimeCheckEnabled = bundleCheck ||
                ProcessInfo.processInfo.environment[
                    "NUMI_WINDOW_RUNTIME_CHECK"
                ] == "1"
            var runtimeCheckRobots: Set<String> = []
            let runtimeCheckCatalogSceneIDs = sceneChoices.filter { choice in
                runtimeCheckRobots.insert(choice.robotID).inserted
            }.prefix(4).map(\.id)
            let runtimeCheckSceneIDs = runtimeCheckEnabled
                ? ["__numi_window_missing_scene_check__"] +
                    runtimeCheckCatalogSceneIDs
                : []
            let initialPolicyURL = options.policyPack.map {
                URL(fileURLWithPath: $0)
            }
            let checkLibraryScene = bundleCheck && checkProject == nil && ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_LIBRARY_SCENE"] == "1"
            let libraryFirst = bundleDefault && ((!bundleCheck && !runtimeCheckEnabled) || checkLibraryScene || checkProject.map(NumiRecentDocuments.opensInWorkbench) == true)
            let window = try NumiWindowBridge.launch(
                canRestart: bundleDefault || openedScene != nil,
                canReloadLatestPolicy:
                    initialPolicyURL != nil || !policyChoices.isEmpty,
                policyChoices: policyChoices,
                initialPolicyURL: initialPolicyURL,
                sceneChoices: sceneChoices,
                initialSceneID: initialSceneID, showSceneAtLaunch: !libraryFirst
            )
            let launchSceneID =
                initialSceneID ?? options.windowChoiceID ?? ""
            let startupScenes = sceneChoices
            let runScene: @Sendable () -> Void = {
                var sceneChoices = startupScenes
                var activeOptions = options
                var requestedSelection = NumiWindowPolicySelection(
                    choiceID: launchSceneID,
                    policyURL: initialPolicyURL
                )
                var confirmedOptions: Options?
                var confirmedSelection: NumiWindowPolicySelection?
                var confirmedContract: NumiWindowPolicyContract?
                var restoringConfirmedConfiguration = false
                var restorationSummary = "restored last working setup"
                var runtimeCheckSceneIndex = 0
                var runtimeCheckAttemptedPolicies: Set<URL> = []
                var firstFrameReported = false
                var restartVerified = !bundleCheck || checkProject != nil
                var requestedProjectCheck = false
                while !window.isClosed {
                    do {
                        try run(
                            options: activeOptions,
                            window: window,
                            onFirstPresented: { contract in
                                if !firstFrameReported {
                                    firstFrameReported = true
                                    let elapsed = ProcessInfo.processInfo.systemUptime - startedAt
                                    writeDiagnostic(String(format: "numi window first frame in %.2f s", elapsed))
                                }
                                confirmedOptions = activeOptions
                                confirmedSelection = requestedSelection
                                confirmedContract = contract
                                if restoringConfirmedConfiguration {
                                    if runtimeCheckEnabled {
                                        writeDiagnostic(
                                            "numi window check restored configuration"
                                        )
                                    }
                                    window.reportConfigurationRestored(
                                        requestedSelection.choiceID,
                                        policyURL:
                                            requestedSelection.policyURL,
                                        contract: contract,
                                        summary: restorationSummary
                                    )
                                } else {
                                    window.reportConfigurationInstalled(
                                        requestedSelection.choiceID,
                                        policyURL:
                                            requestedSelection.policyURL,
                                        contract: contract
                                    )
                                }
                                restoringConfirmedConfiguration = false
                                if let checkProject {
                                    if !requestedProjectCheck {
                                        requestedProjectCheck = true
                                        window.requestProjectForRuntimeCheck(checkProject)
                                    } else if requestedSelection.replay == nil,
                                              let choice = sceneChoices.first(where: { $0.id == requestedSelection.choiceID }) {
                                        writeDiagnostic("numi window check opened \(choice.robotName)")
                                        let folder = choice.fileURL.deletingLastPathComponent()
                                        if let replayFolder = NumiWindowReplayRecord.folders(in: folder).first {
                                            do {
                                                let replay = try NumiWindowReplayRecord.load(from: replayFolder, for: choice)
                                                window.requestPolicySelectionForRuntimeCheck(
                                                    NumiWindowPolicySelection(choiceID: choice.id, policyURL: nil,
                                                                              replay: replay.selection(in: replayFolder)))
                                            } catch {
                                                writeDiagnostic("numi window check rejected replay: \(error)")
                                                window.reportFailure(numiWindowErrorSummary(error))
                                            }
                                        } else {
                                            window.closeAfterRuntimeCheck()
                                        }
                                    }
                                    return
                                }
                                if !restartVerified {
                                    window.requestRestartForRuntimeCheck()
                                    return
                                }
                                if runtimeCheckEnabled {
                                    let compatible =
                                        numiWindowCompatiblePolicyChoices(
                                            policyChoices,
                                            robotID: "",
                                            contract: contract
                                        )
                                    if requestedSelection.policyURL == nil,
                                       let policy = compatible.first(where: {
                                           runtimeCheckAttemptedPolicies
                                               .insert(
                                                   $0.policyURL
                                                       .standardizedFileURL
                                               ).inserted
                                       }) {
                                        writeDiagnostic(
                                            "numi window check policy \(policy.displayName)"
                                        )
                                        window
                                            .requestPolicySelectionForRuntimeCheck(
                                                NumiWindowPolicySelection(
                                                    choiceID:
                                                        requestedSelection
                                                            .choiceID,
                                                    policyURL:
                                                        policy.policyURL
                                                )
                                            )
                                        return
                                    }
                                    while runtimeCheckSceneIndex <
                                            runtimeCheckSceneIDs.count {
                                        let id = runtimeCheckSceneIDs[
                                            runtimeCheckSceneIndex
                                        ]
                                        runtimeCheckSceneIndex += 1
                                        if id != requestedSelection.choiceID {
                                            writeDiagnostic(
                                                "numi window check scene \(id)"
                                            )
                                            window
                                                .requestSceneSelectionForRuntimeCheck(
                                                    id
                                                )
                                            return
                                        }
                                    }
                                    writeDiagnostic(
                                        "numi window runtime check passed"
                                    )
                                    window.closeAfterRuntimeCheck()
                                }
                            },
                            onRestartPresented: bundleCheck ? {
                                restartVerified = true
                                writeDiagnostic("numi window check restarted simulation")
                                window.requestSceneSelectionForRuntimeCheck(
                                    "__numi_window_missing_scene_check__"
                                )
                                runtimeCheckSceneIndex = 1
                            } : nil,
                            onReplayCheckpoint: checkProject == nil ? nil : { tick, state in
                                guard let replay = requestedSelection.replay, replay.control == tick else {
                                    throw MetalRoboTaskRolloutError.native("Unexpected replay checkpoint.")
                                }
                                let url = replay.actionClip.deletingLastPathComponent().appending(path: "state.tsv")
                                let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
                                guard lines.indices.contains(tick) else {
                                    throw MetalRoboTaskRolloutError.native("The recorded checkpoint is missing.")
                                }
                                let fields = lines[tick].split(separator: "\t")
                                let sameState = state.map { String(format: "%.9g", $0) }
                                    .elementsEqual(fields.dropFirst().map(String.init))
                                guard fields.first.flatMap({ Int($0) }) == tick, sameState else {
                                    throw MetalRoboTaskRolloutError.native("Displayed replay state differs from its recorded checkpoint.")
                                }
                                writeDiagnostic("numi window check rendered the exact replay checkpoint at control \(tick)")
                                window.closeAfterRuntimeCheck()
                            }
                        )
                        break
                    } catch NumiWindowError.train(let request) {
                        restoringConfirmedConfiguration = false
                        do {
                            let result = try runTraining(
                                request,
                                window: window
                            )
                            if let policy = result.deploymentPolicy,
                               let choice = sceneChoices.first(where: {
                                   $0.id == request.choiceID
                               }) {
                                activeOptions = try windowOptions(
                                    for: choice,
                                    preserving: activeOptions,
                                    defaultPhysicsSubsteps: defaultPhysicsSubsteps,
                                    policyOverride: policy
                                )
                                requestedSelection =
                                    NumiWindowPolicySelection(
                                        choiceID: choice.id,
                                        policyURL: policy
                                    )
                            }
                            window.reportTrainingStatus(
                                "training complete · \(result.selection) · \(result.runDirectory.lastPathComponent)",
                                active: false,
                                policyURL: result.deploymentPolicy,
                                artifactsURL: result.runDirectory
                            )
                        } catch {
                            writeDiagnostic("numi training failed: \(error)")
                            window.reportTrainingStatus(
                                "training stopped · artifacts and logs were retained",
                                active: false
                            )
                            if let confirmedOptions,
                               let confirmedSelection {
                                activeOptions = confirmedOptions
                                requestedSelection = confirmedSelection
                                restoringConfirmedConfiguration = true
                                restorationSummary =
                                    "training stopped · restored last working setup"
                            }
                        }
                        continue
                    } catch NumiWindowError.reconfigure(let selection) {
                        restoringConfirmedConfiguration = false
                        if !sceneChoices.contains(where: { $0.id == selection.choiceID }),
                           let imported = numiWindowSceneCatalog().first(where: {
                               $0.id == selection.choiceID
                           }) {
                            sceneChoices.append(imported)
                        }
                        guard let choice = sceneChoices.first(where: {
                            $0.id == selection.choiceID
                        }) else {
                            window.reportPolicyStatus(
                                "robot/scene selection is unavailable"
                            )
                            if let confirmedOptions,
                               let confirmedSelection {
                                activeOptions = confirmedOptions
                                requestedSelection = confirmedSelection
                                restoringConfirmedConfiguration = true
                                restorationSummary =
                                    "unknown selection · restored last working setup"
                            }
                            continue
                        }
                        do {
                            activeOptions = try windowOptions(
                                for: choice,
                                preserving: activeOptions,
                                defaultPhysicsSubsteps: defaultPhysicsSubsteps,
                                policyOverride: selection.policyURL,
                                replay: selection.replay
                            )
                            requestedSelection = selection
                        } catch {
                            let detail = numiWindowErrorSummary(error)
                            if runtimeCheckEnabled {
                                writeDiagnostic("numi window check rejected \(selection.choiceID): \(detail)")
                                break
                            }
                            window.reportPolicyStatus(
                                "selection rejected · \(detail) · restoring"
                            )
                            if let confirmedOptions,
                               let confirmedSelection {
                                activeOptions = confirmedOptions
                                requestedSelection = confirmedSelection
                                restoringConfirmedConfiguration = true
                                restorationSummary =
                                    "selection rejected · \(detail) · restored last working setup"
                            }
                        }
                    } catch NumiWindowError.closed {
                        break
                    } catch {
                        writeDiagnostic("numi window failed: \(error)")
                        if runtimeCheckEnabled || !restartVerified { break }
                        let detail = numiWindowErrorSummary(error)
                        window.reportPolicyStatus(
                            "setup failed · \(detail) · restoring"
                        )
                        if restoringConfirmedConfiguration ||
                            confirmedContract == nil {
                            window.reportPolicyStatus(
                                "preview unavailable · check the selected robot setup"
                            )
                            if bundleDefault && !bundleCheck { window.reportFailure(detail) }
                            break
                        }
                        if let confirmedOptions,
                           let confirmedSelection {
                            activeOptions = confirmedOptions
                            requestedSelection = confirmedSelection
                            restoringConfirmedConfiguration = true
                            restorationSummary =
                                "setup failed · \(detail) · restored last working setup"
                        }
                        continue
                    }
                }
                DispatchQueue.main.async { numiStopWindowApplication() }
            }
            let startScene = {
                if runtimeCheckEnabled { writeDiagnostic("numi started the 3D scene runtime") }
                DispatchQueue.global(qos: .userInitiated).async(execute: runScene)
            }
            if libraryFirst {
                window.beginInLibrary(checking: bundleCheck, start: startScene)
                if let checkProject { window.requestProjectForRuntimeCheck(checkProject) }
                else if checkLibraryScene { window.checkLibrarySceneStart() }
            } else { startScene() }
            NSApplication.shared.run()
            if runtimeCheckEnabled && !window.didPassRuntimeCheck {
                writeDiagnostic("numi window runtime check failed")
                Darwin.exit(1)
            }
        } catch {
            writeDiagnostic("task_rollout failed: \(error)")
            if bundleDefault && !bundleCheck {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApplication.shared.activate(ignoringOtherApps: true)
                NSAlert(error: error).runModal()
            }
            Darwin.exit(1)
        }
    }
}
