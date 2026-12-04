import Foundation

enum NumiReplay {
    private static let maximumControls = 10_000
    private static let traceLimit = 64 * 1024 * 1024
    private static let pandaRewards: Set<String> = [
        "reward", "task_reward", "grasp_reward", "lift_reward",
        "object_position_reward", "placement_reward",
    ]
    private static let pandaHome: [Double] = [
        0, -.pi / 4, 0, -3 * .pi / 4, 0, .pi / 2, .pi / 4,
    ]

    struct Problem: LocalizedError {
        let detail: String
        var errorDescription: String? { detail }

        init(_ detail: String) { self.detail = detail }
    }

    struct Difference: Codable, Sendable {
        let lane: String
        let control: Int
        let channel: String?
    }

    struct Verification: Codable, Sendable {
        let controls: Int
        let firstDifference: Difference?
        let rewardRoundingCount: Int
        let firstRewardRoundingControl: Int?
    }

    private struct Capture: Decodable {
        let physics_backend: String
        let action_count: Int
        let actor_observation_count: Int
        let drive_effort_count: Int
        let failed_environment_steps: Int
        let outcome_trace_channels: [String]
    }

    static func authoredControlCount(for choice: NumiWindowSceneChoice) throws -> Int {
        let (data, width) = try authoredClip(for: choice)
        return data.count / (4 * width)
    }

    private static func authoredClip(for choice: NumiWindowSceneChoice) throws -> (Data, Int) {
        guard let project = choice.projectFolder,
              let path = numiWindowArgumentValue("--action-clip", in: choice.launchArguments),
              let width = try NumiRobotProject.read(from: project).action_count,
              (1...16_384).contains(width),
              URL(fileURLWithPath: path).deletingLastPathComponent().standardizedFileURL.path ==
                project.standardizedFileURL.path else {
            throw Problem("Open a robot project with an authored action clip to record a run.")
        }
        let actions = try data(URL(fileURLWithPath: path).lastPathComponent, in: project, limit: 4 * 1024 * 1024)
        try validate(actions: actions, width: width)
        return (actions, width)
    }

    private static func validate(actions: Data, width: Int) throws {
        let stride = 4 * width
        guard actions.count.isMultiple(of: stride), (1...maximumControls).contains(actions.count / stride) else {
            throw Problem("Replay requires a complete clip of up to \(maximumControls) controls.")
        }
        for index in 0..<(actions.count / 4) {
            let value = Float(bitPattern: word(actions, index))
            guard value.isFinite, abs(value) <= 1 else {
                throw Problem("Replay commands must be finite values from −1 to 1.")
            }
        }
    }

    static func record(_ choice: NumiWindowSceneChoice, label: String, checkpoint: Int) throws -> URL {
        let (actions, width) = try authoredClip(for: choice)
        let settings = try projectSettings(for: choice)
        let panda = settings.profile == "panda_tabletop"
        let floor = settings.source_format == "mjcf" && settings.profile == nil && settings.positionServos
        return try save(choice, actions: actions, width: width, label: label, checkpoint: checkpoint,
                        seed: 0, contactBody: panda ? "pick_object" : (floor ? "locomotion_ground" : nil), drive: panda || settings.positionServos)
    }

    static func branch(
        _ choice: NumiWindowSceneChoice, from source: URL, at checkpoint: Int,
        actuator: Int, command: Float
    ) throws -> URL {
        let record = try NumiWindowReplayRecord.load(from: source, for: choice)
        guard (1..<record.controls).contains(checkpoint), (0..<record.action_count).contains(actuator),
              command.isFinite, abs(command) <= 1 else {
            throw Problem("Choose a control before the end and an actuator command from −1 to 1.")
        }
        let report = try verify(choice, from: source)
        if let mismatch = report.firstDifference {
            throw Problem("The source differs at control \(mismatch.control) in \(mismatch.lane).")
        }
        var actions = try data("actions.f32", in: source)
        var bits = command.bitPattern.littleEndian
        let bytes = withUnsafeBytes(of: &bits) { Data($0) }
        for index in checkpoint..<record.controls {
            let offset = 4 * (index * record.action_count + actuator)
            actions.replaceSubrange(offset..<(offset + 4), with: bytes)
        }
        let label = String(("Branch of " + record.label).prefix(160))
        return try save(choice, actions: actions, width: record.action_count, label: label, checkpoint: checkpoint,
                        seed: record.seed, contactBody: record.contact_body,
                        drive: record.drive_effort_count != nil, parent: (source, record))
    }

    static func verify(
        _ choice: NumiWindowSceneChoice, from source: URL, strict: Bool = false
    ) throws -> Verification {
        let record = try NumiWindowReplayRecord.load(from: source, for: choice)
        let settings = try projectSettings(for: choice)
        let actions = try data("actions.f32", in: source)
        try validate(actions: actions, width: record.action_count)
        let working = try temporaryFolder(in: FileManager.default.temporaryDirectory)
        defer { try? FileManager.default.removeItem(at: working) }
        try actions.write(to: working.appending(path: "actions.f32"))
        let run = try capture(choice, in: working, controls: record.controls, seed: record.seed,
                              contactBody: record.contact_body, drive: record.drive_effort_count != nil,
                              backend: record.physics_backend ?? "legacy")
        guard run.action_count == record.action_count, run.actor_observation_count == record.actor_observation_count,
              run.drive_effort_count == (record.drive_effort_count ?? 0),
              run.outcome_trace_channels == record.outcome_channels else {
            throw Problem("The native replay trace layout changed.")
        }
        return try compare(record, in: source, with: working, settings: settings,
                           through: record.controls, portableRewards: !strict)
    }

    private static func projectSettings(for choice: NumiWindowSceneChoice) throws -> NumiRobotProject {
        guard let project = choice.projectFolder else { throw Problem("Open a robot project first.") }
        return try NumiRobotProject.read(from: project)
    }

    private static func save(
        _ choice: NumiWindowSceneChoice, actions: Data, width: Int, label: String, checkpoint: Int,
        seed: UInt64, contactBody: String?, drive: Bool, parent: (URL, NumiWindowReplayRecord)? = nil
    ) throws -> URL {
        let settings = try projectSettings(for: choice)
        guard let project = choice.projectFolder else { throw Problem("Open a robot project first.") }
        let controls = actions.count / (4 * width)
        guard (1...160).contains(label.count), (1...controls).contains(checkpoint) else {
            throw Problem("Enter a name and choose a control in the run.")
        }
        let hashes = try NumiWindowReplayRecord.physicsInputs(for: choice)
        let replays = project.appending(path: "Replays", directoryHint: .isDirectory)
        let files = FileManager.default
        try files.createDirectory(at: replays, withIntermediateDirectories: true)
        let values = try replays.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink == false else {
            throw Problem("The replays folder must be inside the project.")
        }
        let staging = try temporaryFolder(in: replays)
        defer { try? files.removeItem(at: staging) }
        try actions.write(to: staging.appending(path: "actions.f32"))
        let run = try capture(choice, in: staging, controls: controls, seed: seed, contactBody: contactBody, drive: drive,
                              backend: parent.map { $0.1.physics_backend ?? "legacy" })
        guard run.action_count == width else { throw Problem("The native action width changed.") }
        let lineage: NumiWindowReplayRecord.Parent?
        if let (source, original) = parent {
            guard run.outcome_trace_channels == original.outcome_channels,
                  run.actor_observation_count == original.actor_observation_count,
                  run.drive_effort_count == (original.drive_effort_count ?? 0) else {
                throw Problem("The branch trace layout changed.")
            }
            let report = try compare(original, in: source, with: staging, settings: settings,
                                     through: checkpoint, portableRewards: true)
            if let mismatch = report.firstDifference {
                throw Problem("The branch changes \(mismatch.lane) at control \(mismatch.control), before the fork.")
            }
            lineage = try .init(id: source.lastPathComponent, after_control: checkpoint,
                                run_sha256: NumiWindowReplayRecord.hash("run.json", in: source))
        } else {
            lineage = nil
        }
        let display = try timeline(in: staging, settings: settings, controls: controls, width: width,
                                   outcomes: run.outcome_trace_channels, outcomeData: data("outcomes.f32", in: staging),
                                   contactBody: contactBody, driveWidth: run.drive_effort_count)
        try Data(display.utf8).write(to: staging.appending(path: "timeline.tsv"))
        var evidence = NumiWindowReplayRecord.evidenceFiles
        if contactBody != nil { evidence.insert("force.tsv") }
        if drive { evidence.insert("drive.f32") }
        let digests = try Dictionary(uniqueKeysWithValues: evidence.map {
            try ($0, NumiWindowReplayRecord.hash($0, in: staging))
        })
        let record = NumiWindowReplayRecord(format: "numi.replay.v1", label: label, seed: seed, controls: controls,
                                            action_count: width, failure_control: checkpoint, contact_body: contactBody,
                                            drive_effort_count: drive ? run.drive_effort_count : nil,
                                            outcome_channels: run.outcome_trace_channels,
                                            actor_observation_count: run.actor_observation_count,
                                            parent: lineage, physics_backend: run.physics_backend, physics_inputs: hashes, evidence: digests)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(record).write(to: staging.appending(path: "run.json"))
        _ = try NumiWindowReplayRecord.load(from: staging, for: choice)
        let destination = replays.appending(path: "run-" + UUID().uuidString.lowercased(), directoryHint: .isDirectory)
        try files.moveItem(at: staging, to: destination)
        return destination
    }

    private static func temporaryFolder(in parent: URL) throws -> URL {
        let location = parent.appending(path: ".recording-" + UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: location, withIntermediateDirectories: false)
        return location
    }

    private static func capture(
        _ choice: NumiWindowSceneChoice, in work: URL, controls: Int, seed: UInt64,
        contactBody: String?, drive: Bool, backend: String?
    ) throws -> Capture {
        guard let executable = Bundle.main.executableURL else { throw Problem("Cannot find the rollout executable.") }
        let process = Process()
        process.executableURL = executable
        var arguments = ["--headless", "--scene-file", choice.fileURL.path, "--steps", String(controls),
                             "--seed", String(seed), "--action-clip", work.appending(path: "actions.f32").path,
                             "--state-trace", work.appending(path: "state.tsv").path,
                             "--outcome-trace", work.appending(path: "outcomes.f32").path,
                             "--observation-trace", work.appending(path: "observations.f32").path]
        if let contactBody {
            arguments += ["--contact-body", contactBody,
                                   "--contact-force-trace", work.appending(path: "force.tsv").path]
        }
        if drive { arguments += ["--drive-effort-trace", work.appending(path: "drive.f32").path] }
        if let backend { process.environment = ProcessInfo.processInfo.environment.merging(
            ["NUMI_MAC_REPLAY_BACKEND": backend], uniquingKeysWith: { _, recorded in recorded }) }
        process.arguments = arguments
        let diagnostics = work.appending(path: ".stderr")
        FileManager.default.createFile(atPath: diagnostics.path, contents: nil)
        let errorFile = try FileHandle(forWritingTo: diagnostics)
        defer {
            try? errorFile.close()
            try? FileManager.default.removeItem(at: diagnostics)
        }
        let output = Pipe()
        process.standardOutput = output
        process.standardError = errorFile
        let completion = try NumiChildProcess(launching: process)
        let result = output.fileHandleForReading.readDataToEndOfFile()
        completion.wait()
        guard process.terminationStatus == 0 else {
            let error = (try? String(contentsOf: diagnostics, encoding: .utf8).split(whereSeparator: \.isNewline).last)
                .map(String.init) ?? "Numi Lab could not complete the recorded rollout."
            throw Problem(error)
        }
        let run = try JSONDecoder().decode(Capture.self, from: result)
        if let backend, backend != "legacy", run.physics_backend != backend {
            throw Problem("The recorded physics backend is unavailable for this project.")
        }
        guard run.failed_environment_steps == 0 else {
            throw Problem("The rollout contains a rejected physics control.")
        }
        return run
    }

    private static func data(_ name: String, in folder: URL, limit: Int = traceLimit) throws -> Data {
        try Data(contentsOf: NumiWindowReplayRecord.file(name, in: folder, limit: limit))
    }

    private static func word(_ data: Data, _ index: Int) -> UInt32 {
        data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)) }
    }

    private static func textRows(_ data: Data) -> [Substring] {
        String(decoding: data, as: UTF8.self).split(separator: "\n")
    }

    private static func fields(_ row: Substring) -> [Substring] {
        row.split(separator: "\t", omittingEmptySubsequences: false)
    }

    private static func compare(
        _ record: NumiWindowReplayRecord, in source: URL, with current: URL, settings: NumiRobotProject,
        through limit: Int, portableRewards: Bool
    ) throws -> Verification {
        guard let channels = record.outcome_channels, !channels.isEmpty,
              channels.count <= 16_384,
              let observations = record.actor_observation_count, (1...16_384).contains(observations) else {
            throw Problem("The recording is missing its native trace layout.")
        }
        var first: Difference?
        func note(_ lane: String, _ control: Int, channel: String? = nil) {
            if let first, first.control <= control { return }
            first = .init(lane: lane, control: control, channel: channel)
        }
        let textLanes = ["state.tsv"] + (record.contact_body == nil ? [] : ["force.tsv"])
        for lane in textLanes {
            let originalBytes = try data(lane, in: source)
            let replayBytes = try data(lane, in: current)
            if originalBytes == replayBytes { continue }
            let original = textRows(originalBytes)
            let replay = textRows(replayBytes)
            if limit == record.controls, original == replay { note(lane, 1) }
            if original.first != replay.first { note(lane, 1) }
            let tick: (Substring) -> Int = { Int($0.prefix(while: { $0 != "\t" })) ?? 1 }
            let expected = original.dropFirst().prefix { tick($0) <= limit }
            let actual = replay.dropFirst().prefix { tick($0) <= limit }
            for (old, new) in zip(expected, actual) where old != new {
                note(lane, min(tick(old), tick(new)))
                break
            }
            if expected.count != actual.count {
                let extra = expected.count > actual.count ? expected.dropFirst(actual.count) : actual.dropFirst(expected.count)
                if let row = extra.first { note(lane, tick(row)) }
            }
        }
        var roundingCount = 0
        var firstRounding: Int?
        let lanes = [
            ("actions.f32", record.action_count), ("outcomes.f32", channels.count),
            ("observations.f32", observations), ("drive.f32", record.drive_effort_count ?? 0),
        ]
        for (lane, width) in lanes where width > 0 {
            let expected = try data(lane, in: source)
            let actual = try data(lane, in: current)
            let bound = limit * width * 4
            guard expected.count >= bound, actual.count >= bound,
                  expected.count == record.controls * width * 4,
                  actual.count.isMultiple(of: width * 4),
                  limit < record.controls || actual.count == bound else {
                note(lane, min(limit, min(expected.count, actual.count) / (width * 4) + 1))
                continue
            }
            if expected.prefix(bound) == actual.prefix(bound) { continue }
            for index in 0..<(limit * width) {
                let a = word(expected, index)
                let b = word(actual, index)
                if a == b { continue }
                let control = index / width + 1
                if lane == "outcomes.f32", portableRewards, settings.profile == "panda_tabletop",
                   pandaRewards.contains(channels[index % width]), rewardRounding(a, b) {
                    roundingCount += 1
                    if firstRounding == nil { firstRounding = control }
                } else {
                    note(lane, control, channel: lane == "outcomes.f32" ? channels[index % width] : nil)
                    break
                }
            }
        }
        if first == nil {
            // Compare presentation fields using the already verified recorded scores.
            // Swift and Python can serialize the same Double with different spellings.
            let display = try timeline(
                in: current, settings: settings, controls: limit, width: record.action_count, outcomes: channels,
                outcomeData: data("outcomes.f32", in: source), contactBody: record.contact_body,
                driveWidth: record.drive_effort_count ?? 0
            )
            if let tick = timelineDifference(try data("timeline.tsv", in: source), display, controls: limit) {
                note("timeline.tsv", tick)
            }
        }
        return .init(controls: limit, firstDifference: first, rewardRoundingCount: roundingCount,
                     firstRewardRoundingControl: firstRounding)
    }

    private static func rewardRounding(_ original: UInt32, _ actual: UInt32) -> Bool {
        let a = original & 0x7fffffff
        let b = actual & 0x7fffffff
        guard max(a, b) < 0x7f800000 else { return false }
        if min(a, b) == 0, max(a, b) < 0x00800000 { return true }
        return (original ^ actual) >> 31 == 0 && max(a, b) - min(a, b) <= 2
    }

    private static func timelineDifference(_ original: Data, _ display: String, controls: Int) -> Int? {
        let expected = Array(textRows(original).prefix(controls + 1))
        let actual = textRows(Data(display.utf8))
        guard expected.count == actual.count, expected.first == actual.first, let header = expected.first else {
            return 1
        }
        let columns = fields(header)
        for (index, (a, b)) in zip(expected.dropFirst(), actual.dropFirst()).enumerated() where a != b {
            let old = fields(a)
            let new = fields(b)
            guard old.count == columns.count, new.count == columns.count else { return index + 1 }
            for (column, (x, y)) in zip(old, new).enumerated() where x != y {
                guard let before = Double(x), let after = Double(y), before.isFinite, after.isFinite else {
                    return index + 1
                }
                if before == after { continue }
                guard columns[column] == "arm_tracking_rms_deg",
                      abs(before - after) <= max(before.ulp, after.ulp) * 4 else { return index + 1 }
            }
        }
        return nil
    }

    private static func timeline(
        in folder: URL, settings: NumiRobotProject, controls: Int, width: Int, outcomes: [String],
        outcomeData: Data, contactBody: String?, driveWidth: Int
    ) throws -> String {
        let actions = try data("actions.f32", in: folder)
        let states = textRows(try data("state.tsv", in: folder))
        let drive = try driveWidth > 0 ? data("drive.f32", in: folder) : Data()
        let channels = settings.action_channels ?? []
        let limits = channels.compactMap(\.maximum_effort)
        let coordinates = channels.indices.map { channels[$0].drive_coordinate ?? $0 }
        let showDrive = driveWidth > 0 && limits.count == driveWidth && limits.allSatisfy { $0 > 0 } &&
            Set(coordinates) == Set(0..<driveWidth)
        let panda = settings.profile == "panda_tabletop"
        guard let first = states.first, first.hasPrefix("# step"), states.count > controls,
              actions.count >= controls * width * 4, outcomeData.count >= controls * outcomes.count * 4,
              drive.count >= controls * driveWidth * 4, !panda || width == 9 else {
            throw Problem("The rollout trace is incomplete.")
        }
        var forces: [Int: [Substring: Double]] = [:]
        if contactBody != nil {
            for row in textRows(try data("force.tsv", in: folder)).dropFirst() {
                let columns = fields(row)
                guard columns.count == 7, let tick = Int(columns[0]), let normal = Double(columns[6]) else {
                    throw Problem("The rollout contact trace is invalid.")
                }
                forces[tick, default: [:]][columns[2], default: 0] += normal
            }
        }
        var header = ["control", "peak_normalized_command", "commands_at_limit"] + outcomes
        if panda { header += ["arm_tracking_rms_deg", "left_jaw_n", "right_jaw_n", "object_z_m"] }
        if showDrive { header += ["peak_drive_fraction", "drive_terms_at_limit"] }
        var rows = [header.joined(separator: "\t")]
        for tick in 1...controls {
            let index = tick - 1
            let state = fields(states[tick])
            guard state.first.flatMap({ Int($0) }) == tick else { throw Problem("Invalid replay control order.") }
            let commands = (0..<width).map { abs(Double(Float(bitPattern: word(actions, index * width + $0)))) }
            var row = [String(tick), String(commands.max() ?? 0), String(commands.filter { $0 >= 1 - 1e-6 }.count)]
            for column in outcomes.indices {
                row.append(String(Double(Float(bitPattern: word(outcomeData, index * outcomes.count + column)))))
            }
            if panda {
                guard state.count > 12, let height = Double(state[12]) else { throw Problem("Missing Panda pose.") }
                var squareError = 0.0
                for joint in pandaHome.indices {
                    guard let position = Double(state[1 + joint]) else { throw Problem("Missing Panda joint position.") }
                    let command = Double(Float(bitPattern: word(actions, index * width + joint)))
                    let error = position - pandaHome[joint] - 2.5 * command
                    squareError += error * error
                }
                let left = contactBody == nil ? "" : String(forces[tick]?["panda_leftfinger"] ?? 0)
                let right = contactBody == nil ? "" : String(forces[tick]?["panda_rightfinger"] ?? 0)
                row += [String(sqrt(squareError / 7) * (180 / Double.pi)), left, right, String(height)]
            }
            if showDrive {
                let fractions = limits.enumerated().map { column, limit in
                    abs(Double(Float(bitPattern: word(drive, index * driveWidth + coordinates[column]))) / limit)
                }
                row += [String(fractions.max() ?? 0), String(fractions.filter { $0 >= 1 - 1e-6 }.count)]
            }
            rows.append(row.joined(separator: "\t"))
        }
        return rows.joined(separator: "\n") + "\n"
    }

    static func runCommand(_ arguments: [String]) throws -> Bool {
        guard let command = arguments.first,
              ["--record-replay", "--verify-replay", "--branch-replay"].contains(command) else { return false }
        guard arguments.count >= 3 else { throw Problem("Provide a .numiproject and replay arguments.") }
        let project = URL(fileURLWithPath: arguments[1]).standardizedFileURL
        let scenes = try FileManager.default.contentsOfDirectory(at: project, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasSuffix(".numi-window.json") }
        guard scenes.count == 1, let choice = numiWindowReadScene(at: scenes[0]), choice.projectFolder != nil else {
            throw Problem("Expected a .numiproject with one compiled scene.")
        }
        if command == "--record-replay" {
            guard arguments.count <= 4 else { throw Problem("Use --record-replay PROJECT NAME [CONTROL].") }
            let mark = arguments.count == 4 ? Int(arguments[3]) : try authoredControlCount(for: choice)
            guard let mark else { throw Problem("Enter an integer control.") }
            print(try record(choice, label: arguments[2], checkpoint: mark).lastPathComponent)
            return true
        }
        guard let source = NumiWindowReplayRecord.folders(in: project)
            .first(where: { $0.lastPathComponent == arguments[2] }) else {
            throw Problem("Select a replay stored in the project.")
        }
        if command == "--branch-replay" {
            guard arguments.count == 6, let checkpoint = Int(arguments[3]),
                  let actuator = Int(arguments[4]), actuator > 0, let value = Float(arguments[5]) else {
                throw Problem("Use --branch-replay PROJECT REPLAY CONTROL ACTUATOR COMMAND.")
            }
            print(try branch(choice, from: source, at: checkpoint, actuator: actuator - 1, command: value).lastPathComponent)
            return true
        }
        guard arguments.count == 3 || (arguments.count == 4 && arguments[3] == "--strict") else {
            throw Problem("Use --verify-replay PROJECT REPLAY [--strict].")
        }
        let result = try verify(choice, from: source, strict: arguments.count == 4)
        print(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
        if let mismatch = result.firstDifference {
            throw Problem("Replay differs at control \(mismatch.control) in \(mismatch.lane).")
        }
        return true
    }
}
