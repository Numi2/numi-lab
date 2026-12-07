import AppKit
import CryptoKit
import Darwin
import Metal
import MetalKit
import UniformTypeIdentifiers
import simd

@MainActor
func numiStopWindowApplication() {
    let application = NSApplication.shared
    application.stop(nil)
    if let wake = NSEvent.otherEvent(
        with: .applicationDefined,
        location: .zero,
        modifierFlags: [],
        timestamp: ProcessInfo.processInfo.systemUptime,
        windowNumber: 0,
        context: nil,
        subtype: 0,
        data1: 0,
        data2: 0
    ) {
        application.postEvent(wake, atStart: false)
    }
}

public struct NumiWindowPolicyContract: Sendable, Equatable {
    public let version: UInt64
    public let worldFingerprint: UInt64
    public let taskFingerprint: UInt64
    public let observationFingerprint: UInt64
    public let actionFingerprint: UInt64

    public var isExact: Bool {
        version != 0 && worldFingerprint != 0 && taskFingerprint != 0 &&
            observationFingerprint != 0 && actionFingerprint != 0
    }
}

public struct NumiWindowPolicyMetadata: Sendable {
    public let id: String
    public let revision: UInt64
    public let contract: NumiWindowPolicyContract
}

func numiWindowErrorSummary(_ error: Error) -> String {
    let collapsed = String(describing: error)
        .split(whereSeparator: { $0.isWhitespace })
        .joined(separator: " ")
    return String(collapsed.prefix(180))
}

public struct NumiWindowPolicyChoice: Sendable {
    public let robotID: String
    public let displayName: String
    public let policyURL: URL
    public let metadata: NumiWindowPolicyMetadata
    public let modificationDate: Date

    public init(
        robotID: String,
        displayName: String,
        policyURL: URL,
        metadata: NumiWindowPolicyMetadata,
        modificationDate: Date
    ) {
        self.robotID = robotID
        self.displayName = displayName
        self.policyURL = policyURL
        self.metadata = metadata
        self.modificationDate = modificationDate
    }
}

private extension Data {
    func numiLittleEndianInteger<T: FixedWidthInteger>(
        at offset: Int,
        as: T.Type = T.self
    ) -> T? {
        guard offset >= 0, count - offset >= MemoryLayout<T>.size else {
            return nil
        }
        var value: T = 0
        _ = withUnsafeBytes { bytes in
            memcpy(
                &value,
                bytes.baseAddress!.advanced(by: offset),
                MemoryLayout<T>.size
            )
        }
        return T(littleEndian: value)
    }
}

// Policy contracts are stored at the end of the deterministic v4 wire payload.
// Catalog discovery reads only the fixed header, identity prefix, and contract
// tail. It does not map or deserialize megabytes of weights merely to populate
// a menu; the native loader still performs the full content-hash and semantic
// validation before a selected policy can become executable.
public func numiWindowPolicyMetadata(
    at url: URL
) -> NumiWindowPolicyMetadata? {
    let headerBytes = 32
    let contractBytes = 5 * MemoryLayout<UInt64>.size
    let descriptor = url.withUnsafeFileSystemRepresentation { path in
        guard let path else { return Int32(-1) }
        return Darwin.open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
    }
    guard descriptor >= 0 else { return nil }
    defer { Darwin.close(descriptor) }
    var status = stat()
    guard fstat(descriptor, &status) == 0,
          status.st_mode & S_IFMT == S_IFREG,
          status.st_size >= headerBytes + 8 + 1 + 8 + contractBytes,
          status.st_size <= Int64.max
    else { return nil }
    let fileSize = Int(status.st_size)

    func read(_ count: Int, at offset: Int) -> Data? {
        guard count >= 0, offset >= 0, fileSize - offset >= count else {
            return nil
        }
        var data = Data(count: count)
        let amount = data.withUnsafeMutableBytes { bytes in
            pread(descriptor, bytes.baseAddress, count, off_t(offset))
        }
        return amount == count ? data : nil
    }

    guard let header = read(headerBytes, at: 0),
              String(decoding: header.prefix(7), as: UTF8.self) == "MRLEARN",
              header.numiLittleEndianInteger(at: 8, as: UInt32.self) == 4,
              header.numiLittleEndianInteger(at: 12, as: UInt32.self) == 2,
              let payloadBytes = header.numiLittleEndianInteger(
                  at: 16,
                  as: UInt64.self
              ),
              payloadBytes == UInt64(fileSize - headerBytes),
          let countData = read(8, at: headerBytes),
              let idCount = countData.numiLittleEndianInteger(
                  at: 0,
                  as: UInt64.self
              ),
              idCount > 0,
              idCount <= 16_384,
              idCount + 8 + UInt64(contractBytes) <= payloadBytes,
          let idData = read(Int(idCount), at: headerBytes + 8),
              let id = String(data: idData, encoding: .utf8),
              !id.isEmpty,
          let revisionData = read(
              8,
              at: headerBytes + 8 + Int(idCount)
          ),
              let revision = revisionData.numiLittleEndianInteger(
                  at: 0,
                  as: UInt64.self
              ),
              revision != 0
    else { return nil }
    guard let contractData = read(
              contractBytes,
              at: fileSize - contractBytes
          ),
              let version = contractData.numiLittleEndianInteger(
                  at: 0,
                  as: UInt64.self
              ),
              let world = contractData.numiLittleEndianInteger(
                  at: 8,
                  as: UInt64.self
              ),
              let task = contractData.numiLittleEndianInteger(
                  at: 16,
                  as: UInt64.self
              ),
              let observation = contractData.numiLittleEndianInteger(
                  at: 24,
                  as: UInt64.self
              ),
              let action = contractData.numiLittleEndianInteger(
                  at: 32,
                  as: UInt64.self
              )
    else { return nil }
    let contract = NumiWindowPolicyContract(
        version: version,
        worldFingerprint: world,
        taskFingerprint: task,
        observationFingerprint: observation,
        actionFingerprint: action
    )
    guard contract.isExact else { return nil }
    return NumiWindowPolicyMetadata(
        id: id,
        revision: revision,
        contract: contract
    )
}

public struct NumiWindowSceneChoice: Sendable {
    public let id: String
    public let robotID: String
    public let robotName: String
    public let sceneID: String
    public let sceneName: String
    public let taskID: String
    public let taskName: String
    public let fileURL: URL
    public let visualObservationURL: URL
    public let launchArguments: [String]
    public let trainingArguments: [String]

    var projectFolder: URL? {
        let folder = fileURL.deletingLastPathComponent()
        return folder.pathExtension == "numiproject" ? folder : nil
    }

    public var isTrainable: Bool { !trainingArguments.isEmpty }

    public var policyURL: URL? {
        guard let option = launchArguments.firstIndex(of: "--policy-pack"),
              option + 1 < launchArguments.count
        else {
            return nil
        }
        return URL(fileURLWithPath: launchArguments[option + 1])
            .standardizedFileURL
    }

    fileprivate struct Record: Decodable {
        let format: String
        let id: String
        let robotID: String
        let robotName: String
        let sceneID: String
        let sceneName: String
        let taskID: String?
        let taskName: String?
        let visualObservation: String
        let arguments: [String]
        let trainingArguments: [String]?
        let available: Bool?

        enum CodingKeys: String, CodingKey {
            case format, id, arguments, available
            case robotID = "robot_id"
            case robotName = "robot_name"
            case sceneID = "scene_id"
            case sceneName = "scene_name"
            case taskID = "task_id"
            case taskName = "task_name"
            case visualObservation = "visual_observation"
            case trainingArguments = "training_arguments"
        }
    }
}

public func numiWindowPreferredSceneChoice(
    _ choices: [NumiWindowSceneChoice],
    robotID: String? = nil
) -> NumiWindowSceneChoice? {
    let candidates = choices.filter { choice in
        robotID == nil || choice.robotID == robotID
    }
    return candidates.first(where: {
        $0.isTrainable && $0.sceneID == "ground" && $0.taskID == "velocity"
    }) ?? candidates.first(where: { $0.isTrainable }) ?? candidates.first
}

private let numiWindowPathOptions: Set<String> = [
    "--urdf", "--srdf", "--world-pack", "--task-pack",
    "--robot-actuator-pack", "--sensor-program-pack",
    "--reality-program-pack", "--interaction-pack", "--policy-pack",
    "--action-stream", "--action-clip", "--dove-manifest", "--numifly-wing-manifest",
]

private func numiWindowResolvedArguments(
    _ arguments: [String],
    relativeTo directory: URL
) -> [String] {
    var result = arguments
    var index = 0
    while index + 1 < result.count {
        let option = result[index]
        if numiWindowPathOptions.contains(option),
           !result[index + 1].hasPrefix("/") {
            result[index + 1] = directory
                .appendingPathComponent(result[index + 1])
                .standardizedFileURL.path
            index += 1
        }
        index += 1
    }
    return result
}

func numiWindowArgumentValue(
    _ option: String,
    in arguments: [String]
) -> String? {
    guard let index = arguments.firstIndex(of: option),
          index + 1 < arguments.count else { return nil }
    return arguments[index + 1]
}

private func numiWindowCatalogFiles(
    in directory: URL,
    matching predicate: (URL) -> Bool
) -> [URL] {
    let keys: Set<URLResourceKey> = [
        .isDirectoryKey,
        .isRegularFileKey,
        .contentModificationDateKey,
    ]
    guard let roots = try? FileManager.default.contentsOfDirectory(
        at: directory,
        includingPropertiesForKeys: Array(keys),
        options: [.skipsHiddenFiles]
    ) else {
        return []
    }
    var files: [URL] = []
    files.reserveCapacity(roots.count)
    for root in roots {
        if root.lastPathComponent.hasPrefix("panda-import-") { continue }
        let values = try? root.resourceValues(forKeys: keys)
        if values?.isRegularFile == true {
            if predicate(root) { files.append(root) }
            continue
        }
        guard values?.isDirectory == true,
              let children = try? FileManager.default.contentsOfDirectory(
                  at: root,
                  includingPropertiesForKeys: Array(keys),
                  options: []
              )
        else {
            continue
        }
        for child in children {
            let childValues = try? child.resourceValues(forKeys: keys)
            if childValues?.isRegularFile == true && predicate(child) {
                files.append(child)
            }
        }
    }
    return files
}

public func numiWindowSceneChoices(in directory: URL) -> [NumiWindowSceneChoice] {
    // Catalog entries are published either at the root or in one run folder.
    // Do not recursively walk checkpoints, rollout packs, captures, or other
    // multi-gigabyte run evidence just to build the toolbar.
    let entries = numiWindowCatalogFiles(in: directory) {
        $0.lastPathComponent.hasSuffix(".numi-window.json")
    }
    var seen: Set<String> = []
    let choices = entries.compactMap(numiWindowReadScene(at:))
        .filter { seen.insert($0.id).inserted }
    return choices.sorted {
        ($0.robotName.localizedStandardCompare($1.robotName) == .orderedAscending) ||
        ($0.robotName == $1.robotName &&
         $0.sceneName.localizedStandardCompare($1.sceneName) == .orderedAscending)
    }
}

func numiWindowReadScene(at url: URL) -> NumiWindowSceneChoice? {
    guard let data = try? Data(contentsOf: url),
          let record = try? JSONDecoder().decode(
              NumiWindowSceneChoice.Record.self, from: data
          ),
          record.format == "numi.window.scene.v1",
          !record.id.isEmpty,
          !record.robotID.isEmpty,
          !record.sceneID.isEmpty,
          record.available != false
    else { return nil }

    let base = url.deletingLastPathComponent()
    let arguments = numiWindowResolvedArguments(record.arguments, relativeTo: base)
    let legacyEnvironment = numiWindowArgumentValue("--scene", in: arguments) ?? "studio"
    let visual = URL(fileURLWithPath: record.visualObservation, relativeTo: base)
        .standardizedFileURL
    guard FileManager.default.fileExists(atPath: visual.path) else { return nil }
    return NumiWindowSceneChoice(
        id: record.id,
        robotID: record.robotID,
        robotName: record.robotName,
        sceneID: record.taskID == nil ? legacyEnvironment : record.sceneID,
        sceneName: record.taskID == nil
            ? legacyEnvironment.replacingOccurrences(of: "-", with: " ").capitalized
            : record.sceneName,
        taskID: record.taskID ?? record.sceneID,
        taskName: record.taskName ?? record.sceneName,
        fileURL: url,
        visualObservationURL: visual,
        launchArguments: arguments,
        trainingArguments: numiWindowResolvedArguments(
            record.trainingArguments ?? [], relativeTo: base
        )
    )
}

func numiWindowAppResources() -> URL? {
    guard Bundle.main.bundleIdentifier == "com.numilab.mac" else { return nil }
    return Bundle.main.resourceURL
}

private func numiWindowAppLibrary() -> URL {
    URL.applicationSupportDirectory.appending(path: "Numi Lab", directoryHint: .isDirectory)
}

private func numiWindowSceneDirectory() -> URL {
    let environment = ProcessInfo.processInfo.environment
    if let path = environment["NUMI_WINDOW_SCENE_CATALOG"], !path.isEmpty {
        return URL(fileURLWithPath: path, isDirectory: true)
    }
    if numiWindowAppResources() != nil {
        return numiWindowAppLibrary().appending(path: "Scenes", directoryHint: .isDirectory)
    }
    return URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/.numi/runs",
               isDirectory: true)
}

struct NumiRobotProject: Codable, Sendable {
    var format = "numi.robot-project.v1"
    var name: String?
    var source_format: String?
    var profile: String?
    struct ActionChannel: Codable, Sendable {
        let joint: String
        let maximum_effort: Double?
        let command_unit: String?
        let drive_coordinate: Int?
        let position_coordinate: Int?
        let position_unit: String?
    }
    var positionServos: Bool { action_channels?.first?.command_unit != nil }
    var action_count: Int?
    var action_channels: [ActionChannel]?
    var authored_entry: String?
    var uses_authored_friction: Bool?
    var gravity = 9.81
    var friction = 0.8
    var effort = 0.1
    var panda_inertia: String?
    var panda_cube_mass_kg: Float?
    var panda_cube_static_friction: Float?

    var isValid: Bool {
        format == "numi.robot-project.v1" &&
            (source_format == nil || source_format == "mjcf") &&
            (profile == nil || (profile == "panda_tabletop" && source_format == "mjcf")) &&
            (0...100).contains(gravity) &&
            (0...4).contains(friction) && (-1...1).contains(effort) &&
            (panda_inertia.map { profile == "panda_tabletop" && ["fer-v1", "panda-identified-v1"].contains($0) } ?? true) &&
            (panda_cube_mass_kg.map { profile == "panda_tabletop" && (0.01...1).contains($0) } ?? true) &&
            (panda_cube_static_friction.map { profile == "panda_tabletop" && (0...4).contains($0) } ?? true)
    }

    static func read(from folder: URL) throws -> Self {
        let settings = try JSONDecoder().decode(Self.self, from: Data(
            contentsOf: folder.appending(path: "project.json")
        ))
        guard settings.isValid else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [
                NSLocalizedDescriptionKey: "Unsupported project version or invalid experiment settings.",
            ])
        }
        return settings
    }
}

struct NumiWindowReplaySelection: Sendable {
    let actionClip: URL
    let seed: UInt64
    let control: Int
    let actionCount: Int
    var physicsBackend: String?
    var branch: ActuatorOverride?

    struct ActuatorOverride: Sendable {
        let index: Int
        let value: Float
    }
}

struct NumiWindowReplayRecord: Codable, Sendable {
    let format: String
    let label: String
    let seed: UInt64
    let controls: Int
    let action_count: Int
    let failure_control: Int
    let contact_body: String?
    let drive_effort_count: Int?
    let outcome_channels: [String]?
    let actor_observation_count: Int?
    let parent: Parent?
    var physics_backend: String?
    let physics_inputs: [String: String]
    let evidence: [String: String]

    struct Parent: Codable, Sendable {
        let id: String
        let after_control: Int
        let run_sha256: String
    }

    private static let packOptions = [
        "--world-pack", "--task-pack", "--robot-actuator-pack",
        "--sensor-program-pack", "--reality-program-pack",
    ]
    static let evidenceFiles: Set<String> = [
        "actions.f32", "state.tsv", "outcomes.f32", "observations.f32", "timeline.tsv",
    ]

    static func folders(in project: URL) -> [URL] {
        let root = project.appending(path: "Replays", directoryHint: .isDirectory)
        guard (try? root.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false else {
            return []
        }
        let entries = (try? FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
            options: .skipsHiddenFiles
        )) ?? []
        return entries.filter { url in
            let id = url.lastPathComponent
            guard id.range(of: #"^[a-z0-9][a-z0-9-]{0,63}$"#, options: .regularExpression) != nil,
                  let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            else { return false }
            return values.isDirectory == true && values.isSymbolicLink == false
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    static func file(_ name: String, in folder: URL, limit: Int) throws -> URL {
        let url = folder.appending(path: name)
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard url.deletingLastPathComponent().standardizedFileURL == folder.standardizedFileURL,
              values.isRegularFile == true, values.isSymbolicLink == false,
              let size = values.fileSize, size <= limit else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return url
    }

    static func readManifest(from folder: URL) throws -> Self {
        let url = try file("run.json", in: folder, limit: 32 * 1024)
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    static func physicsInputs(for choice: NumiWindowSceneChoice) throws -> [String: String] {
        let packFolder = choice.fileURL.deletingLastPathComponent().standardizedFileURL
        var hashes: [String: String] = [:]
        for option in packOptions {
            guard let path = numiWindowArgumentValue(option, in: choice.launchArguments) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard url.deletingLastPathComponent().path == packFolder.path, hashes[url.lastPathComponent] == nil else {
                throw CocoaError(.fileReadCorruptFile)
            }
            hashes[url.lastPathComponent] = try hash(url.lastPathComponent, in: packFolder)
        }
        return hashes
    }

    static func load(from folder: URL, for choice: NumiWindowSceneChoice) throws -> Self {
        let record = try readManifest(from: folder)
        var expectedEvidence = evidenceFiles
        if record.contact_body != nil { expectedEvidence.insert("force.tsv") }
        if let width = record.drive_effort_count {
            guard (1...16_384).contains(width) else { throw CocoaError(.fileReadCorruptFile) }
            expectedEvidence.insert("drive.f32")
        }
        guard record.format == "numi.replay.v1",
              (1...160).contains(record.label.count),
              (1...1_048_576).contains(record.controls),
              (1...16_384).contains(record.action_count),
              (1...record.controls).contains(record.failure_control),
              Set(record.evidence.keys) == expectedEvidence
        else { throw CocoaError(.fileReadCorruptFile) }
        let actionClip = try file("actions.f32", in: folder, limit: 4 * 1024 * 1024)
        guard try actionClip.resourceValues(forKeys: [.fileSizeKey]).fileSize ==
                record.controls * record.action_count * 4 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        guard try physicsInputs(for: choice) == record.physics_inputs else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [
                NSLocalizedDescriptionKey: "This replay belongs to a different physics configuration.",
            ])
        }
        for (artifact, digest) in record.evidence {
            guard try hash(artifact, in: folder) == digest else {
                throw CocoaError(.fileReadCorruptFile, userInfo: [
                    NSLocalizedDescriptionKey: "Stored replay evidence changed: \(artifact).",
                ])
            }
        }
        return record
    }

    static func hash(_ name: String, in folder: URL) throws -> String {
        let url = try file(name, in: folder, limit: 64 * 1024 * 1024)
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    func selection(
        in folder: URL, at control: Int? = nil,
        branch: NumiWindowReplaySelection.ActuatorOverride? = nil
    ) -> NumiWindowReplaySelection {
        NumiWindowReplaySelection(actionClip: folder.appending(path: "actions.f32"),
                                  seed: seed, control: control ?? failure_control,
                                  actionCount: action_count, physicsBackend: physics_backend, branch: branch)
    }
}

@MainActor
private final class NumiReplayTimeline: NSStackView {
    private let slider: NSSlider
    private let descriptionLabel = NSTextField(labelWithString: "")
    private let metricsLabel = NSTextField(wrappingLabelWithString: "")
    private let labels: [Substring]
    private let rows: [Substring]
    private let recordedControl: Int
    var control: Int { slider.integerValue }

    init(record: NumiWindowReplayRecord, folder: URL) {
        let text = (try? String(contentsOf: folder.appending(path: "timeline.tsv"), encoding: .utf8)) ?? ""
        let lines = text.split(separator: "\n")
        labels = lines.first.map { $0.split(separator: "\t") } ?? []
        rows = Array(lines.dropFirst())
        recordedControl = record.failure_control
        slider = NSSlider(value: Double(recordedControl), minValue: 1.0,
                          maxValue: Double(max(2, record.controls)), target: nil, action: nil)
        super.init(frame: NSRect(x: 0, y: 0, width: 355, height: 86))
        orientation = .vertical
        alignment = .leading
        spacing = 7
        slider.isEnabled = record.controls > 1
        slider.target = self
        slider.action = #selector(updateLabels)
        slider.isContinuous = true
        slider.setAccessibilityLabel("Replay control")
        metricsLabel.lineBreakMode = .byWordWrapping
        metricsLabel.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        addArrangedSubview(descriptionLabel)
        addArrangedSubview(slider)
        addArrangedSubview(metricsLabel)
        slider.widthAnchor.constraint(equalToConstant: 355).isActive = true
        metricsLabel.widthAnchor.constraint(equalTo: slider.widthAnchor).isActive = true
        updateLabels()
    }

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError("Use init(record:folder:)") }

    @objc private func updateLabels() {
        let label = control == recordedControl ? " · Recorded event" : ""
        descriptionLabel.stringValue = "Control \(control)\(label)"
        guard rows.indices.contains(control - 1) else { return }
        let values = rows[control - 1].split(separator: "\t", omittingEmptySubsequences: false)
        let keyValues = zip(labels, values)
        let fields: [(String, String, String)] = [
            ("arm_tracking_rms_deg", "Arm error", "°"),
            ("left_jaw_n", "Left jaw", " N"), ("right_jaw_n", "Right jaw", " N"),
            ("drive_terms_at_limit", "Drive terms at limit", ""),
            ("commands_at_limit", "Commands at limit", ""),
        ]
        metricsLabel.stringValue = fields.compactMap { key, title, unit in
            guard let field = keyValues.first(where: { $0.0 == key }),
                  let value = Double(field.1), value.isFinite else { return nil }
            return "\(title) \(String(format: "%.2f", value))\(unit)"
        }.joined(separator: "  ·  ")
    }
}

func importRobotProject(
    source: URL, srdf: URL?, settings: NumiRobotProject?, name: String?,
    library: URL, resources: URL, replaysFrom: URL? = nil, studyControlSteps: Int? = nil
) throws -> NumiWindowSceneChoice {
    let id = "robot-" + UUID().uuidString.lowercased()
    let filename = id + ".numi-window.json"
    let files = FileManager.default
    try files.createDirectory(at: library, withIntermediateDirectories: true)
    let staged = library.appending(path: "." + id, directoryHint: .isDirectory)
    let destination = library.appending(path: id + ".numiproject", directoryHint: .isDirectory)
    try files.createDirectory(at: staged, withIntermediateDirectories: false)
    defer { try? files.removeItem(at: staged) }
    let mjcf = source.pathExtension.lowercased() == "xml"
    var arguments = [
        mjcf ? "--mjcf" : "--urdf", source.path, "--output", staged.path, "--project-id", id,
        "--metallib", resources.appending(path: "MetalRobo.metallib").path,
    ]
    if let studyControlSteps { arguments += ["--study-control-steps",String(studyControlSteps)] }
    if let settings, settings.profile == "panda_tabletop" {
        arguments += ["--panda-inertia", settings.panda_inertia ?? "fer-v1"]
        if let mass = settings.panda_cube_mass_kg { arguments += ["--panda-cube-mass", String(mass)] }
        if let friction = settings.panda_cube_static_friction {
            arguments += ["--panda-cube-friction", String(friction)]
        }
    } else if let settings {
        arguments += ["--gravity", String(settings.gravity), "--effort", String(settings.effort)]
        if settings.uses_authored_friction != true { arguments += ["--friction", String(settings.friction)] }
    }
    if let srdf { arguments += ["--srdf", srdf.path] }
    if let name { arguments += ["--project-name", name] }
    try runNumiCatalogCompiler(resources: resources, arguments: arguments, destination: staged)
    guard let stagedChoice = numiWindowReadScene(at: staged.appending(path: filename)) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    if let replaysFrom {
        let folders = NumiWindowReplayRecord.folders(in: replaysFrom)
        if !folders.isEmpty {
            let output = staged.appending(path: "Replays", directoryHint: .isDirectory)
            try files.createDirectory(at: output, withIntermediateDirectories: false)
            for folder in folders {
                let record = try NumiWindowReplayRecord.load(from: folder, for: stagedChoice)
                let target = output.appending(path: folder.lastPathComponent, directoryHint: .isDirectory)
                try files.createDirectory(at: target, withIntermediateDirectories: false)
                for name in record.evidence.keys.sorted() + ["run.json"] {
                    try files.copyItem(at: folder.appending(path: name), to: target.appending(path: name))
                }
                _ = try NumiWindowReplayRecord.load(from: target, for: stagedChoice)
            }
        }
    }
    try files.moveItem(at: staged, to: destination)
    guard let project = numiWindowReadScene(at: destination.appending(path: filename)) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    return project
}

private func runNumiCatalogCompiler(resources: URL, arguments: [String], destination: URL) throws {
    let process = Process()
    process.executableURL = resources.deletingLastPathComponent()
        .appending(path: "Helpers/metalrobo_numi_window_catalog_compile")
    process.arguments = arguments
    let diagnostics = Pipe()
    process.standardError = diagnostics
    process.standardOutput = diagnostics
    let completion = try NumiChildProcess(launching: process)
    let data = diagnostics.fileHandleForReading.readDataToEndOfFile()
    completion.wait()
    guard process.terminationStatus == 0 else {
        if process.terminationStatus == ENOSPC {
            let volume = (try? destination.resourceValues(forKeys: [.volumeNameKey]).volumeName) ?? "the working drive"
            throw CocoaError(.fileWriteOutOfSpace, userInfo: [NSLocalizedDescriptionKey:
                "There isn’t enough space on \(volume) to prepare this model. Choose a drive with more free space and run it again."])
        }
        let reason = String(decoding: data, as: UTF8.self).split(whereSeparator: \.isNewline)
            .last.map(String.init) ?? "The scene could not be compiled."
        throw CocoaError(.fileReadCorruptFile, userInfo: [NSLocalizedDescriptionKey: reason])
    }
}

public func numiWindowSceneCatalog() -> [NumiWindowSceneChoice] {
    let userScenes = numiWindowSceneChoices(in: numiWindowSceneDirectory())
    guard let resources = numiWindowAppResources() else { return userScenes }
    let included = numiWindowSceneChoices(
        in: resources.appending(path: "Scenes", directoryHint: .isDirectory)
    )
    let includedIDs = Set(included.map(\.id))
    return included + userScenes.filter { !includedIDs.contains($0.id) }
}

public func numiWindowPolicyChoices(
    in directory: URL
) -> [NumiWindowPolicyChoice] {
    let entries = numiWindowCatalogFiles(in: directory) {
        $0.pathExtension == "policypack"
    }
    var choices: [NumiWindowPolicyChoice] = []
    for url in entries {
        let relative = url.path.replacingOccurrences(
            of: directory.path + "/",
            with: ""
        )
        let components = relative.split(separator: "/")
        let robotID = components.count > 1
            ? String(components[0])
            : "Uncategorized"
        guard let metadata = numiWindowPolicyMetadata(at: url) else {
            continue
        }
        let modificationDate = (try? url.resourceValues(
            forKeys: [.contentModificationDateKey]
        ).contentModificationDate) ?? .distantPast
        choices.append(NumiWindowPolicyChoice(
            robotID: robotID,
            displayName: url.deletingPathExtension().lastPathComponent,
            policyURL: url,
            metadata: metadata,
            modificationDate: modificationDate
        ))
    }
    return choices.sorted {
        let robotOrder = $0.robotID.localizedStandardCompare($1.robotID)
        guard robotOrder == .orderedSame else {
            return robotOrder == .orderedAscending
        }
        if $0.modificationDate != $1.modificationDate {
            return $0.modificationDate > $1.modificationDate
        }
        return $0.displayName.localizedStandardCompare($1.displayName) ==
            .orderedAscending
    }
}

public func numiWindowPolicyCatalog(
    sceneChoices: [NumiWindowSceneChoice] = []
) -> [
    NumiWindowPolicyChoice
] {
    let environment = ProcessInfo.processInfo.environment
    let directory: URL
    if let configured = environment["NUMI_WINDOW_POLICY_CATALOG"],
       !configured.isEmpty {
        directory = URL(fileURLWithPath: configured)
    } else if numiWindowAppResources() != nil {
        directory = numiWindowAppLibrary().appending(path: "Policies", directoryHint: .isDirectory)
    } else {
        directory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(".numi/policies", isDirectory: true)
    }
    var choices = numiWindowPolicyChoices(in: directory)
    var seen = Set(choices.map { $0.policyURL.standardizedFileURL })
    let sceneDirectory = numiWindowSceneDirectory()
    for scene in sceneChoices {
        guard let option = scene.launchArguments.firstIndex(of: "--policy-pack"),
              option + 1 < scene.launchArguments.count
        else {
            continue
        }
        let url = URL(fileURLWithPath: scene.launchArguments[option + 1])
            .standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.path),
              seen.insert(url).inserted,
              let metadata = numiWindowPolicyMetadata(at: url)
        else {
            continue
        }
        let modificationDate = (try? url.resourceValues(
            forKeys: [.contentModificationDateKey]
        ).contentModificationDate) ?? .distantPast
        choices.append(NumiWindowPolicyChoice(
            robotID: scene.robotID,
            displayName: url.deletingPathExtension().lastPathComponent,
            policyURL: url,
            metadata: metadata,
            modificationDate: modificationDate
        ))
    }
    // Training publishes qualified deployment candidates under .numi/runs;
    // requiring a second manual copy into .numi/policies made the newest
    // learned behavior disappear from the Window. Keep this bounded to each
    // run's final deployment artifact so checkpoints do not flood the menu.
    if let runEntries = try? FileManager.default.contentsOfDirectory(
        at: sceneDirectory,
        includingPropertiesForKeys: [
            .isDirectoryKey,
            .contentModificationDateKey,
        ],
        // sceneDirectory normally lives below `.numi`. Foundation treats
        // that hidden ancestor as a reason to return an empty direct listing
        // when `.skipsHiddenFiles` is set, even though the run folders
        // themselves are visible.
        options: []
    ) {
        // Deployment history can contain hundreds of heavyweight runs. The
        // selector is an interactive control, not an archive browser: inspect
        // only the newest direct run folders while scene-owned and promoted
        // policies above remain unconditional.
        let recentRuns = runEntries.compactMap { url -> (URL, Date)? in
            guard let values = try? url.resourceValues(forKeys: [
                .isDirectoryKey,
                .contentModificationDateKey,
            ]), values.isDirectory == true else { return nil }
            return (url, values.contentModificationDate ?? .distantPast)
        }.sorted { $0.1 > $1.1 }.prefix(32)
        for (runURL, _) in recentRuns {
            for filename in [
                "deployment.policypack",
                "candidate.deployment.policypack",
            ] {
                let url = runURL.appendingPathComponent(filename)
                    .standardizedFileURL
                guard FileManager.default.fileExists(atPath: url.path),
                      seen.insert(url).inserted,
                      let metadata = numiWindowPolicyMetadata(at: url)
                else { continue }
                let modificationDate = (try? url.resourceValues(
                    forKeys: [.contentModificationDateKey]
                ).contentModificationDate) ?? .distantPast
                choices.append(NumiWindowPolicyChoice(
                    // Run names are human labels, not ownership contracts.
                    // Exact live fingerprints below determine compatibility.
                    robotID: "",
                    displayName: runURL.lastPathComponent,
                    policyURL: url,
                    metadata: metadata,
                    modificationDate: modificationDate
                ))
                break
            }
        }
    }
    return choices.sorted {
        let robotOrder = $0.robotID.localizedStandardCompare($1.robotID)
        guard robotOrder == .orderedSame else {
            return robotOrder == .orderedAscending
        }
        if $0.modificationDate != $1.modificationDate {
            return $0.modificationDate > $1.modificationDate
        }
        return $0.displayName.localizedStandardCompare($1.displayName) ==
            .orderedAscending
    }
}

public func numiWindowCompatiblePolicyChoices(
    _ choices: [NumiWindowPolicyChoice],
    robotID: String,
    contract: NumiWindowPolicyContract?
) -> [NumiWindowPolicyChoice] {
    choices.filter { choice in
        if let contract {
            return contract.isExact && choice.metadata.contract == contract
        }
        // Robot labels are a presentation fallback only while the first live
        // world contract is not yet known. Executable selection is fingerprint
        // exact once the first native context has presented.
        return choice.robotID == robotID
    }
}

public func numiWindowVisiblePolicyChoices(
    _ compatibleChoices: [NumiWindowPolicyChoice],
    installedPolicyURL: URL?,
    maximumCount: Int = 3
) -> [NumiWindowPolicyChoice] {
    guard maximumCount > 0 else { return [] }
    let newest = compatibleChoices.sorted {
        if $0.modificationDate != $1.modificationDate {
            return $0.modificationDate > $1.modificationDate
        }
        let nameOrder = $0.displayName.localizedStandardCompare($1.displayName)
        if nameOrder != .orderedSame {
            return nameOrder == .orderedAscending
        }
        return $0.policyURL.path < $1.policyURL.path
    }
    var visible = Array(newest.prefix(maximumCount))
    guard let installedPolicyURL else { return visible }
    let installed = installedPolicyURL.standardizedFileURL
    guard !visible.contains(where: {
        $0.policyURL.standardizedFileURL == installed
    }), let installedChoice = newest.first(where: {
        $0.policyURL.standardizedFileURL == installed
    }) else {
        return visible
    }

    // Never make the selector lie about an older policy that is still active.
    // Keep it visible while retaining the newest alternatives within the same
    // three-item budget.
    if visible.count == maximumCount {
        visible.removeLast()
    }
    visible.insert(installedChoice, at: 0)
    return visible
}

private final class WindowFrameDelivery: @unchecked Sendable {
    let frame: MetalRoboTaskInspectionFrame
    let release: @Sendable () -> Void
    let complete: @Sendable (Bool) -> Void

    init(
        frame: MetalRoboTaskInspectionFrame,
        release: @escaping @Sendable () -> Void,
        complete: @escaping @Sendable (Bool) -> Void
    ) {
        self.frame = frame
        self.release = release
        self.complete = complete
    }

    func discard() {
        release()
        complete(false)
    }

    func finish(_ succeeded: Bool) {
        release()
        complete(succeeded)
    }
}

struct NumiWindowPolicySelection: Sendable {
    let choiceID: String
    let policyURL: URL?
    var replay: NumiWindowReplaySelection? = nil
}

struct NumiWindowCameraControl: Sendable {
    let translation: SIMD3<Float>
    let orientation: SIMD4<Float>
}

@MainActor
private final class NumiWindowMetalView: MTKView {
    var onOrbit: ((CGFloat, CGFloat) -> Void)?
    var onPan: ((CGFloat, CGFloat) -> Void)?
    var onDolly: ((CGFloat) -> Void)?
    var onReset: (() -> Void)?
    var onPause: (() -> Void)?
    var onTrain: (() -> Void)?
    var onHelp: (() -> Void)?
    private var lastDragLocation: NSPoint?

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDragLocation = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        if let previous = lastDragLocation {
            let dx = location.x - previous.x
            let dy = location.y - previous.y
            if event.modifierFlags.contains(.shift) {
                onPan?(dx, dy)
            } else {
                onOrbit?(dx, dy)
            }
        }
        lastDragLocation = location
    }

    override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDragLocation = convert(event.locationInWindow, from: nil)
    }

    override func rightMouseDragged(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        if let previous = lastDragLocation {
            onPan?(location.x - previous.x, location.y - previous.y)
        }
        lastDragLocation = location
    }

    override func rightMouseUp(with event: NSEvent) {
        lastDragLocation = nil
    }

    override func scrollWheel(with event: NSEvent) {
        onDolly?(event.scrollingDeltaY)
    }

    override func mouseUp(with event: NSEvent) {
        if event.clickCount == 2 {
            onReset?()
        }
        lastDragLocation = nil
    }

    override func keyDown(with event: NSEvent) {
        switch event.charactersIgnoringModifiers?.lowercased() {
        case " ": onPause?()
        case "t": onTrain?()
        case "r": onReset?()
        case "?": onHelp?()
        default: super.keyDown(with: event)
        }
    }
}

enum NumiWindowError: Error {
    case closed
    case reconfigure(NumiWindowPolicySelection)
    case train(NumiWindowTrainingRequest)
}

struct NumiPreviewRecovery {
    private(set) var consecutiveFailures = 0

    mutating func canRetryFailure() -> Bool {
        consecutiveFailures = min(consecutiveFailures + 1, 3)
        return consecutiveFailures < 3
    }

    mutating func didAcceptStep() -> Bool {
        let recovered = consecutiveFailures != 0
        consecutiveFailures = 0
        return recovered
    }
}

private struct NumiStateSample: Sendable {
    let tick: Int
    let configuration: [Float]
    let peakNormalForce: Float?
    let contactCount: UInt32?
    let bodyA: String?
    let bodyB: String?
    let scenePosition: [Float]
}

private final class NumiStatePlot: NSView {
    var values: [(Int, Float)] = [] {
        didSet { needsDisplay = true }
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        let area = bounds.insetBy(dx: 2, dy: 2)
        NSColor.labelColor.withAlphaComponent(0.12).setFill()
        NSBezierPath(roundedRect: area, xRadius: 4, yRadius: 4).fill()
        guard let first = values.first, let last = values.last,
              let minimum = values.lazy.map(\.1).min(),
              let maximum = values.lazy.map(\.1).max() else { return }
        let span = maximum - minimum
        let ticks = CGFloat(max(1, last.0 - first.0))
        let chart = area.insetBy(dx: 4, dy: 4)
        let path = NSBezierPath()
        for (index, sample) in values.enumerated() {
            let fraction = span < 1e-9 ? 0.5 : CGFloat((sample.1 - minimum) / span)
            let point = NSPoint(x: chart.minX + CGFloat(sample.0 - first.0) / ticks * chart.width,
                                y: chart.minY + fraction * chart.height)
            if index == 0 { path.move(to: point) } else { path.line(to: point) }
        }
        NSColor.controlAccentColor.setStroke()
        path.lineWidth = 2
        path.stroke()
    }
}

@MainActor
private final class NumiWindowController: NSObject, MTKViewDelegate,
    NSWindowDelegate, NSToolbarDelegate, NSMenuItemValidation, NSApplicationDelegate
{
    private var benchWindows:[UUID:BenchWindow]=[:]
    private var effortWindows:[UUID:EffortWindow]=[:]
    private var studies: [UUID: NumiStudyWindow] = [:]
    private var recoveredNetworks:[UUID:NumiNetworkWindow]=[:]
    private var networks:[NumiNetworkWindow] { Array(recoveredNetworks.values)+[networkWindow].compactMap { $0 } }
    private var activeNetwork:NumiNetworkWindow? { networks.first(where:{ $0.isKey }) }
    private var activeStudy:NumiStudyWindow? { studies.values.first(where:{ $0.isKey }) }
    private var clothWindow: NumiClothWindow?
    private var clothDocuments: [UUID:NumiClothWindow] = [:]
    private var startWindow: NumiStartWindow?
    private var checkedWelcome = false
    private var startSceneRuntime: (() -> Void)?
    private var afterFirstSceneFrame: (() -> Void)?
    private var canOpenFile: Bool {
        (startSceneRuntime != nil || (hasPresentedFrame && !reconfiguring)) && !importingModel && !trainingActive && !replayBusy
    }
    private var openedDocument = false
    private var networkWindow: NumiNetworkWindow?
    private static let newToolbarItem = NSToolbarItem.Identifier("numi.window.new")
    private static let networkType = UTType(exportedAs: "com.numilab.network", conformingTo: .json)
    private static let openToolbarItem = NSToolbarItem.Identifier("numi.window.open")
    private static let inspectorToolbarItem = NSToolbarItem.Identifier("numi.window.inspect")
    private static let pauseToolbarItem = NSToolbarItem.Identifier(
        "numi.window.pause"
    )
    private static let restartToolbarItem = NSToolbarItem.Identifier(
        "numi.window.restart"
    )
    private static let latestPolicyToolbarItem = NSToolbarItem.Identifier(
        "numi.window.latest-policy"
    )
    private static let policySelectorToolbarItem = NSToolbarItem.Identifier(
        "numi.window.policy-selector"
    )
    private static let robotSelectorToolbarItem = NSToolbarItem.Identifier(
        "numi.window.robot-selector"
    )
    private static let sceneSelectorToolbarItem = NSToolbarItem.Identifier(
        "numi.window.scene-selector"
    )
    private static let taskSelectorToolbarItem = NSToolbarItem.Identifier(
        "numi.window.task-selector"
    )
    private static let resetCameraToolbarItem = NSToolbarItem.Identifier(
        "numi.window.reset-camera"
    )
    private static let trainToolbarItem = NSToolbarItem.Identifier(
        "numi.window.train"
    )
    private let window: NSWindow
    private let view: NumiWindowMetalView
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var pending: WindowFrameDelivery?
    private var closed = false
    private var paused = false
    private var presentationVisible = true
    private var reconfiguring = false
    private var statusSummary: String?
    private var latestEnvironmentIndex: UInt32 = 0
    private var latestFrameIndex: UInt64 = 0
    private var latestDroppedFrames: UInt32 = 0
    private var hasPresentedFrame = false
    private var lastChromeUpdateSeconds: TimeInterval = 0
    private var lastDrawableSource = SIMD2<Int32>(repeating: 0)
    private var lastDrawableBounds = CGSize.zero
    private weak var pauseItem: NSToolbarItem?
    private weak var restartItem: NSToolbarItem?
    private weak var latestPolicyItem: NSToolbarItem?
    private weak var policySelector: NSPopUpButton?
    private weak var robotSelector: NSPopUpButton?
    private weak var sceneSelector: NSPopUpButton?
    private weak var taskSelector: NSPopUpButton?
    private weak var trainItem: NSToolbarItem?
    private var trainingSetupController: NumiTrainingSetupController?
    private var trainingActive = false
    private var replayBusy = false
    private let stateInspector = NSVisualEffectView()
    private let statePlot = NumiStatePlot()
    private let stateChannel = NSPopUpButton()
    private var stateSamples: [NumiStateSample] = []
    private let stateLabel = NSTextField(labelWithString: "Advance the simulation to inspect its state.")
    private let trainingBanner = NSVisualEffectView()
    private let trainingSpinner = NSProgressIndicator()
    private let trainingLabel = NSTextField(wrappingLabelWithString: "")
    private let loadingLabel = NSTextField(
        labelWithString: "Preparing the first simulation frame…"
    )
    private var loadingIndicator: NSProgressIndicator?
    private var trainingArtifactsURL: URL?
    private let coachCard = NSVisualEffectView()
    private let coachTitle = NSTextField(labelWithString: "Your first robot policy")
    private let coachDetail = NSTextField(wrappingLabelWithString: "")
    private var coachDismissed = false
    private let canReloadLatestPolicy: Bool
    private let packaged = numiWindowAppResources() != nil
    private let canRestart: Bool
    private let policyChoices: [NumiWindowPolicyChoice]
    private var installedPolicyURL: URL?
    private var installedPolicyRobotID: String?
    private var activePolicyContract: NumiWindowPolicyContract?
    private var sceneChoices: [NumiWindowSceneChoice]
    private var importingModel = false
    private var pendingDocuments: [URL] = []
    private let initialSceneID: String?
    private var cameraYaw: Float = 0
    private var cameraPitch: Float = 0
    private var cameraPan = SIMD2<Float>(repeating: 0)
    private var cameraDolly: Float = 0
    private var activeRobotID: String
    private var activeSceneID: String
    var onClose: (() -> Void)?
    var onPresentationEnabledChanged: ((Bool) -> Void)?
    var onSimulationPausedChanged: ((Bool) -> Void)?
    var onRestartRequested: (() -> Void)?
    var onStepRequested: (() -> Void)?
    var onStateInspectionChanged: ((Bool) -> Void)?
    var onLatestPolicyRequested: (() -> Void)?
    var onPolicySelected: ((NumiWindowPolicySelection) -> Void)?
    var onSceneSelected: ((String) -> Void)?
    var onTrainingRequested: ((NumiWindowTrainingRequest) -> Void)?
    var onCameraChanged: ((NumiWindowCameraControl) -> Void)?

    private init(
        window: NSWindow,
        view: NumiWindowMetalView,
        queue: MTLCommandQueue,
        pipeline: MTLRenderPipelineState,
        canRestart: Bool,
        canReloadLatestPolicy: Bool,
        policyChoices: [NumiWindowPolicyChoice],
        initialPolicyURL: URL?,
        sceneChoices: [NumiWindowSceneChoice],
        initialSceneID: String?, showSceneAtLaunch: Bool
    ) {
        self.window = window
        self.view = view
        self.queue = queue
        self.pipeline = pipeline
        self.canRestart = canRestart
        self.canReloadLatestPolicy = canReloadLatestPolicy
        self.policyChoices = policyChoices
        self.sceneChoices = sceneChoices
        self.initialSceneID = initialSceneID
        let startingRobotID = sceneChoices.first(where: {
            $0.id == initialSceneID
        })?.robotID ?? sceneChoices.first?.robotID ?? ""
        self.activeRobotID = startingRobotID
        self.installedPolicyURL = initialPolicyURL
        self.installedPolicyRobotID = initialPolicyURL == nil
            ? nil : startingRobotID
        self.activeSceneID = sceneChoices.first(where: {
            $0.id == initialSceneID
        })?.sceneID ?? sceneChoices.first?.sceneID ?? ""
        // Scene controls become valid only after the initial runtime has
        // produced a frame. Switching during native context construction used
        // to strand the window in a blank, apparently frozen rebuild.
        self.reconfiguring = true
        super.init()
        view.delegate = self
        window.contentView = view
        window.delegate = self
        if packaged {
            window.contentMinSize = NSSize(width: 440, height: 280)
            window.center()
        }
        let toolbar = NSToolbar(identifier: "numi.window.toolbar")
        toolbar.delegate = self
        toolbar.displayMode = .iconAndLabel
        toolbar.allowsUserCustomization = false
        toolbar.autosavesConfiguration = false
        window.toolbar = toolbar
        if !packaged {
            configureTrainingBanner()
            configureCoachCard()
        }
        configureLoadingLabel()
        view.onOrbit = { [weak self] dx, dy in
            self?.orbitCamera(dx: dx, dy: dy)
        }
        view.onPan = { [weak self] dx, dy in
            self?.panCamera(dx: dx, dy: dy)
        }
        view.onDolly = { [weak self] delta in
            self?.dollyCamera(delta: delta)
        }
        view.onReset = { [weak self] in self?.resetCamera() }
        view.onPause = { [weak self] in self?.togglePause() }
        if !packaged {
            view.onTrain = { [weak self] in self?.configureTraining() }
            view.onHelp = { [weak self] in self?.showCoach() }
        }
        selectDisplayedPolicy(initialPolicyURL)
        updateChrome(force: true)
        updateCoachCard()
        if reconfiguring {
            setConfigurationControlsEnabled(false)
        }
        if showSceneAtLaunch {
            window.makeKeyAndOrderFront(nil)
            window.makeFirstResponder(view)
        }
    }

    static func make(
        canRestart: Bool,
        canReloadLatestPolicy: Bool,
        policyChoices: [NumiWindowPolicyChoice],
        initialPolicyURL: URL?,
        sceneChoices: [NumiWindowSceneChoice] = [],
        initialSceneID: String? = nil, showSceneAtLaunch: Bool = true
    ) throws -> NumiWindowController {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw MetalRoboTaskRolloutError.native(
                "Metal window could not create a display device."
            )
        }
        let library = try device.makeLibrary(
            source: Self.shaderSource,
            options: nil
        )
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "inspectVertex")
        descriptor.fragmentFunction = library.makeFunction(
            name: "inspectFragment"
        )
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        let pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        let view = NumiWindowMetalView(
            frame: NSRect(x: 0, y: 0, width: 1180, height: 700),
            device: device
        )
        view.colorPixelFormat = .bgra8Unorm_srgb
        // The window writes the drawable exactly once and never samples or
        // copies it. Retain the render-target-only allocation path.
        view.framebufferOnly = true
        view.sampleCount = 1
        view.clearColor = MTLClearColor(red: 0.015, green: 0.017,
                                        blue: 0.024, alpha: 1)
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        // The authored inspection frame is the useful resolution ceiling.
        // Match Retina backing pixels when the source can provide them.
        view.autoResizeDrawable = false
        let window = NSWindow(
            contentRect: NSRect(x: 120, y: 120, width: 1180, height: 700),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        return NumiWindowController(
            window: window,
            view: view,
            queue: queue,
            pipeline: pipeline,
            canRestart: canRestart,
            canReloadLatestPolicy: canReloadLatestPolicy,
            policyChoices: policyChoices,
            initialPolicyURL: initialPolicyURL,
            sceneChoices: sceneChoices,
            initialSceneID: initialSceneID, showSceneAtLaunch: showSceneAtLaunch
        )
    }

    func offer(_ delivery: WindowFrameDelivery) {
        guard presentationEnabled else {
            delivery.discard()
            return
        }
        pending?.discard()
        pending = delivery
        updateDrawableSize(
            sourceWidth: delivery.frame.width,
            sourceHeight: delivery.frame.height
        )
        latestEnvironmentIndex = delivery.frame.environmentIndex
        latestFrameIndex = delivery.frame.frameIndex
        latestDroppedFrames = delivery.frame.droppedFrames
        updateChrome()
        view.setNeedsDisplay(view.bounds)
    }

    private func didPresent() {
        guard !closed else { return }
        let configurationChanged = !hasPresentedFrame || reconfiguring
        hasPresentedFrame = true
        loadingLabel.isHidden = true
        loadingIndicator?.stopAnimation(nil)
        if configurationChanged || !packaged { statusSummary = nil }
        finishReconfiguration()
        let action = afterFirstSceneFrame
        afterFirstSceneFrame = nil
        action?()
        let openingDocument = !pendingDocuments.isEmpty
        openPendingDocuments()
        if !checkedWelcome {
            checkedWelcome = true
            let plainLaunch = CommandLine.arguments.dropFirst().allSatisfy { $0.hasPrefix("-psn_") }
            if packaged && plainLaunch && !openingDocument {
                DispatchQueue.main.async { [weak self] in if !RecoverySlot.available().isEmpty { self?.recoverExperiments() } else if self?.openedDocument == false { self?.showStart() } }
            }
        }
        if configurationChanged || !packaged { updateChrome(force: true) }
    }

    func showPolicyStatus(_ summary: String) {
        guard !closed else {
            return
        }
        statusSummary = summary
        updateChrome(force: true)
    }

    func closeWindow() {
        if startSceneRuntime != nil {
            if mayQuitWorkspace() { window.close() }
        } else { window.performClose(nil) }
    }

    func beginInLibrary(start: @escaping () -> Void, checking: Bool) {
        startSceneRuntime = start
        checkedWelcome = true
        guard !checking else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.closed, !self.openedDocument, self.pendingDocuments.isEmpty,
                  self.startSceneRuntime != nil else { return }
            if RecoverySlot.available().isEmpty { self.showStart() } else { self.recoverExperiments() }
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows visible: Bool) -> Bool {
        if !visible && startSceneRuntime != nil { showStart(); return false }
        return true
    }

    private func showScene() {
        startWindow?.close()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)
        let start = startSceneRuntime
        startSceneRuntime = nil
        start?()
    }


    func showFailure(_ message: String) {
        guard !closed else { return }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Numi Lab could not run the simulation"
        alert.informativeText = message
        alert.runModal()
    }

    func installApplicationMenu() {
        guard packaged else { return }
        NSApp.delegate = self
        let mainMenu = NSMenu()
        let appMenu = NSMenu()
        let about = appMenu.addItem(
            withTitle: "About Numi Lab",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        about.target = NSApplication.shared
        appMenu.addItem(.separator())
        let quit = appMenu.addItem(
            withTitle: "Quit Numi Lab", action: #selector(quitFromMenu), keyEquivalent: "q"
        )
        quit.target = self
        let appItem = NSMenuItem()
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        let fileMenu = NSMenu(title: "File")
        for (title, action, key) in [
            ("Start Here…", #selector(showStart), ""),
            ("Recover Unsaved Experiments", #selector(recoverExperiments), ""),
            ("Fit Heater Step from CSV…", #selector(fitThermalCSV), ""),
            ("Compare Joint Effort…", #selector(newJointEffort), ""),
            ("Compare Designs…", #selector(compareCurrent), ""),
            ("New Heat Transfer Experiment", #selector(newHeat), "n"),
            ("New RC Circuit", #selector(newCircuit), ""),
            ("New Circuit with Heating", #selector(newHeater), ""),
            ("Open Model or Project…", #selector(openRobotProject), "o"),
            ("Edit Experiment…", #selector(editRobotProject), ""),
            ("Export Robot Project…", #selector(exportRobotProject), "e"),
        ] {
            fileMenu.addItem(withTitle: title, action: action, keyEquivalent: key).target = self
        }
        if clothAction() != nil {
            fileMenu.addItem(withTitle:"Towel Physics…", action:#selector(showTowel), keyEquivalent:"").target = self
        }
        fileMenu.addItem(.separator())
        let library = fileMenu.addItem(
            withTitle: "Show Scene Library", action: #selector(showSceneLibrary), keyEquivalent: ""
        )
        library.target = self
        let close = fileMenu.addItem(withTitle: "Close", action: #selector(closeFromMenu),
                                     keyEquivalent: "w")
        close.target = self
        let fileItem = NSMenuItem()
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle:"Undo",action:#selector(undoExperiment),keyEquivalent:"z").target=self
        let redo=editMenu.addItem(withTitle:"Redo",action:#selector(redoExperiment),keyEquivalent:"z")
        redo.keyEquivalentModifierMask=[.command,.shift];redo.target=self
        editMenu.addItem(.separator())
        for (name, selector, key) in [("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                      ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            editMenu.addItem(withTitle: name, action: Selector(selector), keyEquivalent: key)
        }
        let editItem = NSMenuItem()
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        let simulationMenu = NSMenu(title: "Simulation")
        let pause = simulationMenu.addItem(withTitle: "Pause", action: #selector(togglePause),
                                           keyEquivalent: "")
        pause.target = self
        let step = simulationMenu.addItem(
            withTitle: "Single Step", action: #selector(singleStep), keyEquivalent: "."
        )
        step.keyEquivalentModifierMask = []
        step.target = self
        let restart = simulationMenu.addItem(
            withTitle: "Restart Simulation", action: #selector(restartSimulation), keyEquivalent: "r"
        )
        restart.target = self
        simulationMenu.addItem(.separator())
        simulationMenu.addItem(withTitle: "Record Authored Run…",
                               action: #selector(recordAuthoredReplay), keyEquivalent: "").target = self
        simulationMenu.addItem(withTitle: "Open or Verify Replay…",
                               action: #selector(openRecordedReplay), keyEquivalent: "").target = self
        let simulationItem = NSMenuItem()
        simulationItem.submenu = simulationMenu
        mainMenu.addItem(simulationItem)

        let viewMenu = NSMenu(title: "View")
        let inspect = viewMenu.addItem(
            withTitle: "Simulation State", action: #selector(toggleStateInspector), keyEquivalent: "i"
        )
        inspect.target = self
        viewMenu.addItem(withTitle: "Export State Samples…", action: #selector(exportStateSamples),
                         keyEquivalent: "").target = self
        let camera = viewMenu.addItem(
            withTitle: "Reset Camera", action: #selector(resetCameraAction), keyEquivalent: "0"
        )
        camera.target = self
        let viewItem = NSMenuItem()
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)
        NSApplication.shared.mainMenu = mainMenu
    }

    @objc private func undoExperiment() { activeNetwork?.editHistory(redo:false);activeStudy?.editHistory(redo:false) }
    @objc private func redoExperiment() { activeNetwork?.editHistory(redo:true);activeStudy?.editHistory(redo:true) }
    @objc private func recoverExperiments() {
        for url in RecoverySlot.available() {
            do {
                let slot=try RecoverySlot.claim(url), id=UUID()
                switch slot.kind {
                case .network:
                    let editor=NumiNetworkWindow(.example(.thermal));try editor.restore(slot)
                    editor.onClose={ [weak self] in self?.recoveredNetworks.removeValue(forKey:id) }
                    editor.onStudy={ [weak self] study in self?.presentStudy(study) }
                    recoveredNetworks[id]=editor;editor.present()
                case .study:
                    let editor=try NumiStudyWindow.recovered(slot)
                    editor.onClose={ [weak self] in self?.studies.removeValue(forKey:id) }
                    studies[id]=editor;editor.present()
                }
            } catch { showFailure("Could not restore \(url.lastPathComponent) · \(error.localizedDescription)") }
        }
    }
    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        if item.action == #selector(undoExperiment) { return activeNetwork?.canUndo==true || activeStudy?.canUndo==true }
        if item.action == #selector(redoExperiment) { return activeNetwork?.canRedo==true || activeStudy?.canRedo==true }
        if item.action == #selector(recoverExperiments) { return !RecoverySlot.available().isEmpty }
        if item.action == #selector(compareCurrent) { return activeNetwork != nil || (hasPresentedFrame && activeChoice?.projectFolder != nil) }
        if (activeNetwork != nil || studies.values.contains(where: { $0.isKey })),
           [#selector(togglePause), #selector(singleStep), #selector(restartSimulation), #selector(resetCameraAction),
            #selector(editRobotProject), #selector(exportRobotProject), #selector(openRecordedReplay),
            #selector(recordAuthoredReplay), #selector(toggleStateInspector), #selector(exportStateSamples)].contains(item.action) {
            return false
        }
        if item.action == #selector(togglePause) {
            item.title = paused ? "Resume" : "Pause"
            return !reconfiguring || paused
        }
        if item.action == #selector(toggleStateInspector) {
            item.state = stateInspector.superview != nil && !stateInspector.isHidden ? .on : .off
            return true
        }
        if item.action == #selector(exportStateSamples) {
            return !stateSamples.isEmpty && !reconfiguring
        }
        if item.action == #selector(openRobotProject) {
            return canOpenFile
        }
        if item.action == #selector(exportRobotProject) || item.action == #selector(editRobotProject) {
            guard let folder = activeChoice?.projectFolder,
                  !importingModel && !reconfiguring && !trainingActive && !replayBusy else { return false }
            return item.action != #selector(editRobotProject) ||
                (try? NumiRobotProject.read(from: folder)) != nil
        }
        if item.action == #selector(recordAuthoredReplay) {
            guard let choice = activeChoice, choice.projectFolder != nil else { return false }
            return !reconfiguring && !trainingActive && !importingModel && !replayBusy &&
                installedPolicyURL == nil &&
                numiWindowArgumentValue("--action-clip", in: choice.launchArguments) != nil
        }
        if item.action == #selector(openRecordedReplay) {
            guard let folder = activeChoice?.projectFolder else { return false }
            return !reconfiguring && !trainingActive && !importingModel && !replayBusy &&
                !NumiWindowReplayRecord.folders(in: folder).isEmpty
        }
        if item.action == #selector(singleStep) {
            return paused && !reconfiguring && !trainingActive
        }
        if item.action == #selector(restartSimulation) {
            return canRestart && !reconfiguring && !trainingActive
        }
        return true
    }

    @objc private func openReleases() {
        if let releases = URL(string: "https://github.com/Numi2/numi-lab/releases") {
            NSWorkspace.shared.open(releases)
        }
    }

    private var frontDocumentWindow: NSWindow? {
        NSApp.keyWindow ?? NSApp.orderedWindows.first(where: { $0.isVisible && $0.canBecomeKey })
    }
    @objc private func closeFromMenu() {
        if let key = frontDocumentWindow,
           key === clothWindow?.window || clothDocuments.values.contains(where: { $0.window === key }) {
            key.performClose(nil)
            return
        }
        if let bench=benchWindows.values.first(where:{$0.window.isKeyWindow}) {bench.window.performClose(nil)}
        else if let effort=effortWindows.values.first(where:{ $0.window.isKeyWindow }) { effort.window.performClose(nil) }
        else if startWindow?.isKey == true { startWindow?.close() }
        else if let study = studies.values.first(where: { $0.isKey }) { study.close() }
        else if let editor=activeNetwork { editor.close() }
        else { closeWindow() }
    }

    @objc private func quitFromMenu() { closeWindow() }
    private func mayQuitWorkspace() -> Bool { studies.values.allSatisfy { $0.mayClose() } && networks.allSatisfy { $0.mayQuit() } }
    func windowShouldClose(_ sender: NSWindow) -> Bool { mayQuitWorkspace() }
    func applicationWillTerminate(_ notification:Notification) {
        for editor in studies.values { editor.finish() };for editor in networks { editor.finish() }
    }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        mayQuitWorkspace() ? .terminateNow : .terminateCancel
    }

    func checkEffortProject(_ url:URL, completion:@escaping (Bool)->Void) {
        if url.standardizedFileURL == numiWindowAppResources()?.appending(path: "Examples/Mounted Panda.numieffort").standardizedFileURL {
            guard checkStartButton(.effort) else { completion(false); return }
        } else { application(NSApp, open: [url]) }
        guard let editor=effortWindows.values.first,editor.window.isVisible else { completion(false);return }
        Task { @MainActor in
            do {
                editor.window.displayIfNeeded()
                let record=editor.record
                try await Task.detached { try record.verify() }.value
                editor.window.close();completion(true)
            } catch { FileHandle.standardError.write(Data(error.localizedDescription.utf8));completion(false) }
        }
    }

    func checkStudyProject(_ url: URL, completion: @escaping (Bool) -> Void) {
        if let stage=ProcessInfo.processInfo.environment["NUMI_CHECK_EDITOR_STAGE"],
           ProcessInfo.processInfo.environment["NUMI_RECOVERY_DIRECTORY"] != nil {
            Task { @MainActor in
                do {
                    @MainActor func invoke(_ action:Selector) {
                        let item=NSApp.mainMenu?.items.flatMap { $0.submenu?.items ?? [] }.first(where: { $0.action==action })
                        if let item, self.validateMenuItem(item) { _=NSApp.sendAction(action,to:item.target,from:item) }
                    }
                    if stage=="checkpoint" {
                        self.presentNetwork(.example(.electrothermal))
                        for _ in 0..<30 where self.activeNetwork == nil { try await Task.sleep(for:.milliseconds(100)) }
                        guard let net=self.activeNetwork else { throw NetworkError("Network window did not become key.") }
                        try net.prepareJournalCheck(undo:{ invoke(#selector(self.undoExperiment)) },redo:{ invoke(#selector(self.redoExperiment)) })
                        self.application(NSApp,open:[url])
                        for _ in 0..<30 where self.activeStudy == nil { try await Task.sleep(for:.milliseconds(100)) }
                        guard let editor=self.activeStudy else { throw NetworkError("Study window did not become key.") }
                        try editor.prepareJournalCheck(undo:{ invoke(#selector(self.undoExperiment)) },redo:{ invoke(#selector(self.redoExperiment)) })
                        guard RecoverySlot.available().isEmpty else { throw NetworkError("A live editor's recovery slot could be claimed.") }
                        try Data("ready".utf8).write(to:RecoverySlot.root.appending(path:"checkpoint-ready"),options:.atomic)
                        return  // External harness terminates this isolated test process.
                    }
                    guard stage=="restore",RecoverySlot.available().count==2 else { throw NetworkError("Expected both interrupted documents.") }
                    self.recoverExperiments()
                    guard let editor=self.studies.values.first,let net=self.recoveredNetworks.values.first else { throw NetworkError("Failed to restore both editor windows.") }
                    try net.verifyRecoveredCheck()
                    try editor.verifyRecoveredCheck(at:RecoverySlot.root.appending(path:"recovered.numistudy"))
                    editor.close();net.close()
                    FileHandle.standardError.write(Data("network and study undo, redo, interrupted-session restore, save and replay passed\n".utf8))
                    completion(true)
                } catch {
                    FileHandle.standardError.write(Data("editor check failed: \(error)\n".utf8))
                    completion(false)
                }
            }
            return
        }

        showStart()
        guard startWindow?.checkButton(.heater) == true, let example = studies.values.first else { completion(false); return }
        example.check { [weak self] examplePassed in
            guard examplePassed, let self else { completion(false); return }
            self.application(NSApp, open:[url])
            guard let shared = self.studies.values.first(where: { $0.documentURL?.standardizedFileURL == url.standardizedFileURL }) else { completion(false); return }
            shared.check(completion)
        }
    }

    func checkNetworkProject(_ url: URL, completion: @escaping (Bool) -> Void) {
        do {
            let doc = try NetworkDocument.read(url)
            let model = doc.model
            let example: NumiStartWindow.Example
            switch model.domain {
            case .thermal: example = .cooling
            case .electrical: example = .circuit
            case .electrothermal: example = .heaterNetwork
            }
            guard checkStartButton(example), let networkWindow else { completion(false); return }
            networkWindow.check(.example(model.domain)) { [weak self] passed in
                guard passed, let self else { completion(false); return }
                self.importRobotOrProject(at: url) { error in
                    FileHandle.standardError.write(Data("Network open failed: \(error)\n".utf8))
                }
                networkWindow.check(model, recording: doc.recording) { verified in
                    networkWindow.close()
                    completion(verified)
                }
            }
        } catch { completion(false) }
    }

    func checkStartButton(_ item: NumiStartWindow.Example) -> Bool {
        showStart()
        return startWindow?.checkButton(item) == true
    }

    private func runBundledPanda() {
        if startSceneRuntime != nil {
            afterFirstSceneFrame = { [weak self] in self?.runBundledPanda() }
            showScene()
            return
        }
        startSceneImport(message: "Opening Panda tabletop…") { library, resources in
            let source = resources.appending(path: "Examples/Panda Tabletop.numiproject")
            let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "current"
            let destination = library.appending(path: "starter-panda-" + build + ".numiproject")
            let files = FileManager.default
            try files.createDirectory(at: library, withIntermediateDirectories: true)
            if !files.fileExists(atPath: destination.path) {
                let temp = library.appending(path: "." + UUID().uuidString)
                defer { try? files.removeItem(at: temp) }
                try files.copyItem(at: source, to: temp)
                do { try files.moveItem(at: temp, to: destination) }
                catch { if !files.fileExists(atPath: destination.path) { throw error } }
            }
            guard let scene = numiWindowReadScene(at: destination.appending(path: "starter-panda-tabletop-" + build + ".numi-window.json"))
            else { throw CocoaError(.fileReadCorruptFile) }
            return scene
        }
    }

    @objc private func showStart() {
        var actions: [NumiStartWindow.Example: () -> Void] = [
            .lift: { [weak self] in
                do { var doc=BenchProject.example(); try doc.run(); self?.presentBench(doc,name:"Motor-driven lift") }
                catch { self?.showFailure(error.localizedDescription) }
            },
            .measuredLift: { [weak self] in
                if let url = numiWindowAppResources()?.appending(path:"Examples/Measured lift.numibench") {
                    self?.importRobotOrProject(at:url)
                }
            },
            .mechanism: { [weak self] in self?.chooseMechanism() },
            .viewer: { [weak self] in self?.showScene() },
            .panda: { [weak self] in self?.runBundledPanda() },
            .effort: { [weak self] in
                if let url = numiWindowAppResources()?.appending(path:"Examples/Mounted Panda.numieffort") {
                    self?.importRobotOrProject(at:url)
                }
            },
            .pendulum: { [weak self] in
                if let folder = numiWindowAppResources()?.appending(path:"Scenes/Bench Pendulum.numiproject") {
                    self?.compareRobot(folder)
                }
            },
            .circuit: { [weak self] in self?.newCircuit() },
            .cooling: { [weak self] in self?.newHeat() },
            .heaterNetwork: { [weak self] in self?.newHeater() },
            .coupledHeaters: { [weak self] in
                guard let self, let resources = numiWindowAppResources() else { return }
                do {
                    let model = try NetworkProject.read(resources.appending(path: "Examples/Coupled heaters.numinet"))
                    self.presentNetwork(model)
                } catch { self.showFailure(error.localizedDescription) }
            },
            .heater: { [weak self] in
                do { self?.presentStudy(try DesignStudy.make(.example(.electrothermal))) }
                catch { self?.showFailure(error.localizedDescription) }
            },
            .fit: { [weak self] in self?.fitThermalCSV() }
        ]
        actions[.cloth] = clothAction()
        startWindow?.close()
        startWindow = NumiStartWindow(actions: actions, recent: NumiRecentDocuments.current,
            openFile: { [weak self] in self?.openRobotProject() },
            reopen: { [weak self] url in self?.application(NSApp, open: [url]) })
        startWindow?.present()
    }

    @objc private func showTowel() { clothAction()?() }

    private func clothAction() -> (() -> Void)? {
        guard let root = numiWindowAppResources(), FileManager.default.isExecutableFile(
            atPath: root.deletingLastPathComponent().appendingPathComponent("Helpers/numi-panda-cloth").path) else {return nil}
        return { [weak self] in guard let self else {return}
            self.pauseSceneForExperiment()
            if self.clothWindow == nil {self.clothWindow = NumiClothWindow(resources:root)}
            self.clothWindow?.present()
        }
    }

    @objc private func fitThermalCSV() {
        StudyCSVSelection.openThermalFit(present:{ [weak self] study in self?.presentStudy(study) },
                                        failure:{ [weak self] message in self?.showFailure(message) })
    }

    private func pauseSceneForExperiment() {
        if hasPresentedFrame && !paused && !reconfiguring { togglePause() }
    }

    private func presentStudy(_ study: DesignStudy, url: URL? = nil) {
        pauseSceneForExperiment()
        let id = UUID(), editor = NumiStudyWindow(study, url: url)
        editor.onClose = { [weak self] in self?.studies.removeValue(forKey:id) }
        studies[id] = editor
        if let url { NumiRecentDocuments.remember(url) }
        editor.present()
    }

    private func compareRobot(_ folder: URL) {
        Task { @MainActor in
          do {
            let model = try await Task.detached(priority: .userInitiated) { try StudyRobot(folder) }.value
            var selected: String?
            if let channels = model.settings.action_channels, channels.count > 1 {
                let a = NSAlert(), menu = NSPopUpButton()
                a.messageText = "Which joint position should the comparison track?"
                menu.addItems(withTitles: channels.map(\.joint)); a.accessoryView = menu
                a.addButton(withTitle:"Compare"); a.addButton(withTitle:"Cancel")
                guard a.runModal() == .alertFirstButtonReturn else { return }
                selected = menu.titleOfSelectedItem
            }
            let channel = selected
            let study = try await Task.detached(priority: .userInitiated) { try model.makeStudy(channel:channel) }.value
            presentStudy(study)
          } catch { showFailure(error.localizedDescription) }
        }
    }

    @objc private func compareCurrent() {
        if let editor=activeNetwork { editor.compare() }
        else if let folder = activeChoice?.projectFolder { compareRobot(folder) }
    }

    @objc private func newHeater() { presentNetwork(.example(.electrothermal)) }
    @objc private func newHeat() { presentNetwork(.example(.thermal)) }
    @objc private func newCircuit() { presentNetwork(.example(.electrical)) }

    @discardableResult private func presentNetwork(_ project: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) -> Bool {
        pauseSceneForExperiment()
        if let networkWindow { return networkWindow.show(project, recording: recording) }
        let editor = NumiNetworkWindow(project, recording: recording)
        editor.onStudy = { [weak self] study in self?.presentStudy(study) }
        editor.onClose = { [weak self] in self?.networkWindow = nil }
        networkWindow = editor
        editor.present()
        return true
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        let supported = NumiRecentDocuments.supportedExtensions
        pendingDocuments.append(contentsOf: urls.filter { supported.contains($0.pathExtension.lowercased()) })
        openPendingDocuments()
    }

    private func openPendingDocuments() {
        guard !closed else { return }
        while let first = pendingDocuments.first, !importingModel, !trainingActive {
            if startSceneRuntime != nil {
                guard NumiRecentDocuments.opensInWorkbench(first) else { showScene(); return }
            } else if !hasPresentedFrame || reconfiguring { return }
            importRobotOrProject(at: pendingDocuments.removeFirst())
        }
    }

    private static let projectType = UTType(exportedAs: "com.numilab.robot-project", conformingTo: .package)
    private static let urdfType = UTType(filenameExtension: "urdf") ?? .xml

    private func presentBench(_ doc:BenchProject,name:String) {
        pauseSceneForExperiment()
        let editor=BenchWindow(doc,name:name),id=UUID()
        editor.onClose={ [weak self] in self?.benchWindows.removeValue(forKey:id) }
        benchWindows[id]=editor;editor.present()
    }
    private func chooseMechanism() {
        let panel=NSOpenPanel();panel.allowedContentTypes=[.xml,Self.urdfType];panel.title="Inspect a mechanism";guard panel.runModal() == .OK,let url=panel.url else{return}
        openMechanism(url)
    }
    private func openMechanism(_ url:URL) {
        Task {do {
            let doc=try await Task.detached { var d=BenchProject(mechanism:try MechanismRecord.load(url));try d.run();return d }.value
            presentBench(doc,name:url.lastPathComponent)
        }catch {showFailure(error.localizedDescription)}}
    }
    func checkClothDocument(_ url: URL, completion: @escaping (Bool) -> Void) {
        application(NSApp, open: [url])
        Task {
            for _ in 0..<150 {
                if let document = clothDocuments.values.first(where: { $0.session.recording != nil }) {
                    document.present()
                    await Task.yield()
                    guard (startSceneRuntime != nil || (paused && window.isVisible)) && document.window.isVisible else {
                        FileHandle.standardError.write(Data("Cloth document or workspace is hidden.\n".utf8))
                        completion(false); return
                    }
                    if frontDocumentWindow === document.window {
                        closeFromMenu()
                    } else {
                        // A locked desktop can display a window but denies it keyboard focus.
                        FileHandle.standardError.write(Data("Desktop focus unavailable; exercised the document close button.\n".utf8))
                        document.window.performClose(nil)
                    }
                    let closedDocument = (startSceneRuntime != nil || window.isVisible) && !document.window.isVisible && clothDocuments.isEmpty
                    if !closedDocument {
                        FileHandle.standardError.write(Data("Close did not dismiss the cloth document independently.\n".utf8))
                    }
                    completion(closedDocument)
                    return
                }
                try? await Task.sleep(for: .milliseconds(50))
            }
            FileHandle.standardError.write(Data("Cloth recording did not finish opening.\n".utf8))
            completion(false)
        }
    }
    func checkBench(_ url:URL, completion:@escaping (Bool)->Void) {
        do {
            guard checkStartButton(.lift),let example=benchWindows.values.first(where:{$0.window.isVisible}),example.check?()==true else{completion(false);return}
            example.window.close()
            let measuredStarter=url.standardizedFileURL == numiWindowAppResources()?.appending(path:"Examples/Measured lift.numibench").standardizedFileURL
            if measuredStarter {
                guard checkStartButton(.measuredLift) else {completion(false);return}
            } else {
                let doc=try BenchProject.read(url);try doc.verify();presentBench(doc,name:url.lastPathComponent)
                if let lift = doc.lift, let trial = lift.trials.first, trial.samples.contains(where: { $0.position == nil }),
                   trial.samples.compactMap(\.position).count >= 2,
                   let editor = benchWindows.values.first(where: { $0.window.isVisible }) {
                    Task {
                        let ok = await editor.checkLiftReadings(lift)
                        FileHandle.standardError.write(Data((ok ? "Inspected peak and adjacent acquired lift readings.\n" : "Lift reading navigation failed.\n").utf8))
                        completion(ok)
                    }
                    return
                }
                if let lift = doc.lift, lift.currentResponse?.stopForecast != nil,
                   let editor = benchWindows.values.first(where: { $0.window.isVisible }) {
                    Task {
                        let ok = (try? await editor.checkCurrentComparison(lift)) == true
                        FileHandle.standardError.write(Data((ok ? "Switched current forecasts and inspected the measured peak.\n" : "Lift current comparison failed.\n").utf8))
                        completion(ok)
                    }
                    return
                }
                if let m=doc.mechanism,let inspection=m.inspection,inspection.peaks.contains(where:{$0.row>=0}),
                  let editor=benchWindows.values.first(where:{$0.window.isVisible}) {
                    Task {
                        let ok=await editor.checkPeakButton()
                        FileHandle.standardError.write(Data((ok ? "Pressed Inspect worst error and displayed the exact solver frame.\n":"Peak inspector accessibility action failed.\n").utf8))
                        completion(ok)
                    };return
                }
            }
            Task {
                for _ in 0..<100 {
                    if benchWindows.values.contains(where:{$0.window.isVisible}){completion(true);return}
                    try? await Task.sleep(for:.milliseconds(50))
                }
                completion(false)
            }
        }catch{FileHandle.standardError.write(Data(error.localizedDescription.utf8));completion(false)}
    }
    @objc private func newJointEffort() {
        do {
            guard let request = try EffortImport.choose() else { return }
            Task {
                do {
                    _ = try await Task.detached(priority: .userInitiated) { try request.save() }.value
                    self.importRobotOrProject(at: request.output)
                } catch { self.showFailure(error.localizedDescription) }
            }
        } catch { showFailure(error.localizedDescription) }
    }

    @objc private func openRobotProject() {
        guard canOpenFile else { return }
        let panel = NSOpenPanel()
        panel.title = "Open Model or Project"
        panel.message = "Choose a cloth recording, workbench recording, joint effort comparison, design study, network experiment, SPICE RC netlist, robot project, URDF, or supported MJCF model."
        panel.allowedContentTypes = [.numiCloth,.numiBench,.numiEffort,.numiStudy, Self.networkType, Self.urdfType, .xml, Self.projectType] + NumiSPICE.extensions.compactMap { UTType(filenameExtension:$0) }
        panel.beginSheetModal(for: startWindow?.filePanelParent ?? window) { [weak self] response in
            guard let self, response == .OK, let url = panel.url else { return }
            self.application(NSApp, open: [url])
        }
    }

    func importRobotOrProject(at url: URL, onError: ((Error) -> Void)? = nil) {
        do {
            openedDocument = true
            startWindow?.close()
            if url.pathExtension.lowercased() == "numicloth" {
                guard let resources = numiWindowAppResources() else { throw CocoaError(.fileNoSuchFile) }
                let id = UUID(), document = NumiClothWindow(resources: resources)
                document.onClose = { [weak self] in self?.clothDocuments.removeValue(forKey: id) }
                pauseSceneForExperiment()
                clothDocuments[id] = document
                document.window.title = url.deletingPathExtension().lastPathComponent
                document.present()
                document.session.openRecording(url) { NumiRecentDocuments.remember(url) }
            } else if url.pathExtension.lowercased()=="numibench" {
                Task {
                    do {
                        let doc=try await Task.detached(priority:.userInitiated){
                            let doc=try BenchProject.read(url)
                            try doc.verify()
                            return doc
                        }.value
                        self.presentBench(doc,name:url.lastPathComponent)
                        NumiRecentDocuments.remember(url)
                    } catch {if let onError {onError(error)} else {self.showFailure(error.localizedDescription)}}
                }
            }else if url.pathExtension.lowercased()=="numieffort" {
                pauseSceneForExperiment()
                let editor=try EffortWindow(JointEffortRecord.read(url),name:url.lastPathComponent)
                let id=UUID()
                editor.onClose={ [weak self] in self?.effortWindows.removeValue(forKey:id) }
                effortWindows[id]=editor;editor.present()
                NumiRecentDocuments.remember(url)
            } else if url.pathExtension.lowercased() == "numistudy" {
                presentStudy(try DesignStudy.read(url), url:url)
            } else if (["numinet"] + NumiSPICE.extensions).contains(url.pathExtension.lowercased()) {
                let document = try NetworkDocument.read(url)
                if presentNetwork(document.model, recording: document.recording) { NumiRecentDocuments.remember(url) }
            } else if url.pathExtension.lowercased() == "numiproject" {
                try prepareRobotProject(from: url, settings: NumiRobotProject.read(from: url),
                                        onError: onError)
            } else {
                let candidate = url.deletingPathExtension().appendingPathExtension("srdf")
                let srdf = url.pathExtension.lowercased() == "urdf" &&
                    FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
                startSceneImport(message: "Importing robot…", onError: { [weak self] error in
                    if let onError {onError(error)}
                    else if url.pathExtension.lowercased()=="xml" {self?.openMechanism(url)}
                    else {self?.presentProjectError(error)}
                }, recentURL: url) { library, resources in
                    try importRobotProject(source: url, srdf: srdf, settings: nil,
                                           name: nil, library: library, resources: resources)
                }
            }
        } catch {
            if let onError { onError(error) } else { presentProjectError(error) }
        }
    }

    private func prepareRobotProject(
        from folder: URL, settings: NumiRobotProject, name: String? = nil,
        onError: ((Error) -> Void)? = nil
    ) throws {
        guard settings.isValid else {
            throw CocoaError(.validationNumberTooLarge, userInfo: [
                NSLocalizedDescriptionKey: "Enter a cube mass from 0.01 to 1 kg and friction from 0 to 4.",
            ])
        }
        let mjcf = settings.source_format == "mjcf"
        let source: URL
        if mjcf, let entry = settings.authored_entry {
            guard !entry.isEmpty, entry != ".", entry != "..", !entry.contains("/") else {
                throw CocoaError(.fileReadCorruptFile)
            }
            source = folder.appending(path: "source/authored").appending(path: entry)
        } else {
            source = folder.appending(path: mjcf ? "source/model.xml" : "source/model.urdf")
        }
        let parent = folder.resolvingSymlinksInPath().standardizedFileURL.path + "/"
        guard source.resolvingSymlinksInPath().path.hasPrefix(parent),
              try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
        else { throw CocoaError(.fileReadCorruptFile) }
        let candidate = folder.appending(path: "source/model.srdf")
        let srdf = !mjcf && FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
        if let srdf, !srdf.resolvingSymlinksInPath().path.hasPrefix(parent) {
            throw CocoaError(.fileReadCorruptFile)
        }
        startSceneImport(message: "Compiling experiment…", onError: onError, recentURL: folder) { library, resources in
            try importRobotProject(source: source, srdf: srdf, settings: settings,
                                          name: name ?? settings.name, library: library, resources: resources,
                                          replaysFrom: name == nil ? folder : nil)
        }
    }

    @objc private func exportRobotProject() {
        guard let choice = activeChoice, let folder = choice.projectFolder else { return }
        let panel = NSSavePanel()
        panel.title = "Export Robot Project"
        panel.nameFieldStringValue = choice.robotName.replacingOccurrences(of: "/", with: "-")
        panel.allowedContentTypes = [Self.projectType]
        panel.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .OK, let url = panel.url else { return }
            do {
                // Write to a sibling so a failed copy cannot replace a previous export.
                let temporary = url.deletingLastPathComponent().appending(path: "." + UUID().uuidString)
                let files = FileManager.default
                defer { try? files.removeItem(at: temporary) }
                try files.copyItem(at: folder, to: temporary)
                if files.fileExists(atPath: url.path) {
                    _ = try files.replaceItemAt(url, withItemAt: temporary)
                } else {
                    try files.moveItem(at: temporary, to: url)
                }
                NumiRecentDocuments.remember(url)
                self.showPolicyStatus("Exported \(url.lastPathComponent)")
            } catch {
                self.presentProjectError(error)
            }
        }
    }

    @objc private func editRobotProject() {
        guard let choice = activeChoice, let folder = choice.projectFolder else { return }
        do {
            let settings = try NumiRobotProject.read(from: folder)
            if settings.profile == "panda_tabletop" {
                editPandaProject(from: folder, settings: settings, title: choice.robotName)
                return
            }
            let alert = NSAlert()
            alert.messageText = "Save an Experiment Copy"
            alert.informativeText = settings.positionServos
                ? "Amplitude sets the first joint’s position oscillation as a fraction of its command range. Floor impact and sliding forces are experimental."
                : "Effort sets the first actuated joint’s sine-wave amplitude as a fraction of its effort limit."
            alert.addButton(withTitle: "Save Copy and Run")
            alert.addButton(withTitle: "Cancel")
            let name = NSTextField(string: choice.robotName + " Copy")
            let gravity = NSTextField(string: String(settings.gravity))
            let friction = NSTextField(string: String(settings.friction))
            let effort = NSTextField(string: String(settings.effort))
            let form = NSGridView(views: [
                [NSTextField(labelWithString: "Name"), name],
                [NSTextField(labelWithString: "Gravity (m/s²)"), gravity],
                [NSTextField(labelWithString: "Static friction"), friction],
                [NSTextField(labelWithString: settings.positionServos ? "Position amplitude" : "Normalized effort"), effort],
            ])
            name.widthAnchor.constraint(greaterThanOrEqualToConstant: 200).isActive = true
            form.rowSpacing = 7
            alert.accessoryView = form
            alert.beginSheetModal(for: window) { [weak self] response in
                guard let self, response == .alertFirstButtonReturn else { return }
                let title = name.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !title.isEmpty, let g = Double(gravity.stringValue),
                      let f = Double(friction.stringValue), let e = Double(effort.stringValue),
                      NumiRobotProject(gravity: g, friction: f, effort: e).isValid else {
                    self.presentProjectError(CocoaError(.validationNumberTooLarge, userInfo: [
                        NSLocalizedDescriptionKey: "Enter a name, gravity from 0 to 100, friction from 0 to 4, and effort from −1 to 1.",
                    ]))
                    return
                }
                do {
                    try self.prepareRobotProject(from: folder,
                        settings: NumiRobotProject(source_format: settings.source_format,
                            authored_entry: settings.authored_entry,
                            uses_authored_friction: settings.uses_authored_friction == true && f == settings.friction,
                            gravity: g, friction: f, effort: e), name: title)
                } catch {
                    self.presentProjectError(error)
                }
            }
        } catch {
            presentProjectError(error)
        }
    }

    private func editPandaProject(from folder: URL, settings: NumiRobotProject, title: String) {
        let alert = NSAlert()
        alert.messageText = "Save a Panda Tabletop Experiment"
        alert.informativeText = "Choose the arm model and cube properties for this experiment copy."
        alert.addButton(withTitle: "Save Copy and Run")
        alert.addButton(withTitle: "Cancel")
        let name = NSTextField(string: title + " Copy")
        let inertia = NSPopUpButton()
        inertia.addItems(withTitles: ["Panda · measured-motion model", "Franka FER · original model"])
        inertia.selectItem(at: settings.panda_inertia == "panda-identified-v1" ? 0 : 1)
        let mass = NSTextField(string: String(settings.panda_cube_mass_kg ?? 0.1))
        let friction = NSTextField(string: String(settings.panda_cube_static_friction ?? 0.7))
        let form = NSGridView(views: [
            [NSTextField(labelWithString: "Name"), name],
            [NSTextField(labelWithString: "Arm model"), inertia],
            [NSTextField(labelWithString: "Cube mass (kg)"), mass],
            [NSTextField(labelWithString: "Cube static friction"), friction],
        ])
        name.widthAnchor.constraint(greaterThanOrEqualToConstant: 200).isActive = true
        form.rowSpacing = 7
        alert.accessoryView = form
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            let title = name.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            var updated = settings
            updated.panda_inertia = inertia.indexOfSelectedItem == 0 ? "panda-identified-v1" : "fer-v1"
            updated.panda_cube_mass_kg = Float(mass.stringValue)
            updated.panda_cube_static_friction = Float(friction.stringValue)
            guard !title.isEmpty, updated.panda_cube_mass_kg != nil,
                  updated.panda_cube_static_friction != nil, updated.isValid else {
                self.presentProjectError(CocoaError(.validationNumberTooLarge, userInfo: [
                    NSLocalizedDescriptionKey: "Enter a name, cube mass from 0.01 to 1 kg, and friction from 0 to 4.",
                ]))
                return
            }
            // Leave untouched defaults implicit so an identical copy keeps the
            // same native material layout as the original.
            if settings.panda_cube_mass_kg == nil, updated.panda_cube_mass_kg == 0.1 {
                updated.panda_cube_mass_kg = nil
            }
            if settings.panda_cube_static_friction == nil, updated.panda_cube_static_friction == 0.7 {
                updated.panda_cube_static_friction = nil
            }
            do {
                try self.prepareRobotProject(from: folder, settings: updated, name: title)
            } catch {
                self.presentProjectError(error)
            }
        }
    }

    private func presentProjectError(_ error: Error) {
        showPolicyStatus("Project operation failed")
        NSAlert(error: error).beginSheetModal(for: window)
    }

    private func startSceneImport(
        message: String, onError: ((Error) -> Void)? = nil, recentURL: URL? = nil,
        operation: @escaping @Sendable (URL, URL) throws -> NumiWindowSceneChoice
    ) {
        guard !importingModel, let resources = numiWindowAppResources() else { return }
        importingModel = true
        setConfigurationControlsEnabled(false)
        showPolicyStatus(message)
        let library = numiWindowSceneDirectory()
        Task {
            defer {
                importingModel = false
                if !reconfiguring { setConfigurationControlsEnabled(true) }
                openPendingDocuments()
            }
            do {
                let scene = try await Task.detached(priority: .userInitiated) {
                    try operation(library, resources)
                }.value
                guard !closed else { return }
                if !sceneChoices.contains(where: { $0.id == scene.id }) {
                    sceneChoices.append(scene)
                    if let toolbar = window.toolbar, robotSelector == nil {
                        for (index, item) in [
                            Self.robotSelectorToolbarItem, Self.sceneSelectorToolbarItem,
                            Self.taskSelectorToolbarItem,
                        ].enumerated() {
                            toolbar.insertItem(withItemIdentifier: item, at: min(index + 2, toolbar.items.count))
                        }
                    } else if let robotSelector {
                        configureRobotSelector(robotSelector)
                    }
                }
                if let recentURL { NumiRecentDocuments.remember(recentURL) }
                requestScene(scene)
            } catch {
                guard !closed else { return }
                showPolicyStatus("Scene import failed")
                if let onError { onError(error) }
                else { await NSAlert(error: error).beginSheetModal(for: window) }
            }
        }
    }

    @objc private func singleStep() {
        guard paused, !reconfiguring, !trainingActive else { return }
        onStepRequested?()
    }

    @objc private func toggleStateInspector() {
        if stateInspector.superview == nil {
            stateInspector.material = .hudWindow
            stateInspector.blendingMode = .withinWindow
            stateInspector.state = .active
            stateInspector.wantsLayer = true
            stateInspector.layer?.cornerRadius = 8
            stateInspector.translatesAutoresizingMaskIntoConstraints = false
            stateLabel.translatesAutoresizingMaskIntoConstraints = false
            stateLabel.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
            stateLabel.maximumNumberOfLines = 4
            stateLabel.lineBreakMode = .byTruncatingTail
            view.addSubview(stateInspector)
            stateChannel.target = self
            stateChannel.action = #selector(updateStatePlot)
            stateChannel.controlSize = .small
            statePlot.translatesAutoresizingMaskIntoConstraints = false
            statePlot.heightAnchor.constraint(equalToConstant: 54).isActive = true
            statePlot.widthAnchor.constraint(greaterThanOrEqualToConstant: 220).isActive = true
            let chart = NSStackView(views: [stateLabel, stateChannel, statePlot])
            chart.orientation = .vertical
            chart.alignment = .leading
            chart.spacing = 5
            chart.translatesAutoresizingMaskIntoConstraints = false
            stateInspector.addSubview(chart)
            NSLayoutConstraint.activate([
                stateInspector.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 16),
                stateInspector.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -16),
                stateInspector.trailingAnchor.constraint(lessThanOrEqualTo: view.trailingAnchor, constant: -16),
                chart.leadingAnchor.constraint(equalTo: stateInspector.leadingAnchor, constant: 12),
                chart.trailingAnchor.constraint(equalTo: stateInspector.trailingAnchor, constant: -12),
                chart.topAnchor.constraint(equalTo: stateInspector.topAnchor, constant: 10),
                chart.bottomAnchor.constraint(equalTo: stateInspector.bottomAnchor, constant: -10),
                statePlot.trailingAnchor.constraint(equalTo: chart.trailingAnchor),
            ])
        } else {
            stateInspector.isHidden.toggle()
        }
        onStateInspectionChanged?(!stateInspector.isHidden)
    }

    fileprivate func showStateSample(_ sample: NumiStateSample) {
        if let last = stateSamples.last, sample.tick <= last.tick {
            stateSamples.removeAll(keepingCapacity: true)
        }
        stateSamples.append(sample)
        if stateSamples.count > 300 { stateSamples.removeFirst() }
        if stateChannel.numberOfItems != sample.configuration.count + 1 {
            stateChannel.removeAllItems()
            stateChannel.addItems(withTitles:
                sample.configuration.indices.map { "Coordinate \($0 + 1)" } + ["Peak normal force (N)"])
        }
        let joints = sample.configuration.prefix(9).map {
            String(format: "%+.3f", $0)
        }.joined(separator: "  ")
        var text = "Tick \(sample.tick)   Contacts \(sample.contactCount.map(String.init) ?? "—")"
        text += "\nq   \(joints)"
        if let force = sample.peakNormalForce, let a = sample.bodyA, let b = sample.bodyB {
            text += "\nPeak normal load   " + String(format: "%.2f N", force) + " · \(a) / \(b)"
        }
        if sample.scenePosition.count == 3 {
            let xyz = sample.scenePosition.map { String(format: "%+.3f", $0) }.joined(separator: "  ")
            text += "\nFirst scene body (m)   \(xyz)"
        }
        stateLabel.stringValue = text
        updateStatePlot()
    }

    @objc private func updateStatePlot() {
        let index = stateChannel.indexOfSelectedItem
        guard index >= 0 else { return }
        statePlot.values = stateSamples.compactMap { sample in
            let value = index < sample.configuration.count
                ? sample.configuration[index] : sample.peakNormalForce
            return value.map { (sample.tick, $0) }
        }
    }

    @objc private func exportStateSamples() {
        guard let first = stateSamples.first else { return }
        let columns = first.configuration.indices.map { "q\($0 + 1)" } +
            ["active_contacts", "peak_normal_force_n", "body_a", "body_b", "scene_x", "scene_y", "scene_z"]
        func quote(_ text: String?) -> String {
            guard let text else { return "" }
            let mark = String(UnicodeScalar(34))
            return mark + text.replacingOccurrences(of: mark, with: mark + mark) + mark
        }
        let lines = stateSamples.map { sample in
            let labels = [sample.contactCount.map { String($0) } ?? "",
                          sample.peakNormalForce.map { String($0) } ?? "",
                          quote(sample.bodyA), quote(sample.bodyB)]
            let scene = (0..<3).map { index in
                index < sample.scenePosition.count ? String(sample.scenePosition[index]) : ""
            }
            return ([String(sample.tick)] + sample.configuration.map { String($0) } + labels + scene)
                .joined(separator: ",")
        }
        let contents = (["control_tick," + columns.joined(separator: ",")] + lines)
            .joined(separator: "\n") + "\n"
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "Numi State Samples.csv"
        panel.beginSheetModal(for: window) { [weak self] result in
            guard let self, result == .OK, let url = panel.url else { return }
            do {
                try contents.write(to: url, atomically: true, encoding: .utf8)
                self.showPolicyStatus("Exported \(url.lastPathComponent)")
            } catch {
                self.presentProjectError(error)
            }
        }
    }

    @objc private func showSceneLibrary() {
        let directory = numiWindowSceneDirectory()
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            NSWorkspace.shared.open(directory)
        } catch {
            NSAlert(error: error).runModal()
        }
    }

    func showInstalledPolicy(_ url: URL, revision: UInt64) {
        guard !closed else {
            return
        }
        installedPolicyURL = url
        installedPolicyRobotID = activeRobotID
        selectDisplayedPolicy(url)
        statusSummary =
            "\(url.deletingPathExtension().lastPathComponent) · revision \(revision)"
        updateCoachCard()
        updateChrome(force: true)
    }

    func showRejectedPolicy(activePolicyURL: URL?, reason: String) {
        guard !closed else {
            return
        }
        selectDisplayedPolicy(activePolicyURL)
        statusSummary = "policy rejected · \(reason) · unchanged"
        updateChrome(force: true)
    }

    func showConfigurationInstalled(
        _ id: String,
        policyURL: URL?,
        contract: NumiWindowPolicyContract
    ) {
        guard !closed else { return }
        selectDisplayedScene(id)
        activePolicyContract = contract
        installedPolicyURL = policyURL
        installedPolicyRobotID = policyURL == nil ? nil : activeRobotID
        if let policySelector {
            configurePolicySelector(
                policySelector,
                for: activeRobotID,
                preferred: policyURL
            )
        }
        statusSummary = policyURL == nil
            ? (packaged ? nil : "simulation ready · no controller")
            : "simulation ready · learned controller"
        updateCoachCard()
        updateChrome(force: true)
    }

    func showConfigurationRestored(
        _ id: String,
        policyURL: URL?,
        contract: NumiWindowPolicyContract?,
        summary: String
    ) {
        guard !closed else { return }
        reconfiguring = false
        selectDisplayedScene(id)
        activePolicyContract = contract
        installedPolicyURL = policyURL
        installedPolicyRobotID = policyURL == nil ? nil : activeRobotID
        if let policySelector {
            configurePolicySelector(
                policySelector,
                for: activeRobotID,
                preferred: policyURL
            )
        }
        loadingLabel.isHidden = true
        statusSummary = summary
        setConfigurationControlsEnabled(!trainingActive)
        updateCoachCard()
        updateChrome(force: true)
    }

    func showTrainingStatus(
        _ summary: String,
        active: Bool,
        policyURL: URL? = nil,
        artifactsURL: URL? = nil
    ) {
        guard !closed else { return }
        trainingActive = active
        defer { if !active { openPendingDocuments() } }
        if let artifactsURL {
            trainingArtifactsURL = artifactsURL
        }
        trainingBanner.isHidden = false
        trainingLabel.stringValue = summary
        if active {
            trainingSpinner.isHidden = false
            trainingSpinner.startAnimation(nil)
        } else {
            trainingSpinner.stopAnimation(nil)
            trainingSpinner.isHidden = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 10) {
                [weak self] in
                guard let self, !self.trainingActive else { return }
                self.trainingBanner.isHidden = true
            }
        }
        if let policyURL, let policySelector {
            let standardized = policyURL.standardizedFileURL
            if !policySelector.itemArray.contains(where: {
                ($0.representedObject as? URL)?.standardizedFileURL ==
                    standardized
            }) {
                policySelector.addItem(
                    withTitle: policyURL.deletingPathExtension()
                        .lastPathComponent
                )
                policySelector.lastItem?.representedObject = policyURL
                policySelector.lastItem?.toolTip = policyURL.path
            }
            selectDisplayedPolicy(policyURL)
        }
        statusSummary = summary
        setConfigurationControlsEnabled(!active && !reconfiguring)
        updateCoachCard()
        updateChrome(force: true)
    }

    private func configureTrainingBanner() {
        trainingBanner.material = .hudWindow
        trainingBanner.blendingMode = .withinWindow
        trainingBanner.state = .active
        trainingBanner.wantsLayer = true
        trainingBanner.layer?.cornerRadius = 12
        trainingBanner.translatesAutoresizingMaskIntoConstraints = false
        trainingBanner.isHidden = true
        trainingSpinner.style = .spinning
        trainingSpinner.controlSize = .small
        trainingLabel.font = .systemFont(ofSize: 13, weight: .semibold)
        trainingLabel.textColor = .labelColor
        let reveal = NSButton(
            title: "Show Results",
            target: self,
            action: #selector(revealTrainingArtifacts)
        )
        reveal.bezelStyle = .rounded
        let stack = NSStackView(views: [
            trainingSpinner,
            trainingLabel,
            reveal,
        ])
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        trainingBanner.addSubview(stack)
        view.addSubview(trainingBanner)
        NSLayoutConstraint.activate([
            trainingBanner.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            trainingBanner.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -22),
            trainingBanner.widthAnchor.constraint(lessThanOrEqualToConstant: 760),
            trainingBanner.leadingAnchor.constraint(greaterThanOrEqualTo: view.leadingAnchor, constant: 24),
            trainingBanner.trailingAnchor.constraint(lessThanOrEqualTo: view.trailingAnchor, constant: -24),
            stack.leadingAnchor.constraint(equalTo: trainingBanner.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: trainingBanner.trailingAnchor, constant: -16),
            stack.topAnchor.constraint(equalTo: trainingBanner.topAnchor, constant: 10),
            stack.bottomAnchor.constraint(equalTo: trainingBanner.bottomAnchor, constant: -10),
            trainingLabel.widthAnchor.constraint(greaterThanOrEqualToConstant: 360),
        ])
    }

    private func configureLoadingLabel() {
        loadingLabel.font = .systemFont(ofSize: 15, weight: .semibold)
        loadingLabel.textColor = packaged ? .white : .secondaryLabelColor
        loadingLabel.alignment = .center
        loadingLabel.translatesAutoresizingMaskIntoConstraints = false
        loadingLabel.isHidden = !reconfiguring
        view.addSubview(loadingLabel)
        NSLayoutConstraint.activate([
            loadingLabel.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            loadingLabel.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            loadingLabel.leadingAnchor.constraint(
                greaterThanOrEqualTo: view.leadingAnchor,
                constant: 32
            ),
            loadingLabel.trailingAnchor.constraint(
                lessThanOrEqualTo: view.trailingAnchor,
                constant: -32
            ),
        ])
        if packaged {
            let indicator = NSProgressIndicator()
            indicator.style = .spinning
            indicator.isDisplayedWhenStopped = false
            indicator.appearance = NSAppearance(named: .darkAqua)
            indicator.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(indicator)
            NSLayoutConstraint.activate([
                indicator.centerXAnchor.constraint(equalTo: view.centerXAnchor),
                indicator.bottomAnchor.constraint(equalTo: loadingLabel.topAnchor, constant: -16),
            ])
            indicator.startAnimation(nil)
            loadingIndicator = indicator
        }
    }

    private func configureCoachCard() {
        coachCard.material = .hudWindow
        coachCard.blendingMode = .withinWindow
        coachCard.state = .active
        coachCard.wantsLayer = true
        coachCard.layer?.cornerRadius = 14
        coachCard.translatesAutoresizingMaskIntoConstraints = false
        coachTitle.font = .systemFont(ofSize: 15, weight: .semibold)
        coachDetail.font = .systemFont(ofSize: 12)
        coachDetail.textColor = .secondaryLabelColor
        coachDetail.maximumNumberOfLines = 3
        coachDetail.stringValue =
            "Choose a robot, environment, and task above. Then train on native Metal; only policies that stay upright enter the Policy menu."
        let start = NSButton(
            title: "Configure Training",
            target: self,
            action: #selector(configureTraining)
        )
        start.bezelStyle = .rounded
        start.bezelColor = .systemGreen
        start.image = NSImage(
            systemSymbolName: "graduationcap.fill",
            accessibilityDescription: "Configure Training"
        )
        start.imagePosition = .imageLeading
        let dismiss = NSButton(
            image: NSImage(
                systemSymbolName: "xmark",
                accessibilityDescription: "Dismiss learning guide"
            ) ?? NSImage(),
            target: self,
            action: #selector(dismissCoach)
        )
        dismiss.bezelStyle = .inline
        dismiss.isBordered = false
        let header = NSStackView(views: [coachTitle, NSView(), dismiss])
        header.orientation = .horizontal
        header.alignment = .centerY
        header.spacing = 8
        let stack = NSStackView(views: [header, coachDetail, start])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 9
        stack.translatesAutoresizingMaskIntoConstraints = false
        coachCard.addSubview(stack)
        view.addSubview(coachCard)
        NSLayoutConstraint.activate([
            coachCard.leadingAnchor.constraint(
                equalTo: view.leadingAnchor,
                constant: 22
            ),
            coachCard.bottomAnchor.constraint(
                equalTo: view.bottomAnchor,
                constant: -22
            ),
            coachCard.widthAnchor.constraint(equalToConstant: 390),
            stack.leadingAnchor.constraint(
                equalTo: coachCard.leadingAnchor,
                constant: 16
            ),
            stack.trailingAnchor.constraint(
                equalTo: coachCard.trailingAnchor,
                constant: -12
            ),
            stack.topAnchor.constraint(
                equalTo: coachCard.topAnchor,
                constant: 12
            ),
            stack.bottomAnchor.constraint(
                equalTo: coachCard.bottomAnchor,
                constant: -12
            ),
            header.widthAnchor.constraint(equalTo: stack.widthAnchor),
            coachDetail.widthAnchor.constraint(equalToConstant: 350),
        ])
        coachCard.setAccessibilityLabel("Learn robotics guide")
    }

    private func updateCoachCard() {
        let hasPolicy = policySelector?.itemArray.contains(where: {
            $0.representedObject is URL
        }) ?? false
        coachCard.isHidden = coachDismissed || trainingActive || hasPolicy ||
            activeChoice?.isTrainable != true
    }

    @objc private func dismissCoach() {
        coachDismissed = true
        updateCoachCard()
    }

    private func showCoach() {
        coachDismissed = false
        updateCoachCard()
    }

    @objc private func revealTrainingArtifacts() {
        guard let trainingArtifactsURL else { return }
        NSWorkspace.shared.activateFileViewerSelecting([trainingArtifactsURL])
    }

    func draw(in view: MTKView) {
        guard let delivery = pending,
              // Prepare all CPU-side work before taking a drawable. This
              // keeps CAMetalLayer ownership as short as possible.
              let command = queue.makeCommandBuffer(),
              let descriptor = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let encoder = command.makeRenderCommandEncoder(
                  descriptor: descriptor
              )
        else {
            return
        }
        pending = nil
        var dimensions = SIMD4<UInt32>(
            UInt32(delivery.frame.width),
            UInt32(delivery.frame.height),
            UInt32(max(1, view.drawableSize.width.rounded(.down))),
            UInt32(max(1, view.drawableSize.height.rounded(.down)))
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBuffer(delivery.frame.rgbBuffer, offset: 0,
                                  index: 0)
        encoder.setFragmentBytes(&dimensions,
                                 length: MemoryLayout<SIMD4<UInt32>>.stride,
                                 index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                               vertexCount: 3)
        encoder.endEncoding()
        command.addCompletedHandler { [weak self] completed in
            let succeeded = completed.status == .completed
            delivery.finish(succeeded)
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if succeeded {
                    self.didPresent()
                } else {
                    self.statusSummary = "display command failed"
                    self.updateChrome(force: true)
                }
            }
        }
        command.present(drawable)
        command.commit()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    private func updateDrawableSize(sourceWidth: Int, sourceHeight: Int) {
        let points = view.convertToBacking(view.bounds).size
        guard points.width > 0, points.height > 0,
              sourceWidth > 0, sourceHeight > 0 else {
            return
        }
        let source = SIMD2(Int32(sourceWidth), Int32(sourceHeight))
        guard source != lastDrawableSource || points != lastDrawableBounds else {
            return
        }
        lastDrawableSource = source
        lastDrawableBounds = points
        let usefulScale = min(
            1,
            min(
                CGFloat(sourceWidth) / points.width,
                CGFloat(sourceHeight) / points.height
            )
        )
        let size = CGSize(
            width: max(1, (points.width * usefulScale).rounded(.down)),
            height: max(1, (points.height * usefulScale).rounded(.down))
        )
        if view.drawableSize != size {
            view.drawableSize = size
        }
    }

    func toolbarAllowedItemIdentifiers(
        _ toolbar: NSToolbar
    ) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbarDefaultItemIdentifiers(
        _ toolbar: NSToolbar
    ) -> [NSToolbarItem.Identifier] {
        var items: [NSToolbarItem.Identifier] = packaged ? [Self.newToolbarItem, Self.openToolbarItem] : []
        items.append(Self.pauseToolbarItem)
        if canRestart { items.append(Self.restartToolbarItem) }
        if packaged { items.append(Self.inspectorToolbarItem) }
        if !packaged || sceneChoices.count > 1 {
            items += [Self.robotSelectorToolbarItem, Self.sceneSelectorToolbarItem,
                      Self.taskSelectorToolbarItem]
        }
        if !packaged || canReloadLatestPolicy { items.append(Self.policySelectorToolbarItem) }
        if !packaged { items.append(Self.trainToolbarItem) }
        items.append(Self.resetCameraToolbarItem)
        return items
    }

    func toolbar(
        _ toolbar: NSToolbar,
        itemForItemIdentifier itemIdentifier: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: itemIdentifier)
        item.target = self
        if itemIdentifier == Self.newToolbarItem {
            let menu = NSMenu()
            menu.addItem(withTitle: "Heat Transfer", action: #selector(newHeat), keyEquivalent: "").target = self
            menu.addItem(withTitle: "RC Circuit", action: #selector(newCircuit), keyEquivalent: "").target = self
            menu.addItem(withTitle: "Circuit with Heating", action: #selector(newHeater), keyEquivalent: "").target = self
            let newItem = NSMenuToolbarItem(itemIdentifier: itemIdentifier)
            newItem.label = "New Experiment"
            newItem.image = NSImage(systemSymbolName: "plus", accessibilityDescription: newItem.label)
            newItem.menu = menu
            newItem.showsIndicator = true
            return newItem
        }
        if itemIdentifier == Self.openToolbarItem {
            item.action = #selector(openRobotProject)
            item.label = "Open"
            item.toolTip = "Open a robot model or experiment (⌘O)"
            item.image = NSImage(systemSymbolName: "folder", accessibilityDescription: item.label)
            return item
        }
        if itemIdentifier == Self.inspectorToolbarItem {
            item.action = #selector(toggleStateInspector)
            item.label = "Inspect"
            item.toolTip = "Show accepted simulation state, forces and plots (⌘I)"
            item.image = NSImage(systemSymbolName: "waveform.path", accessibilityDescription: item.label)
            return item
        }
        if itemIdentifier == Self.pauseToolbarItem {
            item.action = #selector(togglePause)
            configurePauseItem(item)
            pauseItem = item
            return item
        }
        if itemIdentifier == Self.restartToolbarItem {
            item.action = #selector(restartSimulation)
            item.label = "Restart"
            item.toolTip = "Restart the simulation from its initial state (⌘R)"
            item.image = NSImage(systemSymbolName: "arrow.counterclockwise",
                                 accessibilityDescription: item.label)
            restartItem = item
            return item
        }
        if itemIdentifier == Self.latestPolicyToolbarItem {
            item.action = #selector(requestLatestPolicy)
            configureLatestPolicyItem(item)
            latestPolicyItem = item
            return item
        }
        if itemIdentifier == Self.resetCameraToolbarItem {
            item.label = "Reset View"
            item.toolTip =
                "R or double-click resets · drag orbits · Shift-drag pans · scroll zooms"
            item.image = NSImage(
                systemSymbolName: "view.3d",
                accessibilityDescription: item.label
            )
            item.action = #selector(resetCameraAction)
            return item
        }
        if itemIdentifier == Self.trainToolbarItem {
            item.action = #selector(configureTraining)
            configureTrainItem(item)
            trainItem = item
            return item
        }
        if itemIdentifier == Self.policySelectorToolbarItem {
            let selector = NSPopUpButton(
                frame: NSRect(x: 0, y: 0, width: 220, height: 28),
                pullsDown: false
            )
            selector.widthAnchor.constraint(equalToConstant: 180).isActive = true
            selector.target = self
            selector.action = #selector(selectPolicy)
            configurePolicySelector(
                selector,
                for: activeRobotID,
                preferred: installedPolicyURL
            )
            selector.setAccessibilityLabel("Policy")
            item.label = "Policy"
            item.toolTip = "Select a compatible saved PolicyPack"
            item.view = selector
            policySelector = selector
            selectDisplayedPolicy(installedPolicyURL)
            return item
        }
        if itemIdentifier == Self.robotSelectorToolbarItem {
            let selector = NSPopUpButton(
                frame: NSRect(x: 0, y: 0, width: 170, height: 28),
                pullsDown: false
            )
            selector.widthAnchor.constraint(equalToConstant: 150).isActive = true
            selector.target = self
            selector.action = #selector(selectRobot)
            selector.setAccessibilityLabel("Robot")
            item.label = "Robot"
            item.view = selector
            robotSelector = selector
            configureRobotSelector(selector)
            return item
        }
        if itemIdentifier == Self.sceneSelectorToolbarItem {
            let selector = NSPopUpButton(
                frame: NSRect(x: 0, y: 0, width: 170, height: 28),
                pullsDown: false
            )
            selector.widthAnchor.constraint(equalToConstant: 150).isActive = true
            selector.target = self
            selector.action = #selector(selectEnvironment)
            selector.setAccessibilityLabel("Environment")
            item.label = "Environment"
            item.toolTip = "Choose the visible physical world"
            item.view = selector
            sceneSelector = selector
            selectDisplayedScene(initialSceneID)
            return item
        }
        if itemIdentifier == Self.taskSelectorToolbarItem {
            let selector = NSPopUpButton(
                frame: NSRect(x: 0, y: 0, width: 190, height: 28),
                pullsDown: false
            )
            selector.widthAnchor.constraint(equalToConstant: 240).isActive = true
            selector.target = self
            selector.action = #selector(selectTask)
            selector.setAccessibilityLabel("Task")
            item.label = "Task"
            item.toolTip = "Choose what the robot should practice"
            item.view = selector
            taskSelector = selector
            selectDisplayedScene(initialSceneID)
            return item
        }
        return nil
    }

    @objc private func selectRobot(_ sender: NSPopUpButton) {
        guard hasPresentedFrame, !reconfiguring,
              let robotID = sender.selectedItem?.representedObject as? String,
              let choice = numiWindowPreferredSceneChoice(
                  sceneChoices,
                  robotID: robotID
              )
        else {
            return
        }
        configureEnvironmentSelector(for: robotID, selecting: choice.sceneID)
        configureTaskSelector(
            for: robotID,
            environmentID: choice.sceneID,
            selecting: choice.id
        )
        activeRobotID = robotID
        activeSceneID = choice.sceneID
        if let policySelector {
            configurePolicySelector(
                policySelector,
                for: robotID,
                preferred: choice.policyURL
            )
        }
        requestScene(choice)
    }

    @objc private func selectEnvironment(_ sender: NSPopUpButton) {
        guard hasPresentedFrame, !reconfiguring else { return }
        let currentTaskID = (taskSelector?.selectedItem?.representedObject
            as? String).flatMap { selectedID in
                sceneChoices.first(where: { $0.id == selectedID })?.taskID
            }
        guard let environmentID = sender.selectedItem?.representedObject as? String,
              let choice = sceneChoices.first(where: {
                  $0.robotID == activeRobotID &&
                  $0.sceneID == environmentID &&
                  $0.taskID == currentTaskID
              }) ?? sceneChoices.first(where: {
                  $0.robotID == activeRobotID && $0.sceneID == environmentID
              })
        else {
            return
        }
        activeSceneID = environmentID
        configureTaskSelector(
            for: activeRobotID,
            environmentID: environmentID,
            selecting: choice.id
        )
        requestScene(choice)
    }

    @objc private func selectTask(_ sender: NSPopUpButton) {
        guard hasPresentedFrame, !reconfiguring,
              let id = sender.selectedItem?.representedObject as? String,
              let choice = sceneChoices.first(where: { $0.id == id })
        else { return }
        requestScene(choice)
    }

    private var activeChoice: NumiWindowSceneChoice? {
        if let id = taskSelector?.selectedItem?.representedObject as? String,
           let choice = sceneChoices.first(where: { $0.id == id }) {
            return choice
        }
        if let initialSceneID,
           let choice = sceneChoices.first(where: {
               $0.id == initialSceneID
           }) {
            return choice
        }
        return sceneChoices.first(where: {
            $0.robotID == activeRobotID && $0.sceneID == activeSceneID
        })
    }

    @objc private func configureTraining() {
        guard !trainingActive,
              trainingSetupController == nil,
              let choice = activeChoice,
              choice.isTrainable
        else { return }
        let selectedPolicy = policySelector?.selectedItem?
            .representedObject as? URL
        let setup = NumiTrainingSetupController(
            choice: choice,
            selectedPolicyURL: selectedPolicy
        ) { [weak self] request in
            guard let self else { return }
            self.trainingActive = true
            self.statusSummary =
                "preparing training · \(request.taskName)"
            self.setConfigurationControlsEnabled(false)
            self.updateChrome(force: true)
            self.onTrainingRequested?(request)
        }
        setup.onDismiss = { [weak self] in
            self?.trainingSetupController = nil
        }
        trainingSetupController = setup
        setup.present(over: window)
    }

    private func runReplayWork<Result: Sendable>(
        _ status: String, _ work: @escaping @Sendable () throws -> Result,
        completion: @escaping @MainActor (Result) -> Void
    ) {
        guard !replayBusy else { return }
        replayBusy = true
        if !paused { togglePause() }
        setConfigurationControlsEnabled(false)
        showPolicyStatus(status)
        let task = Task.detached(priority: .userInitiated, operation: work)
        Task { @MainActor [weak self] in
            let result = await task.result
            guard let self, !self.closed else { return }
            self.replayBusy = false
            self.setConfigurationControlsEnabled(!self.trainingActive && !self.reconfiguring)
            switch result {
            case .success(let value):
                completion(value)
            case .failure(let error):
                self.presentProjectError(error)
            }
        }
    }

    @objc private func recordAuthoredReplay() {
        guard let choice = activeChoice else { return }
        let controls: Int
        do {
            controls = try NumiReplay.authoredControlCount(for: choice)
        } catch {
            presentProjectError(error)
            return
        }
        let alert = NSAlert()
        alert.messageText = "Record the Authored Run"
        alert.informativeText = "Run the project's \(controls) controls from its authored reset. Choose the control to mark."
        alert.addButton(withTitle: "Record")
        alert.addButton(withTitle: "Cancel")
        let name = NSTextField(string: "\(choice.robotName) recording")
        name.setAccessibilityLabel("Replay name")
        name.widthAnchor.constraint(greaterThanOrEqualToConstant: 200).isActive = true
        let mark = NSTextField(string: String(controls))
        mark.setAccessibilityLabel("Marked control")
        let grid = NSGridView(views: [
            [NSTextField(labelWithString: "Name"), name],
            [NSTextField(labelWithString: "Marked control"), mark],
        ])
        alert.accessoryView = grid
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            guard let checkpoint = Int(mark.stringValue), (1...controls).contains(checkpoint) else {
                self.presentProjectError(NumiReplay.Problem("Choose a control from 1 to \(controls)."))
                return
            }
            let label = name.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            self.runReplayWork("Recording \(choice.robotName)…", {
                try NumiReplay.record(choice, label: label, checkpoint: checkpoint)
            }) { [weak self] folder in
                self?.openReplay(folder, for: choice)
            }
        }
    }

    private func openReplay(_ folder: URL, for choice: NumiWindowSceneChoice) {
        do {
            let record = try NumiWindowReplayRecord.load(from: folder, for: choice)
            showReplay(record, in: folder, choice: choice)
        } catch {
            presentProjectError(error)
        }
    }

    @objc private func openRecordedReplay() {
        guard let choice = activeChoice, let folder = choice.projectFolder else { return }
        let folders = NumiWindowReplayRecord.folders(in: folder)
        guard !folders.isEmpty else { return }
        let selector = NSAlert()
        selector.messageText = "Open a recorded replay"
        selector.addButton(withTitle: "Open")
        selector.addButton(withTitle: "Cancel")
        let popup = NSPopUpButton(frame: NSRect(x: 0, y: 0, width: 260, height: 28))
        popup.setAccessibilityLabel("Recorded run")
        for folder in folders {
            let record = try? NumiWindowReplayRecord.readManifest(from: folder)
            let title = if let record, (1...160).contains(record.label.count) {
                "\(record.label) · Control \(record.failure_control)"
            } else {
                folder.lastPathComponent
            }
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            item.representedObject = folder
            popup.menu?.addItem(item)
        }
        selector.accessoryView = popup
        selector.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn,
                  let selected = popup.selectedItem?.representedObject as? URL else { return }
            self.openReplay(selected, for: choice)
        }
    }

    private func showReplay(_ record: NumiWindowReplayRecord, in folder: URL, choice: NumiWindowSceneChoice) {
        let alert = NSAlert()
        alert.messageText = record.label
        alert.informativeText = "Choose where to pause within \(record.controls) controls."
        let timeline = NumiReplayTimeline(record: record, folder: folder)
        alert.accessoryView = timeline
        alert.addButton(withTitle: "Replay")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Verify")
        if record.controls > 1 { alert.addButton(withTitle: "Branch…") }
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self else { return }
            if response == .alertFirstButtonReturn {
                self.requestScene(choice, replay: record.selection(in: folder, at: timeline.control))
            } else if response == .alertThirdButtonReturn {
                self.runReplayWork("Verifying \(record.label)…", {
                    try NumiReplay.verify(choice, from: folder)
                }) { [weak self] result in
                    guard let self else { return }
                    let summary = NSAlert()
                    if let mismatch = result.firstDifference {
                        summary.alertStyle = .warning
                        summary.messageText = "Replay differs at control \(mismatch.control)"
                        summary.informativeText = "First difference in " + (mismatch.channel ?? mismatch.lane) + "."
                    } else {
                        summary.messageText = "Verified \(result.controls) controls"
                        if let first = result.firstRewardRoundingControl {
                            summary.informativeText =
                                "State and recorded physical evidence match. \(result.rewardRoundingCount) reward values rounded differently, starting at control \(first)."
                        } else {
                            summary.informativeText = "The replay matches the recorded evidence."
                        }
                    }
                    summary.beginSheetModal(for: self.window) { [weak self] _ in
                        self?.showReplay(record, in: folder, choice: choice)
                    }
                }
            } else if response.rawValue == NSApplication.ModalResponse.alertThirdButtonReturn.rawValue + 1 {
                guard timeline.control < record.controls else {
                    let message = NSAlert()
                    message.messageText = "Choose a control before the end to branch"
                    message.beginSheetModal(for: self.window) { _ in
                        self.showReplay(record, in: folder, choice: choice)
                    }
                    return
                }
                self.configureReplayBranch(record, at: timeline.control, in: folder, choice: choice)
            }
        }
    }

    private func configureReplayBranch(
        _ record: NumiWindowReplayRecord, at control: Int, in folder: URL,
        choice: NumiWindowSceneChoice
    ) {
        let channels: [String]
        if let project = choice.projectFolder, let settings = try? NumiRobotProject.read(from: project),
           let stored = settings.action_channels, stored.count == record.action_count {
            channels = stored.map(\.joint)
        } else if record.action_count == 9,
                  let project = choice.projectFolder, (try? NumiRobotProject.read(from: project))?.profile == "panda_tabletop" {
            channels = (1...7).map { "Joint \($0)" } + ["Left finger", "Right finger"]
        } else {
            channels = (1...record.action_count).map { "Actuator \($0)" }
        }
        let selector = NSPopUpButton(frame: .zero)
        selector.addItems(withTitles: channels)
        let value = NSTextField(string: "0")
        value.placeholderString = "−1 to 1"
        let controls = NSStackView(views: [selector, value])
        controls.orientation = .horizontal
        value.widthAnchor.constraint(equalToConstant: 80).isActive = true
        controls.frame = NSRect(x: 0, y: 0, width: 320, height: 30)
        let alert = NSAlert()
        alert.messageText = "Branch the replay"
        alert.informativeText = "Set one actuator command from −1 to 1 for controls after \(control)."
        alert.addButton(withTitle: "Save Branch")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Preview Only")
        alert.accessoryView = controls
        alert.beginSheetModal(for: window) { [weak self] response in
            guard let self, response == .alertFirstButtonReturn || response == .alertThirdButtonReturn else { return }
            guard let command = Float(value.stringValue), command.isFinite, abs(command) <= 1 else {
                let message = NSAlert()
                message.messageText = "Enter a command from −1 to 1"
                message.beginSheetModal(for: self.window)
                return
            }
            let index = selector.indexOfSelectedItem
            if response == .alertThirdButtonReturn {
                let branch = NumiWindowReplaySelection.ActuatorOverride(index: index, value: command)
                self.requestScene(choice, replay: record.selection(in: folder, at: control, branch: branch))
            } else {
                self.runReplayWork("Saving branch…", {
                    try NumiReplay.branch(choice, from: folder, at: control, actuator: index, command: command)
                }) { [weak self] saved in
                    self?.openReplay(saved, for: choice)
                }
            }
        }
    }

    private func requestScene(_ choice: NumiWindowSceneChoice, replay: NumiWindowReplaySelection? = nil) {
        guard !reconfiguring else {
            return
        }
        if paused { togglePause() }
        reconfiguring = true
        stateSamples.removeAll(keepingCapacity: true)
        statePlot.values = []
        stateLabel.stringValue = "Waiting for the new scene…"
        let robotChanged = activeRobotID != choice.robotID
        robotSelector?.isEnabled = false
        sceneSelector?.isEnabled = false
        taskSelector?.isEnabled = false
        policySelector?.isEnabled = false
        trainItem?.isEnabled = false
        // Camera offsets are relative to each robot's authored camera. Never
        // carry an orbit from one robot into another robot's frame.
        resetCamera()
        activeRobotID = choice.robotID
        activeSceneID = choice.sceneID
        if robotChanged, let policySelector {
            configurePolicySelector(
                policySelector,
                for: choice.robotID,
                preferred: nil
            )
        }
        statusSummary =
            "loading \(choice.sceneName) · \(choice.taskName)"
        loadingLabel.stringValue = "Preparing \(choice.robotName)…"
        // Keep the last successfully rendered frame visible during a later
        // robot rebuild. Only the first launch needs the loading canvas.
        loadingLabel.isHidden = hasPresentedFrame
        updateCoachCard()
        updateChrome(force: true)
        if let replay {
            onPolicySelected?(NumiWindowPolicySelection(choiceID: choice.id, policyURL: nil, replay: replay))
        } else {
            onSceneSelected?(choice.id)
        }
    }

    private func finishReconfiguration() {
        guard reconfiguring else { return }
        // The old world has already unwound before the scheduler constructs the
        // new one, and this callback follows successful display completion.
        // No heuristic retirement delay or overlapping Metal world is needed.
        reconfiguring = false
        setConfigurationControlsEnabled(!trainingActive)
    }

    private func setConfigurationControlsEnabled(_ enabled: Bool) {
        robotSelector?.isEnabled = enabled && !sceneChoices.isEmpty
        sceneSelector?.isEnabled = enabled &&
            (sceneSelector?.numberOfItems ?? 0) > 0
        taskSelector?.isEnabled = enabled &&
            (taskSelector?.numberOfItems ?? 0) > 0
        policySelector?.isEnabled = enabled &&
            (policySelector?.itemArray.contains {
                $0.representedObject is URL
            } ?? false)
        if let trainItem {
            configureTrainItem(trainItem)
        }
    }

    private func configureRobotSelector(_ selector: NSPopUpButton) {
        selector.removeAllItems()
        var seen: Set<String> = []
        for choice in sceneChoices where seen.insert(choice.robotID).inserted {
            selector.addItem(withTitle: choice.robotName)
            selector.lastItem?.representedObject = choice.robotID
        }
        guard !sceneChoices.isEmpty else {
            selector.addItem(withTitle: "No robot catalog")
            selector.isEnabled = false
            configureEnvironmentSelector(for: "", selecting: nil)
            configureTaskSelector(
                for: "", environmentID: "", selecting: nil
            )
            return
        }
        let initial = sceneChoices.first(where: { $0.id == initialSceneID }) ??
            numiWindowPreferredSceneChoice(sceneChoices) ?? sceneChoices[0]
        selector.selectItem(withTitle: initial.robotName)
        configureEnvironmentSelector(
            for: initial.robotID,
            selecting: initial.sceneID
        )
        configureTaskSelector(
            for: initial.robotID,
            environmentID: initial.sceneID,
            selecting: initial.id
        )
    }

    private func configureEnvironmentSelector(
        for robotID: String,
        selecting selectedEnvironmentID: String?
    ) {
        guard let selector = sceneSelector else {
            return
        }
        selector.removeAllItems()
        var seen: Set<String> = []
        for choice in sceneChoices where
            choice.robotID == robotID && seen.insert(choice.sceneID).inserted {
            selector.addItem(withTitle: choice.sceneName)
            selector.lastItem?.representedObject = choice.sceneID
        }
        selector.isEnabled = selector.numberOfItems > 0
        if let selectedEnvironmentID {
            selector.itemArray.first(where: {
                ($0.representedObject as? String) == selectedEnvironmentID
            }).map { selector.select($0) }
        }
    }

    private func configureTaskSelector(
        for robotID: String,
        environmentID: String,
        selecting selectedID: String?
    ) {
        guard let selector = taskSelector else { return }
        selector.removeAllItems()
        for choice in sceneChoices where
            choice.robotID == robotID && choice.sceneID == environmentID {
            selector.addItem(withTitle: choice.taskName)
            selector.lastItem?.representedObject = choice.id
        }
        selector.isEnabled = selector.numberOfItems > 0
        if let selectedID {
            selector.itemArray.first(where: {
                ($0.representedObject as? String) == selectedID
            }).map { selector.select($0) }
        }
    }

    private func selectDisplayedScene(_ id: String?) {
        guard let id,
              let choice = sceneChoices.first(where: { $0.id == id })
        else {
            return
        }
        robotSelector?.itemArray.first(where: {
            ($0.representedObject as? String) == choice.robotID
        }).map { robotSelector?.select($0) }
        let robotChanged = activeRobotID != choice.robotID
        activeRobotID = choice.robotID
        activeSceneID = choice.sceneID
        if robotChanged, let policySelector {
            configurePolicySelector(
                policySelector,
                for: choice.robotID,
                preferred: nil
            )
        }
        configureEnvironmentSelector(
            for: choice.robotID,
            selecting: choice.sceneID
        )
        configureTaskSelector(
            for: choice.robotID,
            environmentID: choice.sceneID,
            selecting: choice.id
        )
        sceneSelector?.itemArray.first(where: {
            ($0.representedObject as? String) == choice.sceneID
        }).map { sceneSelector?.select($0) }
    }

    @objc private func togglePause() {
        guard !packaged || !reconfiguring || paused else { return }
        paused.toggle()
        if packaged { statusSummary = nil }
        updatePresentationState()
        onSimulationPausedChanged?(paused)
        updateChrome(force: true)
    }

    func showCompletedReplay(at control: Int?) {
        if !paused { togglePause() }
        if let control {
            showPolicyStatus("Paused at replay control \(control) · Resume to continue")
        } else {
            showPolicyStatus("Replay complete · ⌘R to restart")
        }
    }

    func showPhysicsPaused(_ summary: String) {
        if !paused { togglePause() }
        showPolicyStatus(summary)
    }

    @objc func restartSimulation() {
        guard canRestart, !reconfiguring, !trainingActive else { return }
        onRestartRequested?()
        if paused { togglePause() }
    }

    @objc private func resetCameraAction() {
        resetCamera()
    }

    private func orbitCamera(dx: CGFloat, dy: CGFloat) {
        cameraYaw += Float(dx) * 0.006
        cameraPitch = min(1.2, max(-1.2,
            cameraPitch + Float(dy) * 0.006))
        publishCameraControl()
    }

    private func panCamera(dx: CGFloat, dy: CGFloat) {
        cameraPan.x -= Float(dx) * 0.0025
        cameraPan.y -= Float(dy) * 0.0025
        publishCameraControl()
    }

    private func dollyCamera(delta: CGFloat) {
        cameraDolly = min(1.2, max(-1.2,
            cameraDolly + Float(delta) * 0.012))
        publishCameraControl()
    }

    private func resetCamera() {
        cameraYaw = 0
        cameraPitch = 0
        cameraPan = .zero
        cameraDolly = 0
        publishCameraControl()
    }

    private func publishCameraControl() {
        let halfYaw = cameraYaw * 0.5
        let halfPitch = cameraPitch * 0.5
        let sy = sin(halfYaw)
        let cy = cos(halfYaw)
        let sx = sin(halfPitch)
        let cx = cos(halfPitch)
        let orientation = SIMD4<Float>(cy * sx, sy * cx, -sy * sx, cy * cx)
        let axis = SIMD3<Float>(
            orientation.x, orientation.y, orientation.z
        )
        let focus = SIMD3<Float>(0, 0, 1.55)
        let tangent = 2 * cross(axis, focus)
        let rotatedFocus = focus + orientation.w * tangent + cross(axis, tangent)
        let translation = focus - rotatedFocus + SIMD3<Float>(
            cameraPan.x, cameraPan.y, cameraDolly
        )
        onCameraChanged?(NumiWindowCameraControl(
            translation: translation,
            orientation: orientation
        ))
    }

    @objc private func requestLatestPolicy() {
        guard canReloadLatestPolicy else {
            return
        }
        statusSummary = "loading latest policy"
        updateChrome(force: true)
        onLatestPolicyRequested?()
    }

    @objc private func selectPolicy(_ sender: NSPopUpButton) {
        guard hasPresentedFrame, !reconfiguring,
              let url = sender.selectedItem?.representedObject as? URL,
              let choice = activeChoice else {
            return
        }
        reconfiguring = true
        setConfigurationControlsEnabled(false)
        statusSummary = "loading \(url.deletingPathExtension().lastPathComponent)"
        loadingLabel.stringValue = "Preparing learned controller…"
        loadingLabel.isHidden = hasPresentedFrame
        updateChrome(force: true)
        onPolicySelected?(NumiWindowPolicySelection(
            choiceID: choice.id,
            policyURL: url
        ))
    }

    private func configurePauseItem(_ item: NSToolbarItem) {
        item.label = paused ? "Resume" : "Pause"
        item.toolTip = paused
            ? "Resume simulation and live preview (Space)"
            : "Pause simulation and hold the current frame (Space)"
        item.image = NSImage(
            systemSymbolName: paused ? "play.fill" : "pause.fill",
            accessibilityDescription: item.label
        )
    }

    private func configureLatestPolicyItem(_ item: NSToolbarItem) {
        item.label = "Latest Policy"
        item.toolTip = canReloadLatestPolicy
            ? "Load the newest saved revision at the next rollout boundary"
            : "Start this run with --policy-pack to reload its newest revision"
        item.image = NSImage(
            systemSymbolName: "arrow.clockwise",
            accessibilityDescription: item.label
        )
        item.isEnabled = canReloadLatestPolicy
    }

    private func configureTrainItem(_ item: NSToolbarItem) {
        let trainable = activeChoice?.isTrainable == true
        item.label = trainingActive ? "Training…" : "Train"
        item.paletteLabel = "Train Policy"
        item.toolTip = trainingActive
            ? "Training owns the Metal runtime; progress appears in the window title"
            : trainable
                ? "Configure and start policy training for this task (T)"
                : "This task does not publish a training contract yet"
        item.image = NSImage(
            systemSymbolName: trainingActive
                ? "brain.head.profile" : "play.circle.fill",
            accessibilityDescription: item.label
        )
        item.isEnabled = trainable && !trainingActive && !reconfiguring
    }

    private func configurePolicySelector(
        _ selector: NSPopUpButton,
        for robotID: String,
        preferred: URL?
    ) {
        selector.removeAllItems()
        let compatiblePolicies = numiWindowCompatiblePolicyChoices(
            policyChoices,
            robotID: robotID,
            contract: activePolicyContract
        )
        let installedPolicyURL = installedPolicyRobotID == robotID
            ? self.installedPolicyURL : nil
        let robotPolicies = numiWindowVisiblePolicyChoices(
            compatiblePolicies,
            installedPolicyURL: installedPolicyURL
        )
        if installedPolicyURL == nil {
            selector.addItem(withTitle: "Untrained · no controller")
            selector.lastItem?.toolTip =
                "No learned controller is active in this simulation"
        }
        for choice in robotPolicies {
            selector.addItem(withTitle: choice.displayName)
            selector.lastItem?.representedObject = choice.policyURL
            selector.lastItem?.toolTip = choice.policyURL.path
        }
        guard selector.itemArray.contains(where: {
            $0.representedObject is URL
        }) else {
            if selector.numberOfItems == 0 {
                selector.addItem(withTitle: "Untrained · no controller")
            }
            selector.setAccessibilityHelp(
                "No qualified learned controller is loaded; a humanoid may fall until training succeeds"
            )
            selector.isEnabled = false
            return
        }
        selector.isEnabled = true
        if let preferred {
            let selected = preferred.standardizedFileURL
            if let item = selector.itemArray.first(where: {
                ($0.representedObject as? URL)?.standardizedFileURL == selected
            }) {
                selector.select(item)
                return
            }
        }
        selector.selectItem(at: 0)
    }

    private var presentationEnabled: Bool {
        // The scheduler pauses physics. Keep presentation available for the
        // final replay frame and for explicit single steps while paused.
        !closed && presentationVisible
    }

    private func updatePresentationState() {
        if !presentationEnabled {
            pending?.discard()
            pending = nil
        }
        onPresentationEnabledChanged?(presentationEnabled)
    }

    private func selectDisplayedPolicy(_ url: URL?) {
        guard let selector = policySelector, let url else {
            return
        }
        let selectedURL = url.standardizedFileURL
        guard let match = selector.itemArray.first(where: {
            ($0.representedObject as? URL)?.standardizedFileURL == selectedURL
        }) else {
            return
        }
        selector.select(match)
    }

    private func updateChrome(force: Bool = false) {
        let now = ProcessInfo.processInfo.systemUptime
        // Frame metadata can change much faster than a user can read it.
        // Throttle AppKit title invalidation while preserving immediate button
        // state and policy-result feedback below.
        if !force, now - lastChromeUpdateSeconds < 0.25 {
            return
        }
        lastChromeUpdateSeconds = now
        if packaged {
            let title = activeChoice.map { "Numi Lab — \($0.robotName) · \($0.taskName)" } ?? "Numi Lab"
            if window.title != title { window.title = title }
            let subtitle = statusSummary ?? (reconfiguring ? "Preparing simulation" : (paused ? "Paused" : "Live"))
            if window.subtitle != subtitle { window.subtitle = subtitle }
        } else {
            let state = paused ? "paused" : (presentationVisible ? "live" : "hidden")
            let frameSummary = hasPresentedFrame
                ? "env \(latestEnvironmentIndex) · frame \(latestFrameIndex) · dropped \(latestDroppedFrames)"
                : "waiting for a frame"
            window.title = "Numi Window — \(state) · \(statusSummary ?? frameSummary)"
        }
        if force {
            if let item = pauseItem {
                configurePauseItem(item)
                if packaged { item.isEnabled = !reconfiguring || paused }
            }
            restartItem?.isEnabled = !reconfiguring && !trainingActive
            if let item = latestPolicyItem {
                configureLatestPolicyItem(item)
            }
            if let item = trainItem {
                configureTrainItem(item)
            }
        }
    }

    func windowWillClose(_ notification: Notification) {
        for editor in studies.values { editor.finish() };for editor in networks { editor.finish() }
        closed = true
        pending?.discard()
        pending = nil
        let closedBeforeScene = startSceneRuntime != nil
        startSceneRuntime = nil
        afterFirstSceneFrame = nil
        onClose?()
        if closedBeforeScene { numiStopWindowApplication() }
    }

    func windowDidChangeOcclusionState(_ notification: Notification) {
        let visible = window.occlusionState.contains(.visible) &&
            !window.isMiniaturized
        guard presentationVisible != visible else {
            return
        }
        presentationVisible = visible
        updatePresentationState()
        updateChrome(force: true)
    }

    func windowDidMiniaturize(_ notification: Notification) {
        windowDidChangeOcclusionState(notification)
    }

    func windowDidDeminiaturize(_ notification: Notification) {
        windowDidChangeOcclusionState(notification)
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct VertexOut {
        float4 position [[position]];
        float2 uv;
    };

    vertex VertexOut inspectVertex(uint vertexID [[vertex_id]]) {
        constexpr float2 positions[3] = {
            float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)
        };
        VertexOut output;
        output.position = float4(positions[vertexID], 0.0, 1.0);
        output.uv = 0.5 * (positions[vertexID] + 1.0);
        return output;
    }

    fragment float4 inspectFragment(
        VertexOut input [[stage_in]],
        const device float4* source [[buffer(0)]],
        constant uint4& dimensions [[buffer(1)]]
    ) {
        const float sourceAspect = float(dimensions.x) / float(dimensions.y);
        const float destinationAspect = float(dimensions.z) / float(dimensions.w);
        float2 uv = input.uv;
        if (sourceAspect > destinationAspect) {
            const float height = destinationAspect / sourceAspect;
            uv.y = (uv.y - 0.5 * (1.0 - height)) / height;
        } else {
            const float width = sourceAspect / destinationAspect;
            uv.x = (uv.x - 0.5 * (1.0 - width)) / width;
        }
        const float vignette = 0.55 + 0.45 * input.uv.y;
        const float3 backdrop = float3(0.018, 0.030, 0.055) * vignette;
        if (any(uv < 0.0) || any(uv >= 1.0)) {
            return float4(backdrop, 1.0);
        }
        const float2 pixel = clamp(float2(uv.x, 1.0 - uv.y) * float2(dimensions.xy) - 0.5,
                                   float2(0.0), float2(dimensions.xy - 1u));
        const uint2 low = uint2(pixel);
        const uint2 high = min(low + 1u, dimensions.xy - 1u);
        const float2 blend = fract(pixel);
        const float4 top = mix(source[low.y * dimensions.x + low.x],
                               source[low.y * dimensions.x + high.x], blend.x);
        const float4 bottom = mix(source[high.y * dimensions.x + low.x],
                                  source[high.y * dimensions.x + high.x], blend.x);
        const float4 sample = mix(top, bottom, blend.y);
        const float3 linear = max(sample.xyz, 0.0);
        // Bounded highlight rolloff keeps HDR scene lighting inspectable while
        // the sRGB drawable performs the final display conversion.
        const float3 shaded = linear / (1.0 + linear);
        // The sensor renderer marks background pixels transparent. Keep that
        // useful distinction in the presentation window: a missing/empty
        // camera image is a calm window backdrop, never an opaque black
        // result that looks like a rendering failure. Shaded geometry keeps
        // the renderer's own color unchanged.
        return float4(mix(backdrop, shaded, clamp(sample.w, 0.0, 1.0)), 1.0);
    }
    """
}

// This bridge is intentionally sendable: the frame slot is exclusively owned
// by the delivery until the MTKView command-buffer completion releases it.
public final class NumiWindowBridge: @unchecked Sendable {
    private let window: NumiWindowController
    // One condition owns cross-thread state. Pause can therefore sleep the
    // scheduler without polling, holding a command buffer, or advancing the
    // Metal world behind a frozen presentation.
    private let stateCondition = NSCondition()
    private var closed = false
    private var presentationEnabled = true
    private var simulationPaused = false
    private var restartRequested = false
    private var stepRequested = false
    private var inspectingState = false
    private var runtimeCheckPassed = false
    private var pendingNativeInspectionEnabled: Bool?
    private var latestPolicyReloadRequested = false
    private var pendingPolicySelection: NumiWindowPolicySelection?
    private var pendingSceneSelection: String?
    private var pendingTrainingRequest: NumiWindowTrainingRequest?
    private var pendingCameraControl: NumiWindowCameraControl?
    private var selectedPolicyURL: URL?
    private var completedPresentationCount: UInt64 = 0
    private var failedPresentationCount: UInt64 = 0
    private var outstandingDeliveries = 0

    @MainActor
    private init(window: NumiWindowController) {
        self.window = window
        window.onClose = { [weak self] in self?.markClosed() }
        window.onPresentationEnabledChanged = { [weak self] enabled in
            self?.setPresentationEnabled(enabled)
        }
        window.onSimulationPausedChanged = { [weak self] paused in
            self?.setSimulationPaused(paused)
        }
        window.onRestartRequested = { [weak self] in
            guard let self else { return }
            self.stateCondition.withLock {
                self.restartRequested = !self.closed
                self.stateCondition.broadcast()
            }
        }
        window.onStepRequested = { [weak self] in
            guard let self else { return }
            self.stateCondition.withLock {
                self.stepRequested = self.simulationPaused && !self.closed
                self.stateCondition.broadcast()
            }
        }
        window.onStateInspectionChanged = { [weak self] enabled in
            guard let self else { return }
            self.stateCondition.withLock { self.inspectingState = enabled }
        }
        window.onLatestPolicyRequested = { [weak self] in
            self?.requestLatestPolicyReload()
        }
        window.onPolicySelected = { [weak self] selection in
            self?.requestPolicySelection(selection)
        }
        window.onSceneSelected = { [weak self] id in
            self?.requestSceneSelection(id)
        }
        window.onTrainingRequested = { [weak self] request in
            self?.requestTraining(request)
        }
        window.onCameraChanged = { [weak self] control in
            self?.requestCameraControl(control)
        }
    }

    @MainActor
    public static func launch(
        canRestart: Bool = false,
        canReloadLatestPolicy: Bool = false,
        policyChoices: [NumiWindowPolicyChoice] = [],
        initialPolicyURL: URL? = nil,
        sceneChoices: [NumiWindowSceneChoice] = [],
        initialSceneID: String? = nil, showSceneAtLaunch: Bool = true
    ) throws -> NumiWindowBridge {
        precondition(Thread.isMainThread)
        let application = NSApplication.shared
        application.setActivationPolicy(.regular)
        let bridge = NumiWindowBridge(
            window: try NumiWindowController.make(
                canRestart: canRestart,
                canReloadLatestPolicy: canReloadLatestPolicy,
                policyChoices: policyChoices,
                initialPolicyURL: initialPolicyURL,
                sceneChoices: sceneChoices,
                initialSceneID: initialSceneID, showSceneAtLaunch: showSceneAtLaunch
            )
        )
        bridge.window.installApplicationMenu()
        bridge.setInitialPolicy(initialPolicyURL)
        application.activate(ignoringOtherApps: true)
        return bridge
    }

    var isClosed: Bool {
        stateCondition.withLock { closed }
    }

    var acceptsFrames: Bool {
        stateCondition.withLock { !closed && presentationEnabled }
    }

    var isSimulationPaused: Bool {
        stateCondition.withLock { simulationPaused }
    }

    var wantsStateSamples: Bool {
        stateCondition.withLock { inspectingState }
    }

    func reportStateSample(
        step: Int, q: [Float], contact: MetalRoboTaskContactSample?, position: [Float]
    ) {
        let sample = NumiStateSample(tick: step, configuration: q,
            peakNormalForce: contact?.peakNormalForce, contactCount: contact?.active,
            bodyA: contact?.bodyA, bodyB: contact?.bodyB, scenePosition: position)
        DispatchQueue.main.async { [window] in window.showStateSample(sample) }
    }

    var presentationCount: UInt64 {
        stateCondition.withLock { completedPresentationCount }
    }

    private var hasPendingSchedulerWork: Bool {
        pendingNativeInspectionEnabled != nil ||
            restartRequested || stepRequested ||
            latestPolicyReloadRequested ||
            pendingPolicySelection != nil ||
            pendingSceneSelection != nil ||
            pendingTrainingRequest != nil ||
            pendingCameraControl != nil
    }

    func waitWhileSimulationPaused() {
        stateCondition.lock()
        while simulationPaused && !closed && !hasPendingSchedulerWork {
            stateCondition.wait()
        }
        stateCondition.unlock()
    }

    func waitForPresentation(
        after count: UInt64,
        timeout: TimeInterval
    ) -> Bool {
        let deadline = Date(timeIntervalSinceNow: timeout)
        stateCondition.lock()
        let startingFailures = failedPresentationCount
        while completedPresentationCount <= count &&
                failedPresentationCount == startingFailures && !closed {
            if !stateCondition.wait(until: deadline) { break }
        }
        let presented = completedPresentationCount > count
        stateCondition.unlock()
        return presented
    }

    func waitForDeliveryDrain(timeout: TimeInterval) -> Bool {
        let deadline = Date(timeIntervalSinceNow: timeout)
        stateCondition.lock()
        // Close also drains: a drawable already committed to Metal still owns
        // its inspection slot even after AppKit has closed the window.
        while outstandingDeliveries != 0 {
            if !stateCondition.wait(until: deadline) { break }
        }
        let drained = outstandingDeliveries == 0
        stateCondition.unlock()
        return drained
    }

    private func markClosed() {
        stateCondition.lock()
        closed = true
        presentationEnabled = false
        simulationPaused = false
        pendingNativeInspectionEnabled = false
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func setPresentationEnabled(_ enabled: Bool) {
        stateCondition.lock()
        let nextEnabled = enabled && !closed
        if presentationEnabled != nextEnabled {
            presentationEnabled = nextEnabled
            pendingNativeInspectionEnabled = nextEnabled
        }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func setSimulationPaused(_ paused: Bool) {
        stateCondition.lock()
        simulationPaused = paused && !closed
        if !simulationPaused { stepRequested = false }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func requestLatestPolicyReload() {
        stateCondition.lock()
        if !closed { latestPolicyReloadRequested = true }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func requestPolicySelection(_ selection: NumiWindowPolicySelection) {
        stateCondition.lock()
        if !closed { pendingPolicySelection = selection }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func requestSceneSelection(_ id: String) {
        stateCondition.lock()
        if !closed { pendingSceneSelection = id }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    // Runtime integration probes use the same scheduler mailbox as AppKit.
    // They never mutate the native world or controller directly.
    func requestSceneSelectionForRuntimeCheck(_ id: String) {
        requestSceneSelection(id)
    }

    func requestPolicySelectionForRuntimeCheck(
        _ selection: NumiWindowPolicySelection
    ) {
        requestPolicySelection(selection)
    }

    @MainActor
    func beginInLibrary(checking: Bool, start: @escaping () -> Void) {
        window.beginInLibrary(start: start, checking: checking)
    }

    func checkLibrarySceneStart() {
        DispatchQueue.main.async { [self] in
            if !window.checkStartButton(.viewer) { window.closeWindow() }
        }
    }

    func requestProjectForRuntimeCheck(_ url: URL) {
        DispatchQueue.main.async { [self] in
            if url.pathExtension.lowercased() == "numicloth" {
                self.window.checkClothDocument(url) { passed in
                    if passed {
                        FileHandle.standardError.write(Data("Opened the cloth recording and closed its document window.\n".utf8))
                        self.closeAfterRuntimeCheck()
                    } else { self.window.closeWindow() }
                }
                return
            }
            if url.pathExtension.lowercased()=="numibench" {
                self.window.checkBench(url){ passed in
                    if passed {FileHandle.standardError.write(Data("Lift starter and workbench document opened and replayed\n".utf8));self.closeAfterRuntimeCheck()}else{self.window.closeWindow()}
                };return
            }
            if url.pathExtension.lowercased()=="numieffort" {
                self.window.checkEffortProject(url) { passed in
                    if passed {
                        FileHandle.standardError.write(Data("Joint effort comparison opened, plotted and replayed\n".utf8))
                        self.closeAfterRuntimeCheck()
                    } else { self.window.closeWindow() }
                }
                return
            }
            if url.pathExtension.lowercased() == "numistudy" {
                self.window.checkStudyProject(url) { passed in
                    if passed {
                        FileHandle.standardError.write(Data("numi start example and shared study opened, plotted and reproduced\n".utf8))
                        self.closeAfterRuntimeCheck()
                    } else { self.window.closeWindow() }
                }
                return
            }
            if (["numinet"] + NumiSPICE.extensions).contains(url.pathExtension.lowercased()) {
                self.window.checkNetworkProject(url) { passed in
                    if passed {
                        FileHandle.standardError.write(Data("numi network project opened, plotted and verified\n".utf8))
                        self.closeAfterRuntimeCheck()
                    } else { self.window.closeWindow() }
                }
                return
            }
            if url.standardizedFileURL == numiWindowAppResources()?.appending(path: "Examples/Panda Tabletop.numiproject").standardizedFileURL {
                if !self.window.checkStartButton(.panda) { self.window.closeWindow() }
                return
            }
            self.window.importRobotOrProject(at: url) { error in
                FileHandle.standardError.write(Data("numi project check import failed: \(error)\n".utf8))
                self.window.closeWindow()
            }
        }
    }

    func closeAfterRuntimeCheck() {
        stateCondition.withLock { runtimeCheckPassed = true }
        DispatchQueue.main.async { [window] in
            window.closeWindow()
        }
    }

    var didPassRuntimeCheck: Bool {
        stateCondition.withLock { runtimeCheckPassed }
    }

    func pauseAfterReplay(at control: Int? = nil) {
        setSimulationPaused(true)
        DispatchQueue.main.async { [window] in window.showCompletedReplay(at: control) }
    }

    func pauseAfterPhysicsFailure(_ summary: String) {
        setSimulationPaused(true)
        DispatchQueue.main.async { [window] in window.showPhysicsPaused(summary) }
    }

    func requestRestartForRuntimeCheck() {
        DispatchQueue.main.async { [window] in window.restartSimulation() }
    }

    func takeStepRequest() -> Bool {
        stateCondition.withLock {
            defer { stepRequested = false }
            return stepRequested && simulationPaused
        }
    }

    func takeRestartRequest() -> Bool {
        stateCondition.withLock {
            let requested = restartRequested
            restartRequested = false
            return requested
        }
    }

    func reportFailure(_ message: String) {
        DispatchQueue.main.async { [window] in window.showFailure(message) }
    }

    private func requestTraining(_ request: NumiWindowTrainingRequest) {
        stateCondition.lock()
        if !closed { pendingTrainingRequest = request }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func requestCameraControl(_ control: NumiWindowCameraControl) {
        stateCondition.lock()
        if !closed { pendingCameraControl = control }
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func setInitialPolicy(_ url: URL?) {
        stateCondition.withLock { selectedPolicyURL = url }
    }

    func takePendingNativeInspectionEnabled() -> Bool? {
        stateCondition.withLock {
            defer { pendingNativeInspectionEnabled = nil }
            return pendingNativeInspectionEnabled
        }
    }

    func takeCameraControl() -> NumiWindowCameraControl? {
        stateCondition.withLock {
            defer { pendingCameraControl = nil }
            return pendingCameraControl
        }
    }

    func takeLatestPolicyReloadRequest() -> Bool {
        stateCondition.withLock {
            defer { latestPolicyReloadRequested = false }
            return latestPolicyReloadRequested
        }
    }

    func takePolicySelection() -> NumiWindowPolicySelection? {
        stateCondition.withLock {
            defer { pendingPolicySelection = nil }
            return pendingPolicySelection
        }
    }

    func takeSceneSelection() -> String? {
        stateCondition.withLock {
            defer { pendingSceneSelection = nil }
            return pendingSceneSelection
        }
    }

    func takeTrainingRequest() -> NumiWindowTrainingRequest? {
        stateCondition.withLock {
            defer { pendingTrainingRequest = nil }
            return pendingTrainingRequest
        }
    }

    var selectedPolicy: URL? {
        stateCondition.withLock { selectedPolicyURL }
    }

    func reportPolicyInstalled(_ url: URL, revision: UInt64) {
        stateCondition.withLock { selectedPolicyURL = url }
        DispatchQueue.main.async { [window] in
            window.showInstalledPolicy(url, revision: revision)
        }
    }

    func reportPolicyRejected(_ error: Error) {
        let activePolicyURL = selectedPolicy
        let reason = numiWindowErrorSummary(error)
        DispatchQueue.main.async { [window] in
            window.showRejectedPolicy(
                activePolicyURL: activePolicyURL,
                reason: reason
            )
        }
    }

    func reportPolicyStatus(_ summary: String) {
        DispatchQueue.main.async { [window] in
            window.showPolicyStatus(summary)
        }
    }

    func reportConfigurationInstalled(
        _ id: String,
        policyURL: URL?,
        contract: NumiWindowPolicyContract
    ) {
        stateCondition.withLock { selectedPolicyURL = policyURL }
        DispatchQueue.main.async { [window] in
            window.showConfigurationInstalled(
                id,
                policyURL: policyURL,
                contract: contract
            )
        }
    }

    func reportConfigurationRestored(
        _ id: String,
        policyURL: URL?,
        contract: NumiWindowPolicyContract?,
        summary: String
    ) {
        stateCondition.withLock { selectedPolicyURL = policyURL }
        DispatchQueue.main.async { [window] in
            window.showConfigurationRestored(
                id,
                policyURL: policyURL,
                contract: contract,
                summary: summary
            )
        }
    }

    func reportTrainingStatus(
        _ summary: String,
        active: Bool,
        policyURL: URL? = nil,
        artifactsURL: URL? = nil
    ) {
        if let policyURL {
            stateCondition.withLock { selectedPolicyURL = policyURL }
        }
        DispatchQueue.main.async { [window] in
            window.showTrainingStatus(
                summary,
                active: active,
                policyURL: policyURL,
                artifactsURL: artifactsURL
            )
        }
    }

    public func publish(
        frame: MetalRoboTaskInspectionFrame,
        context: MetalRoboTaskRolloutContext
    ) {
        guard acceptsFrames else {
            context.releaseInspectionFrame(slotIndex: frame.slotIndex)
            return
        }
        stateCondition.withLock { outstandingDeliveries += 1 }
        let delivery = WindowFrameDelivery(
            frame: frame,
            release: {
                context.releaseInspectionFrame(slotIndex: frame.slotIndex)
            },
            complete: { [weak self] succeeded in
                guard let self else { return }
                self.stateCondition.lock()
                if succeeded {
                    self.completedPresentationCount &+= 1
                } else {
                    self.failedPresentationCount &+= 1
                }
                self.outstandingDeliveries -= 1
                self.stateCondition.broadcast()
                self.stateCondition.unlock()
            }
        )
        DispatchQueue.main.async { [weak self, window] in
            guard self?.acceptsFrames == true else {
                delivery.discard()
                return
            }
            window.offer(delivery)
        }
    }
}
