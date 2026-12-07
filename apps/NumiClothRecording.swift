import Foundation

enum TowelFrictionLaw: String, Decodable, CaseIterable {
    case fixedDistance = "fixed-distance"
    case fixedSpeed = "fixed-speed"
    var title: String { self == .fixedSpeed ? "Fixed slip speed" : "Fixed slip distance" }
}

struct ClothRecording: Decodable {
    static let maximumFrames = 57_601
    struct Frame: Decodable, Equatable {
        let steps: Int, status: Int, rms: Double, worstNode: Int, worstForceResidualN: Double
        let positions: [SIMD3<Float>], q: [Float], action: [Float]
        let pads: [[Double]]
        let arm: [[Float]]?, armQuaternions: [[Float]]?
    }
    let format: String, scene: String, dt: Double, triangles: [[Int]], frames: [Frame]
    struct Parameters: Decodable, Equatable {
        let shear, bulk, bend, density, friction: Double
        let solver: String
        let frictionLaw: TowelFrictionLaw?
        let schemaRevision: Int?
        let pins: [UInt32]?
        let shaderSHA256, solverCodeSHA256, worldSHA256, rigAssetsSHA256, optimizerWeightsSHA256: String?
        let iterations, controlSubsteps, repairSweeps, learnedIterations: Int
        let newton: Bool

        var runtimeIdentity: [String?] {
            [worldSHA256, shaderSHA256, solverCodeSHA256, rigAssetsSHA256, optimizerWeightsSHA256]
        }
        func samePhysics(as other: Self) -> Bool {
            frictionLaw == other.frictionLaw && solver == other.solver && shear == other.shear &&
            bulk == other.bulk && bend == other.bend && density == other.density && friction == other.friction &&
            iterations == other.iterations && newton == other.newton && repairSweeps == other.repairSweeps &&
            learnedIterations == other.learnedIterations
        }
    }
    var parameters: Parameters?
    private enum CodingKeys: String, CodingKey { case format, scene, dt, triangles, frames }

    func frameDescription(_ frame: Frame) -> String {
        String(format:"Step %d, %.3f seconds",frame.steps,Double(frame.steps)*dt)
    }
    /// Frame batches keep Foundation's temporary JSON index bounded for large native captures.
    static func read(_ bytes: Data) throws -> Self {
        guard bytes.count <= 256 * 1024 * 1024 else { throw CocoaError(.fileReadTooLarge) }
        let decoder = JSONDecoder()
        if bytes.count > 4 * 1024 * 1024,
           let recording = try? readBatches(bytes, decoder: decoder) {
            return try recording.validated()
        }
        var recording = try decoder.decode(Self.self, from: bytes)
        recording.parameters = try? decoder.decode(Parameters.self, from: bytes)
        return try recording.validated()
    }

    private static func readBatches(_ bytes: Data, decoder: JSONDecoder) throws -> Self {
        struct Header: Decodable {
            let format: String, scene: String, dt: Double, triangles: [[Int]], frames: String
        }
        let corrupt = CocoaError(.fileReadCorruptFile)
        let marker = Data(",\"frames\":[".utf8)
        guard let start = bytes.range(of: marker) else { throw corrupt }
        // A sentinel confirms that this is the selected root key, even in documents with extra fields.
        let sentinel = UUID().uuidString
        var envelope = Data(bytes[..<start.lowerBound])
        envelope.append(contentsOf: ",\"frames\":\"\(sentinel)\"}".utf8)
        let header = try decoder.decode(Header.self, from: envelope)
        guard header.frames == sentinel else { throw corrupt }

        var end = bytes.endIndex
        while end > start.upperBound && [9, 10, 13, 32].contains(bytes[end-1]) { end -= 1 }
        guard end >= start.upperBound + 2, bytes[end-2] == 93, bytes[end-1] == 125 else { throw corrupt }
        let arrayEnd = end - 2
        let separator = Data("},{\"steps\":".utf8)
        let batchSize = 1024 * 1024
        var frames: [Frame] = []
        var cursor = start.upperBound
        while cursor < arrayEnd {
            var stop = arrayEnd
            if arrayEnd - cursor > batchSize,
               let boundary = bytes.range(of: separator, in: (cursor + batchSize)..<arrayEnd) {
                stop = boundary.lowerBound + 1
            }
            var batch = Data(capacity: stop - cursor + 2)
            batch.append(91)
            batch.append(bytes[cursor..<stop])
            batch.append(93)
            let decoded = try decoder.decode([Frame].self, from: batch)
            guard decoded.count <= Self.maximumFrames - frames.count else { throw corrupt }
            frames.append(contentsOf: decoded)
            cursor = stop == arrayEnd ? arrayEnd : stop + 1
        }
        return Self(format: header.format, scene: header.scene, dt: header.dt,
                    triangles: header.triangles, frames: frames,
                    parameters: try? decoder.decode(Parameters.self, from: envelope))
    }

    func validated() throws -> Self {
        let recognized = (format == "numi.cloth.v1" && parameters?.frictionLaw == nil) ||
            (format == "numi.cloth.v2" && parameters?.schemaRevision == 4 && parameters?.frictionLaw == .fixedSpeed)
        guard recognized, dt.isFinite, dt > 0, !triangles.isEmpty,
              let n = frames.first?.positions.count, n > 0, n <= 16384, frames.count <= Self.maximumFrames,
              triangles.allSatisfy({ $0.count == 3 && $0.allSatisfy { (0..<n).contains($0) } }),
              frames.first!.steps >= 0, zip(frames, frames.dropFirst()).allSatisfy({ $0.steps <= $1.steps }),
              frames.allSatisfy({ f in (Double(f.steps)*dt).isFinite && f.positions.count == n && f.positions.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
                  && f.pads.allSatisfy { $0.count == 7 && $0.allSatisfy(\.isFinite) && $0[3] > 0 }
                  && (f.arm ?? []).allSatisfy { $0.count == 3 && $0.allSatisfy(\.isFinite) }
                  && (f.armQuaternions ?? []).allSatisfy { $0.count == 4 && $0.allSatisfy(\.isFinite) }
                  && (f.armQuaternions == nil || f.armQuaternions?.count == f.arm?.count)
                  && (0..<n).contains(f.worstNode) }) else { throw CocoaError(.fileReadCorruptFile) }
        return self
    }
}

/// The workbench starts a new run on its installed model. Preserve the recorded
/// input schedule separately from the output frames used by Verify replay.
struct ClothRunRecipe {
    static let sceneNames = [
        "drape": "Pinned towel", "layers": "Two-layer drape", "press": "Fingertip pressure",
        "panda-fold": "Panda fold trial", "panda-open": "Panda with open fingers"
    ]
    let scene: String
    let name: String
    let side: Int
    let ticks: Int
    let parameters: ClothRecording.Parameters
    let commands: Data?
    var stiffness: Double { parameters.shear / 35 }

    init?(_ recording: ClothRecording) {
        guard let name = Self.sceneNames[recording.scene], let p = recording.parameters,
              let first = recording.frames.first, first.steps == 0 else { return nil }
        let panda = recording.scene.hasPrefix("panda-")
        let layers = recording.scene == "layers" ? 2 : 1
        let side = Int(sqrt(Double(first.positions.count / layers)))
        let steps = recording.frames.count - 1
        let sub = p.controlSubsteps
        let scale = p.shear / 35
        func close(_ x: Double, _ y: Double) -> Bool { abs(x - y) <= abs(y) * 1e-6 }
        guard (3...(panda ? 48 : 64)).contains(side), side * side * layers == first.positions.count,
              (1...(panda ? 32 : 1)).contains(sub), steps % sub == 0, (1...1800).contains(steps / sub),
              close(recording.dt, panda ? 0.02 / Double(sub) : 1.0 / 300.0),
              (1...(panda ? 128 : 100)).contains(p.iterations), (1...128).contains(p.repairSweeps),
              (1...8).contains(p.learnedIterations), scale > 0, scale <= 10, (0...10).contains(p.friction),
              close(p.density, 0.32), close(p.bulk, 80 * scale), close(p.bend, 8e-5 * scale),
              ["neural", "lbfgs", "vbd"].contains(p.solver) || (panda && p.solver == "tangent")
        else { return nil }
        var bytes = Data()
        var previous = [Float]()
        for (index, frame) in recording.frames.enumerated() {
            guard frame.status == 0, frame.steps == index else { return nil }
            guard panda && index > 0 else { continue }
            guard frame.action.count == 9, frame.action.allSatisfy(\.isFinite) else { return nil }
            if (index - 1) % sub == 0 {
                previous = frame.action
                for value in previous {
                    var bits = value.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { bytes.append(contentsOf: $0) }
                }
            } else if frame.action != previous { return nil }
        }
        self.scene = recording.scene
        self.name = name
        self.side = side
        self.ticks = steps / sub
        self.parameters = p
        self.commands = panda ? bytes : nil
    }

    func configure(_ process: Process, resources: URL, work: URL, output: URL,
                   mesh: Int, stiffness: Double, friction: Double) throws {
        let helpers = resources.deletingLastPathComponent().appendingPathComponent("Helpers")
        let material = [String(stiffness), String(friction)]
        if let commands {
            let file = work.appendingPathComponent("recorded-actions.f32")
            try commands.write(to: file)
            process.executableURL = helpers.appendingPathComponent("numi-panda-cloth")
            process.arguments = [resources.path, resources.appendingPathComponent("Examples/Panda Tabletop.numiproject").path,
                                 String(scene.dropFirst(6)), String(ticks), output.path, String(mesh),
                                 String(parameters.iterations)] + material + [file.path, parameters.solver]
            var environment = ProcessInfo.processInfo.environment
            environment["NUMI_TOWEL_SUBSTEPS"] = String(parameters.controlSubsteps)
            environment["NUMI_TOWEL_FRICTION_LAW"] = (parameters.frictionLaw ?? .fixedDistance).rawValue
            environment["NUMI_TOWEL_REPAIR_SWEEPS"] = String(parameters.repairSweeps)
            environment["NUMI_TOWEL_LEARNED_ITERATIONS"] = String(parameters.learnedIterations)
            environment["NUMI_TOWEL_NEWTON"] = parameters.newton ? "1" : "0"
            process.environment = environment
        } else {
            let physics = resources.appendingPathComponent("NeuralCloth")
            process.executableURL = helpers.appendingPathComponent("numi-cloth")
            process.arguments = [physics.appendingPathComponent("NumiNeuralCloth.metallib").path,
                                 physics.appendingPathComponent("nedo-fp32.bin").path,
                                 scene, parameters.solver, String(side), String(ticks),
                                 String(parameters.iterations), output.path] + material
        }
    }
}
