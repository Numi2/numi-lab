import Foundation

struct ClothRecording: Decodable {
    struct Frame: Decodable, Equatable {
        let steps: Int, status: Int, rms: Double, worstNode: Int, worstForceResidualN: Double
        let positions: [SIMD3<Float>], q: [Float], action: [Float]
        let pads: [[Double]]
        let arm: [[Float]]?, armQuaternions: [[Float]]?
    }
    let format: String, scene: String, dt: Double, triangles: [[Int]], frames: [Frame]
    func frameDescription(_ frame: Frame) -> String {
        String(format:"Step %d, %.3f seconds",frame.steps,Double(frame.steps)*dt)
    }
    /// Frame batches keep Foundation's temporary JSON index bounded for large native captures.
    static func read(_ bytes: Data) throws -> Self {
        let decoder = JSONDecoder()
        if bytes.count > 4 * 1024 * 1024,
           let recording = try? readBatches(bytes, decoder: decoder) {
            return try recording.validated()
        }
        return try decoder.decode(Self.self, from: bytes).validated()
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
            guard decoded.count <= 10000 - frames.count else { throw corrupt }
            frames.append(contentsOf: decoded)
            cursor = stop == arrayEnd ? arrayEnd : stop + 1
        }
        return Self(format: header.format, scene: header.scene, dt: header.dt,
                    triangles: header.triangles, frames: frames)
    }

    func validated() throws -> Self {
        guard format == "numi.cloth.v1", dt.isFinite, dt > 0, !triangles.isEmpty,
              let n = frames.first?.positions.count, n > 0, n <= 16384, frames.count <= 10000,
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
