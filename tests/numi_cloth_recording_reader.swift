import Foundation

@main
struct ClothRecordingReaderTests {
    static func require(_ condition: Bool, _ message: String) throws {
        if !condition {
            throw NSError(domain: "ClothRecordingReaderTests", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: message])
        }
    }

    static func check(_ bytes: Data) throws {
        let reference = try JSONDecoder().decode(ClothRecording.self, from: bytes).validated()
        let actual = try ClothRecording.read(bytes)
        let settings = try? JSONDecoder().decode(ClothRecording.Parameters.self, from: bytes)
        try require(actual.parameters == settings, "Recorded run settings differ between decoding paths")
        try require(actual.format == reference.format && actual.scene == reference.scene &&
                    actual.dt == reference.dt && actual.triangles == reference.triangles &&
                    actual.frames == reference.frames, "Document differs from whole-file decoding")
    }

    static func main() throws {
        let point = "[0.125,-0.5,1.25]"
        let vertices = Array(repeating: point, count: 256).joined(separator: ",")
        let root = #"{"format":"numi.cloth.v1","scene":"test","dt":0.005,"shear":49,"bulk":112,"bend":0.000112,"density":0.32,"friction":0.45,"solver":"neural","iterations":8,"controlSubsteps":1,"repairSweeps":12,"learnedIterations":1,"newton":true,"triangles":[[0,1,2]]"#
        func frame(_ i: Int) -> String {
            "{\"steps\":\(i),\"status\":0,\"rms\":0,\"worstNode\":0,\"worstForceResidualN\":0," +
            "\"positions\":[\(vertices)],\"q\":[],\"action\":[],\"pads\":[]}"
        }
        let frames = (0..<1100).map(frame).joined(separator: ",")
        let document = root + ",\"frames\":[" + frames + "]}\n"
        try require(document.utf8.count > 4 * 1024 * 1024, "Fixture must exercise batched decoding")
        try check(Data(document.utf8))
        // Older or edited files may move the frame list, use whitespace or include unknown fields.
        try check(Data((root + ",\"frames\" : [" + frames + "],\"note\":true}").utf8))
        let unknown = ",\"other\":{\"nested\":true,\"frames\":[{\"steps\":-1}]}"
        try check(Data((root + unknown + ",\"frames\":[" + frames + "]}").utf8))
        // A candidate boundary inside an unknown field must not change the selected frame list.
        let nested = frames.replacingOccurrences(of: "\"q\":[]", with: "\"extra\":[{\"i\":0},{\"steps\":2}],\"q\":[]")
        try check(Data((root + ",\"frames\":[" + nested + "]}").utf8))
        for invalid in ["[1,2]", "[1,2,3,4]", "[1e200,0,0]", "[1,\"bad\",0]"] {
            let damaged = frame(1100).replacingOccurrences(of: point, with: invalid)
            let bytes = Data((root + ",\"frames\":[" + frames + "," + damaged + "]}").utf8)
            try require((try? ClothRecording.read(bytes)) == nil, "Accepted an invalid vertex")
        }
        var truncated = Data(document.utf8)
        truncated.removeLast(64)
        try require((try? ClothRecording.read(truncated)) == nil, "Accepted a truncated frame")
        for path in CommandLine.arguments.dropFirst() {
            try check(Data(contentsOf: URL(fileURLWithPath: path)))
        }
        print("Whole-file and batched readers agree on every vertex, joint, force and frame.")
    }
}
