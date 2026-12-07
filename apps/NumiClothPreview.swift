import AppKit
import SceneKit

// The native recorder appends frame objects to one JSON array. Decode only the
// newest complete frame in each read. The final document always uses the normal importer.
struct ClothPreviewReader {
    private let arrayMarker = Data(#""frames":["#.utf8)
    private var header: ClothRecording?
    private var pending = Data()
    private var cursor = 0
    private var frameStart = 0
    private var depth = 0
    private var quoted = false
    private var escaped = false

    mutating func consume(_ input: Data) throws -> ClothRecording? {
        pending.append(input)
        guard pending.count <= 4 * 1024 * 1024 else { throw CocoaError(.fileReadTooLarge) }
        if header == nil {
            guard let marker = pending.range(of: arrayMarker) else { return nil }
            var bytes = pending.subdata(in: 0..<marker.upperBound)
            bytes.append(contentsOf: "]}".utf8)
            header = try JSONDecoder().decode(ClothRecording.self, from: bytes)
            header?.parameters = try? JSONDecoder().decode(ClothRecording.Parameters.self, from: bytes)
            pending = pending.subdata(in: marker.upperBound..<pending.count)
        }

        var newest: Range<Int>?
        pending.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            while cursor < bytes.count {
                let byte = bytes[cursor]
                if quoted {
                    if escaped { escaped = false }
                    else if byte == 92 { escaped = true }
                    else if byte == 34 { quoted = false }
                } else if byte == 34 {
                    quoted = true
                } else if byte == 123 {
                    if depth == 0 { frameStart = cursor }
                    depth += 1
                } else if byte == 125 && depth > 0 {
                    depth -= 1
                    if depth == 0 { newest = frameStart..<(cursor + 1) }
                }
                cursor += 1
            }
        }
        guard let newest, let header else { return nil }
        let frame = try JSONDecoder().decode(ClothRecording.Frame.self, from: pending.subdata(in: newest))
        let consumed = newest.upperBound
        pending = pending.subdata(in: consumed..<pending.count)
        cursor -= consumed
        frameStart = depth > 0 ? frameStart - consumed : 0
        guard frame.status == 0 else { return nil }
        return try ClothRecording(format: header.format, scene: header.scene, dt: header.dt,
                                  triangles: header.triangles, frames: [frame], parameters: header.parameters).validated()
    }
}

@MainActor
func checkLiveTowel(_ resources: URL, _ reference: URL) throws {
    let expected = try ClothSession.Loaded(Data(contentsOf: reference))
    let window = NumiClothWindow(resources: resources)
    let session = window.session
    window.present()
    defer { session.stop(); window.window.close() }
    func require(_ value: Bool, _ why: String) throws {
        if !value { throw NSError(domain: "NumiLiveTowel", code: 1, userInfo: [NSLocalizedDescriptionKey:why]) }
    }
    try require(expected.recording.scene == "panda-fold" && expected.recording.frames.count == 1401,
                "Choose the complete reference Panda fold.")
    let vertices = expected.recording.frames[0].positions.count
    let side = Int(Double(vertices).squareRoot())
    try require(side * side == vertices && ClothSession.pandaMeshSides.contains(side), "Choose a supported Panda mesh.")
    session.pandaMeshSide = side
    func sceneView(_ node: NSView) -> SCNView? {
        if let scene = node as? SCNView { return scene }
        return node.subviews.lazy.compactMap(sceneView).first
    }
    func matchesDisplay(_ snapshot: ClothRecording, _ frame: ClothRecording.Frame) -> Bool {
        guard let root = window.window.contentView, let view = sceneView(root),
              view.accessibilityValue() as? String == snapshot.frameDescription(frame),
              let mesh = view.scene?.rootNode.childNode(withName:"cloth-mesh",recursively:true)?.geometry,
              let vertices = mesh.sources(for:.vertex).first, vertices.vectorCount == frame.positions.count,
              vertices.usesFloatComponents, [4,8].contains(vertices.bytesPerComponent) else { return false }
        return vertices.data.withUnsafeBytes { bytes in
            for (i,p) in frame.positions.enumerated() {
                let axes = [p[0],p[2],-p[1]]
                for j in 0..<3 {
                    let offset = vertices.dataOffset + i*vertices.dataStride + j*vertices.bytesPerComponent
                    guard offset >= 0 && offset+vertices.bytesPerComponent <= bytes.count else { return false }
                    let v = vertices.bytesPerComponent == 4 ? bytes.loadUnaligned(fromByteOffset:offset,as:Float.self) :
                        Float(bytes.loadUnaligned(fromByteOffset:offset,as:Double.self))
                    if v != axes[j] { return false }
                }
            }
            return true
        }
    }
    var runs = [[String:Any]]()
    // First exercise Run from the empty viewer. Then cancel a second simulation
    // and check that the preceding complete recording is still the document.
    for cancel in [false, true] {
        var steps = [Int]()
        var first: Double?
        var firstDisplay: Double?
        var displayed = Set<Int>()
        let start = ProcessInfo.processInfo.systemUptime
        session.run()
        while session.running && ProcessInfo.processInfo.systemUptime - start < (side == 11 ? 90 : 360) {
            RunLoop.current.run(until: Date().addingTimeInterval(0.01))
            guard let snapshot = session.liveFrame, let frame = snapshot.frames.first else { continue }
            let observedMs = (ProcessInfo.processInfo.systemUptime - start) * 1000
            if !displayed.contains(frame.steps), matchesDisplay(snapshot,frame) {
                displayed.insert(frame.steps)
                if firstDisplay == nil { firstDisplay = observedMs }
            }
            if cancel && first != nil && firstDisplay != nil { session.stop(); continue }
            guard steps.last != frame.steps else { continue }
            try require(expected.recording.frames.indices.contains(frame.steps) &&
                        frame == expected.recording.frames[frame.steps] &&
                        snapshot.triangles == expected.recording.triangles,
                        "A live frame differs from the corresponding reference state.")
            try require(steps.last.map { frame.steps > $0 } ?? true, "Live frames moved backwards.")
            if first == nil { first = observedMs }
            steps.append(frame.steps)
            if cancel && firstDisplay != nil { session.stop() }
        }
        let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000
        try require(!session.running && session.liveFrame == nil && first != nil && firstDisplay != nil, "Live preview or completion missing. " + session.message)
        try require(session.recording?.frames == expected.recording.frames, "Completed or preserved recording differs from the reference.")
        if !cancel {
            try require(steps.count >= 3 && displayed.count >= 3 && session.message.contains("1400 accepted substeps") &&
                        session.history?.recordingHash == expected.history.recordingHash,
                        "The full fold did not finish with its original recording identity. " + session.message)
        }
        runs.append(["cancelled":cancel,"firstPreviewMs":first!, "firstSceneUpdateMs":firstDisplay!, "elapsedMs":elapsed,
                     "previewSteps":steps, "verifiedSceneSteps":displayed.sorted()])
    }
    session.mode = "Pinned towel"
    session.pandaMeshSide = 11
    let openStart = ProcessInfo.processInfo.systemUptime
    var opened = false
    session.openRecording(reference) { opened = true }
    while session.running && ProcessInfo.processInfo.systemUptime - openStart < 60 {
        RunLoop.current.run(until: Date().addingTimeInterval(0.01))
    }
    let openMs = (ProcessInfo.processInfo.systemUptime - openStart) * 1000
    try require(opened && session.mode == "Panda fold trial" && session.pandaMeshSide == side &&
                session.history?.recordingHash == expected.history.recordingHash,
                "Opening the document did not restore its mesh and scene.")
    var inspected = [[String:Any]]()
    for finger in TowelFinger.allCases {
        guard let peak = expected.history.loads[finger.rawValue].peakFrame else {
            throw CocoaError(.fileReadCorruptFile)
        }
        session.finger = finger
        session.inspectFinger(at: peak)
        let until = Date().addingTimeInterval(5)
        while !matchesDisplay(expected.recording, expected.recording.frames[peak]) && Date() < until {
            RunLoop.current.run(until: Date().addingTimeInterval(0.01))
        }
        try require(session.focusFinger && session.frame == peak &&
                    matchesDisplay(expected.recording, expected.recording.frames[peak]),
                    "The selected fingertip peak did not display its recorded mesh.")
        inspected.append(["finger":finger.name, "frame":peak, "forceN":expected.history.loads[finger.rawValue].peak])
    }
    let result: [String:Any] = ["runs":runs,"frames":expected.recording.frames.count,
                               "openMs":openMs,"meshSide":side,"inspectedPeaks":inspected,
                               "recordingSHA256":expected.history.recordingHash]
    print(String(decoding:try JSONSerialization.data(withJSONObject:result,options:[.sortedKeys]),as:UTF8.self))
}

@MainActor
func checkSavedTowel(_ resources: URL, _ reference: URL) throws {
    let expected = try ClothSession.Loaded(Data(contentsOf: reference))
    let session = ClothSession(resources)
    defer { session.stop() }
    func require(_ value: Bool, _ why: String) throws {
        if !value { throw NSError(domain:"NumiSavedTowel", code:1, userInfo:[NSLocalizedDescriptionKey:why]) }
    }
    func waitForSession() throws {
        let deadline = Date().addingTimeInterval(180)
        while session.running && Date() < deadline {
            RunLoop.current.run(until:Date().addingTimeInterval(0.01))
        }
        try require(!session.running, "Timed out waiting for the towel workbench.")
    }
    session.stiffness = 2.8
    session.friction = 0.1
    var opened = false
    session.openRecording(reference) { opened = true }
    try waitForSession()
    try require(opened && session.history?.recordingHash == expected.history.recordingHash, session.message)
    guard let recipe = session.recipe else {
        try require(session.mode == ClothSession.inspectionMode, "An unavailable scene selected a different preset.")
        session.run()
        try require(!session.running, "An unavailable scene started another experiment.")
        session.usePreset()
        try require(session.mode == "Panda fold trial" && session.recipe == nil, "Could not select a fresh preset.")
        print("{\"inspectionOnly\":true}")
        return
    }
    try require(session.mode == recipe.name && session.stiffness == recipe.stiffness &&
                session.friction == recipe.parameters.friction, "Recorded scene or material was lost.")
    session.run()
    try waitForSession()
    try require(session.message.contains("accepted substeps") && session.recording?.frames == expected.recording.frames &&
                session.recording?.parameters?.samePhysics(as: recipe.parameters) == true &&
                session.recording?.parameters?.controlSubsteps == recipe.parameters.controlSubsteps, "Rerun changed the physics. " + session.message)
    let exactHash = session.history?.recordingHash == expected.history.recordingHash
    session.stiffness = recipe.stiffness < 2 ? 2.25 : 0.75
    session.friction = recipe.parameters.friction < 0.5 ? 0.85 : 0.15
    session.run()
    try waitForSession()
    guard let changed = session.recording, let edited = ClothRunRecipe(changed) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    try require(session.message.contains("accepted substeps") && edited.scene == recipe.scene && edited.ticks == recipe.ticks &&
                edited.parameters.solver == recipe.parameters.solver && edited.commands == recipe.commands &&
                abs(edited.stiffness - session.stiffness) < 1e-5 && abs(edited.parameters.friction - session.friction) < 1e-5,
                "Changing the material lost the recorded motion or failed to apply the edit. " + session.message)
    session.usePreset()
    try require(session.recipe == nil && session.stiffness == 1 && session.friction == 0.7, "Could not restore the preset.")
    let result: [String: Any] = ["scene":recipe.scene,"controlsOrSteps":recipe.ticks,"meshSide":recipe.side,
        "recordedStiffness":recipe.stiffness,"recordedFriction":recipe.parameters.friction,
        "frames":expected.recording.frames.count,"identicalPhysics":true,"identicalFile":exactHash,
        "editedStiffness":edited.stiffness,"editedFriction":edited.parameters.friction,
        "retainedCommandBytes":recipe.commands?.count ?? 0]
    print(String(decoding:try JSONSerialization.data(withJSONObject:result,options:[.sortedKeys]),as:UTF8.self))
}

@MainActor
func checkTowelRefinement(_ resources: URL, _ original: URL, _ expected: URL) throws {
    let window = NumiClothWindow(resources: resources)
    let session = window.session
    window.present()
    defer { session.stop(); window.window.close() }
    func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw NSError(domain:"NumiTowelRefinement", code:1, userInfo:[NSLocalizedDescriptionKey:message]) }
    }
    func wait() throws {
        let deadline = Date().addingTimeInterval(240)
        while session.running && Date() < deadline { RunLoop.current.run(until:Date().addingTimeInterval(0.01)) }
        try require(!session.running, "The desktop refinement did not finish.")
    }
    session.openRecording(original) {}
    try wait()
    let coarse = try TowelStepComparison.read(original)
    try require(session.substeps == coarse.parameters?.controlSubsteps &&
                session.frictionLaw == (coarse.parameters?.frictionLaw ?? .fixedDistance), "Lost the recorded friction or step setting.")
    session.refineSteps()
    try wait()
    let fine = try TowelStepComparison.read(expected)
    guard let comparison = session.stepComparison else {
        throw NSError(domain:"NumiTowelRefinement", code:1, userInfo:[NSLocalizedDescriptionKey:session.message])
    }
    try require(session.recording?.frames == fine.frames && session.recording?.parameters == fine.parameters,
                "Desktop refinement differs from the independent finer recording.")
    for (peak, side) in [(comparison.leftForceN, TowelFinger.left), (comparison.rightForceN, .right)] {
        session.inspectDifference(peak, finger:side)
        try require(session.frame == peak.control * comparison.firstSubsteps && session.finger == side && session.focusFinger,
                    "Selecting a force difference lost its control or fingertip.")
    }
    session.inspectDifference(comparison.clothRmsMm)
    try require(!session.focusFinger && session.frame == comparison.clothRmsMm.control * comparison.firstSubsteps,
                "Selecting the cloth difference lost its control.")
    session.compareSteps(with: original)
    try wait()
    if coarse.parameters?.runtimeIdentity == fine.parameters?.runtimeIdentity {
        try require(session.stepComparison?.clothRmsMm.value == comparison.clothRmsMm.value,
                    "Reopening the coarse recording changed the comparison.")
    } else {
        try require(session.stepComparison == nil && session.message.contains("runtimes"),
                    "Direct comparison accepted two different runtimes without replay.")
    }
    print(String(decoding:try JSONEncoder().encode(comparison), as:UTF8.self))
}
