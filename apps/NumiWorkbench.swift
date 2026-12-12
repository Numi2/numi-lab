import Foundation

struct MechanismRecord: Codable {
  var session = MechanismSession()
  var name: String
  var packed: Data
  var inventory: String
  // Filesystem context belongs to the open document, never to its portable data.
  var workingDocument: URL?
  enum CodingKeys: String, CodingKey {
    case name, packed, inventory, sweep, rangeEdits, steps, drive, body, massScale, backend
    case requiresReferenceDynamics, requiresNoSlip, solverRevision, recording, inspection
    case referenceTrace, poses, trace, diagnostics
  }
  var sweep: MechanismSweep?
  var rangeEdits: String?
  var steps = 100
  var drive = 0.08
  var body = 0
  var massScale = 1.0
  var backend = "projected"
  var requiresReferenceDynamics: Bool?
  var requiresNoSlip: Bool?
  var solverRevision: Int?
  var recording: ControlRecording?
  var inspection: LogInspection?
  var referenceTrace: String?
  var poses: Data?
  // Derived presentation data. Archives use the complete portable CSV.
  var normalSamples: [Double]?
  var trace = ""
  var diagnostics = ""
  var executableBackend: String {
    if backend == "active-set" {
      switch solverRevision {
      case 5: return backend
      case 4: return "active-set-v4"
      default: return "active-set-v3"
      }
    }
    guard backend == "projected" else { return backend }
    switch solverRevision {
    case nil: return "projected-v1"
    case 2: return "projected-v2"
    case 3: return "projected-v3"
    case 4: return "projected-v4"
    default: return "projected"
    }
  }
  var solverName: String {
    switch executableBackend {
    case "mujoco": return "MuJoCo"
    case "projected-v1": return "Numi projected (build 26)"
    case "projected-v2", "active-set", "active-set-v4", "active-set-v3": return "Numi active-set"
    default:
      let usedSharedConstraints = diagnostics.split(whereSeparator: { $0.isWhitespace })
        .contains { $0.hasPrefix("compatible_stages=") && $0 != "compatible_stages=0" }
      return usedSharedConstraints ? "Numi + MuJoCo constraints" : "Numi active-set"
    }
  }
  static func scratch<T>(near document: URL?, _ action: (URL) throws -> T) throws -> T {
    let dir = try numiDocumentWorkspace(near: document)
    defer { try? FileManager.default.removeItem(at: dir) }
    return try action(dir)
  }
  @discardableResult static func helper(_ args: [String], _ dir: URL, workingDirectory: URL? = nil)
    throws -> String
  {
    let process = Process()
    process.executableURL = Bundle.main.bundleURL.appending(
      path: "Contents/Helpers/metalrobo_mechanism")
    process.arguments = args
    if let workingDirectory { process.currentDirectoryURL = workingDirectory }
    let path = dir.appending(path: "command.log")
    try Data().write(to: path)
    let file = try FileHandle(forWritingTo: path)
    defer { try? file.close() }
    process.standardError = file
    process.standardOutput = file
    try NumiChildProcess.run(process)
    let text = try String(contentsOf: path, encoding: .utf8)
    guard process.terminationStatus == 0 else {
      throw NetworkError(
        text.isEmpty ? "Mechanism helper stopped before completing the run." : text)
    }
    return text
  }
  static func load(_ xml: URL, workingDocument: URL? = nil) throws -> Self {
    let location = workingDocument ?? xml
    return try scratch(near: location) { dir in
      let model = dir.appending(path: "model.mjb")
      let inventory = dir.appending(path: "inventory.tsv")
      let capabilities = try helper(
        [
          "--compile-mechanism", xml.lastPathComponent, model.path, "--inventory-out",
          inventory.path,
        ],
        dir, workingDirectory: xml.deletingLastPathComponent())
      let info = try String(contentsOf: inventory, encoding: .utf8)
      guard let size = try model.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= BenchArchive.modelLimit
      else { throw NetworkError("Packed mechanism exceeds 1 GiB.") }
      let noSlip = capabilities.split(whereSeparator: \.isNewline).contains(
        "requires_mujoco_noslip")
      let reference = capabilities.split(whereSeparator: \.isNewline).contains(
        "requires_mujoco_dynamics")
      return Self(
        name: xml.lastPathComponent, packed: try Data(contentsOf: model, options: .alwaysMapped), inventory: info, workingDocument: location,
        backend: noSlip || reference ? "mujoco" : "projected",
        requiresReferenceDynamics: reference ? true : nil, requiresNoSlip: noSlip ? true : nil,
        solverRevision: 5)
    }
  }
  func channelCatalog() throws -> String {
    try session.perform(packed, inventory: inventory) { _, command, _ in
      try command(["--channel-catalog", "-"])
    }
  }
  mutating func run(recordPoses: Bool = true, peakOnly: Bool = false) throws {
    guard !peakOnly || !recordPoses else { throw NetworkError("Peak-only sweeps cannot save poses.") }
    guard solverRevision == nil || [2, 3, 4, 5].contains(solverRevision ?? 0) else {
      throw NetworkError("Unknown mechanism solver revision.")
    }
    let plan = try recording?.prepare(inventory: inventory)
    if let plan { steps = plan.steps }
    guard packed.count <= BenchArchive.modelLimit, ["projected", "active-set", "mujoco"].contains(backend),
      (1...10000).contains(steps), abs(drive) <= 1, massScale >= 0.05, massScale <= 20
    else { throw NetworkError("Invalid mechanism run settings.") }
    let output = try session.perform(packed, inventory: inventory) { dir, command, results in
      let file = dir.appending(path: "trace.csv")
      let poseFile = dir.appending(path: "poses")
      var args = [
        peakOnly ? "--peak-mechanism" : "--run-mechanism", "-", file.path, executableBackend, String(steps), String(drive),
        String(body), String(massScale), recordPoses ? poseFile.path : "-",
      ]
      if let edits = rangeEdits, !edits.isEmpty {
        guard edits.utf8.count <= 16384 else { throw NetworkError("Too many mechanism edits.") }
        let url = dir.appending(path: "ranges.tsv")
        try edits.write(to: url, atomically: true, encoding: .utf8)
        args.append(url.path)
      }
      let req = dir.appending(path: "recording")
      if let plan {
        try plan.write(to: req)
        args += ["--recording-in", req.path]
      }
      let message = try command(args)
      if let recording,
        try String(contentsOfFile: req.path + ".catalog", encoding: .utf8) != recording.catalog
      {
        throw NetworkError("Recorded actuator bindings differ from the compiled mechanism.")
      }
      if peakOnly { return ("", message, nil as Data?, nil as [Double]?, nil as LogInspection?) }
      let payload = try results?.take(poses: recordPoses, steps: steps) ?? (
        String(contentsOf: file, encoding: .utf8), recordPoses ? Data(contentsOf: poseFile) : nil, nil)
      return (
        payload.0, message, payload.1, payload.2,
        plan != nil && recordPoses ? try LogInspection(request: req) : nil
      )
    }
    sweep = nil
    trace = output.0
    diagnostics = output.1
    poses = output.2
    normalSamples = output.3
    inspection = output.4
    referenceTrace = nil
  }
  mutating func compare() throws {
    guard backend != "mujoco" else {
      throw NetworkError("Select the Numi projected solver to compare it with MuJoCo.")
    }
    var reference = self
    reference.backend = "mujoco"
    try reference.run(recordPoses: false)
    referenceTrace = reference.trace
  }
  @discardableResult func verify() throws -> String? {
    var new = self
    try new.run()
    try Self.match(trace, new.trace)
    if recording != nil {
      guard let inspection, let fresh = new.inspection else {
        throw NetworkError("Missing recorded results.")
      }
      try inspection.verify(fresh)
    }
    guard let poses, let reproduced = new.poses, poses.count == reproduced.count else {
      throw NetworkError("Missing or incomplete mechanism preview frames.")
    }
    if poses != reproduced {
      let matches = poses.withUnsafeBytes { saved in
        reproduced.withUnsafeBytes { fresh in
          stride(from: 0, to: saved.count, by: MemoryLayout<Float>.size).allSatisfy { i in
            let a = saved.loadUnaligned(fromByteOffset: i, as: Float.self)
            let b = fresh.loadUnaligned(fromByteOffset: i, as: Float.self)
            return a.isFinite && b.isFinite && abs(a - b) <= 1e-5 * max(1, abs(b))
          }
        }
      }
      guard matches else { throw NetworkError("Mechanism replay changed preview geometry.") }
    }
    try sweep?.verify(self)
    if let ref = referenceTrace {
      try new.compare()
      try Self.match(ref, new.referenceTrace!)
      return new.referenceTrace
    }
    return nil
  }
  private static func match(_ trace: String, _ reproduced: String) throws {
    if trace.utf8.elementsEqual(reproduced.utf8) { return }
    let a = trace.split(separator: "\n")
    let b = reproduced.split(separator: "\n")
    guard a.count == b.count, a.first == b.first else {
      throw NetworkError("Mechanism replay changed trace shape.")
    }
    for (x, y) in zip(a.dropFirst(), b.dropFirst()) {
      let row = x.split(separator: ",")
      let other = y.split(separator: ",")
      guard row.count == other.count,
        zip(row, other).allSatisfy({ p, q in
          guard let v = Double(p), let w = Double(q), v.isFinite, w.isFinite else { return false }
          return abs(v - w) <= 1e-8 * max(1, abs(w))
        })
      else { throw NetworkError("Mechanism replay diverged from the saved trace.") }
    }
  }
}


struct MechanismSweep: Codable {
  enum Parameter: String, Codable, CaseIterable { case drive, mass }
  struct Trial: Codable { let setting: Double; let peakNormalN: Double }
  var parameter: Parameter
  var trials: [Trial]

  static func run(_ model: MechanismRecord, parameter: Parameter, values: [Double]) throws -> Self {
    guard (2...32).contains(values.count), Set(values).count == values.count,
          values.allSatisfy({ $0.isFinite && (parameter == .drive ? (-1...1).contains($0) : (0.05...20).contains($0)) }),
          parameter != .drive || model.recording == nil
    else { throw NetworkError("Use 2–32 distinct valid settings. Recorded controls can be swept by body mass.") }
    if parameter == .mass && model.body == 0 { throw NetworkError("Choose a moving body for a mass sweep.") }
    // A drive sweep with pristine parameters needs only one read-only
    // model. Mass changes and range edits still use an isolated editable copy.
    if parameter == .drive, model.massScale == 1, model.rangeEdits?.isEmpty != false,
       model.solverRevision == 5, ["projected", "active-set", "mujoco"].contains(model.backend),
       (1...10000).contains(model.steps), model.body >= 0 {
      let result = try model.session.perform(model.packed, inventory: model.inventory) { _, command, _ in
        try command(["--drive-sweep", model.executableBackend, String(model.steps), String(model.body)]
                    + values.map { String($0) })
      }
      let fields = result.split(separator: "\n")
      guard fields.count == values.count else { throw NetworkError("Incomplete drive sweep.") }
      let trials = try zip(values, fields).map { value, field in
        guard let peak = Double(field), peak.isFinite else { throw NetworkError("Invalid sweep force.") }
        return Trial(setting: value, peakNormalN: peak)
      }
      return Self(parameter: parameter, trials: trials)
    }
    return try serial(model, parameter: parameter, values: values, peakOnly: true)
  }

  static func serial(_ model: MechanismRecord, parameter: Parameter, values: [Double], peakOnly: Bool = false) throws -> Self {
    let trials = try values.map { value in
      var trial = model
      if parameter == .drive { trial.drive = value } else { trial.massScale = value }
      try trial.run(recordPoses: false, peakOnly: peakOnly)
      guard let peak = trial.diagnostics.split(whereSeparator: \.isWhitespace)
        .first(where: { $0.hasPrefix("peak_normal_N=") }).flatMap({ Double($0.dropFirst("peak_normal_N=".count)) }), peak.isFinite
      else { throw NetworkError("Missing contact-force result for sweep trial.") }
      return Trial(setting: value, peakNormalN: peak)
    }
    return Self(parameter: parameter, trials: trials)
  }

  func verify(_ model: MechanismRecord) throws {
    let fresh = try Self.run(model, parameter: parameter, values: trials.map(\.setting))
    for (a, b) in zip(trials, fresh.trials) {
      guard a.peakNormalN.isFinite && abs(a.peakNormalN - b.peakNormalN) <= 1e-8 * max(1, abs(b.peakNormalN))
      else { throw NetworkError("Replayed sweep force differs at setting \(a.setting).") }
    }
  }
}

struct LiftMapping: Codable, Equatable {
  var time = "time_s", voltage = "voltage_V", position = "position_m", velocity = "speed_m_s",
    current = "current_A", winding = "winding_C", housing = "case_C"
  var timeScale = 1.0, positionScale = 1.0, velocityScale = 1.0
  func read(_ url: URL, calibration: Bool) throws -> LiftTrial {
    let csv = try StudyCSV(url)
    guard [timeScale, positionScale, velocityScale].allSatisfy({ $0.isFinite && $0 > 0 }) else {
      throw NetworkError("Unit conversion factors must be positive.")
    }
    let fields = [time, voltage] + [position, velocity, current, winding, housing].filter { csv.headers.contains($0) }
    guard Set(fields).count == fields.count else { throw NetworkError("Choose a separate column for each lift signal.") }
    let times = try csv.numericColumn(time), volts = try csv.numericColumn(voltage)
    guard let origin = times.first else { throw NetworkError("Choose a recording with at least two timestamps.") }
    func values(_ key: String) throws -> [Double?] {
      try csv.headers.contains(key) ? csv.readings(in: key, allowBlank: true) : Array(repeating: nil, count: times.count)
    }
    let x = try values(position), v = try values(velocity), a = try values(current)
    let w = try values(winding), c = try values(housing)
    let rows = times.indices.map { i in
      LiftSample(t: (times[i] - origin) * timeScale, volts: volts[i],
                 position: x[i].map { $0 * positionScale }, velocity: v[i].map { $0 * velocityScale },
                 current: a[i], winding: w[i], housing: c[i])
    }
    let source = LiftTrial.Source(file: url.lastPathComponent, sha256: csv.sha256, timeOrigin: origin, mapping: self)
    let trial = LiftTrial(name: url.deletingPathExtension().lastPathComponent, calibration: calibration, samples: rows, source: source)
    try trial.validate()
    return trial
  }
}
struct BenchProject: Codable {
  var version = 1
  var lift: LiftRecord?
  var mechanism: MechanismRecord?
  static func example() -> Self { Self(lift: .example()) }
  mutating func run() throws {
    try check()
    if lift != nil {
      try lift!.run()
    } else {
      guard mechanism!.solverRevision == nil || [2, 3, 4, 5].contains(mechanism!.solverRevision ?? 0)
      else {
        throw NetworkError("Unknown mechanism solver revision.")
      }
      mechanism!.solverRevision = 5
      try mechanism!.run()
    }
  }
  func check() throws {
    guard version == 1 || (version == 2 && lift != nil), (lift == nil) != (mechanism == nil) else {
      throw NetworkError("Unknown or ambiguous engineering workbench document.")
    }
  }
  func verify() throws {
    try check()
    try lift?.verify()
    try mechanism?.verify()
  }
  static func read(_ url: URL) throws -> Self {
    var doc = try BenchArchive.read(url)
    doc.mechanism?.workingDocument = url
    try doc.check()
    if let lift = doc.lift {
      try lift.parameters.validate()
      try lift.currentResponse?.validate()
      try lift.validateTrials()
      if !lift.hasCompletePredictions { doc.lift?.predictions = [] }
    }
    if let m = doc.mechanism, m.recording != nil || m.inspection != nil { _ = try LogAnalysis(m) }
    return doc
  }
  func write(_ url: URL) throws {
    var saved = self
    saved.version = lift?.currentResponse?.stopForecast == nil ? 1 : 2
    try BenchArchive.write(saved, to: url)
  }


  static func command(_ args: [String]) throws -> Bool {
    guard let op = args.first else { return false }
    func url(_ i: Int) -> URL { URL(fileURLWithPath: args[i]) }
    switch op {
    case "--benchmark-workbench": try benchmarkMechanism(args)
    case "--check-workbench-session": try checkMechanismSession(Array(args.dropFirst()))
    case "--sweep-bench":
      guard args.count >= 6, let parameter = MechanismSweep.Parameter(rawValue: args[3]) else {
        throw NetworkError("Supply a workbench input, output, drive or mass and at least two settings.")
      }
      var doc = try read(url(1))
      guard var m = doc.mechanism else { throw NetworkError("Select an imported mechanism.") }
      let values = try args.dropFirst(4).map { text in
        guard let number = Double(text) else { throw NetworkError("Invalid sweep setting.") }
        return number
      }
      m.sweep = try MechanismSweep.run(m, parameter: parameter, values: values)
      doc.mechanism = m
      try doc.write(url(2))
    case "--suggest-controls", "--record-controls":
      guard args.count == 4 || (op == "--record-controls" && args.count == 5) else {
        throw NetworkError(
          "Supply DOCUMENT LOG.csv OUTPUT and optionally a mapping JSON for --record-controls.")
      }
      var doc = try read(url(1))
      guard let m = doc.mechanism else { throw NetworkError("Choose an imported mechanism.") }
      let draft = try RecordingDraft(m, url(2))
      if op == "--suggest-controls" {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(draft.mapping).write(to: url(3), options: .atomic)
      } else {
        let map =
          try args.count == 5
          ? JSONDecoder().decode(LogMapping.self, from: Data(contentsOf: url(4))) : draft.mapping
        doc.mechanism!.recording = draft.record(map)
        try doc.run()
        try doc.write(url(3))
      }
    case "--inspect-errors", "--export-recording", "--render-error":
      guard args.count == (op == "--render-error" ? 4 : 3), let m = try read(url(1)).mechanism
      else {
        throw NetworkError(
          "Supply a mechanism study and an output file. For --render-error also supply the channel ID."
        )
      }
      let a = try LogAnalysis(m)
      if op == "--render-error" {
        guard let j = a.scores.firstIndex(where: { $0.id == args[2] }), let f = a.focus(j) else {
          throw NetworkError("Choose a measured channel.")
        }
        try MainActor.assumeIsolated {
          try MechanismSceneView.exportPNG(m, fraction: 0, focus: f, to: url(3))
        }
      } else if op == "--inspect-errors" {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(a.scores).write(to: url(2), options: .atomic)
      } else {
        try a.csv().write(to: url(2), atomically: true, encoding: .utf8)
      }
    case "--make-lift":
      guard args.count == 2 else { throw NetworkError("--make-lift OUTPUT.numibench") }
      var doc = example()
      try doc.run()
      try doc.write(url(1))
    case "--import-lift-run":
      guard args.count == 5 || args.count == 6, ["fit", "test"].contains(args[3]) else {
        throw NetworkError("--import-lift-run DOCUMENT CSV fit|test OUTPUT [MAPPING.json]")
      }
      var doc = try read(url(1))
      guard var lift = doc.lift else { throw NetworkError("Choose a lift document.") }
      let map =
        try args.count == 6
        ? JSONDecoder().decode(LiftMapping.self, from: Data(contentsOf: url(5))) : LiftMapping()
      if lift.onlyAuthoredSchedules { lift.trials = [] }
      lift.trials.append(try map.read(url(2), calibration: args[3] == "fit"))
      doc.lift = lift
      try doc.run()
      try doc.write(url(4))
    case "--fit-lift", "--fit-lift-current", "--fit-lift-stop-current":
      guard args.count == 3 else { throw NetworkError("\(op) DOCUMENT OUTPUT") }
      var doc = try read(url(1))
      guard doc.lift != nil else { throw NetworkError("Choose a lift document.") }
      if op == "--fit-lift-current" {
        doc.lift!.currentResponse = try LiftCurrentResponse.fit(doc.lift!)
        try doc.lift!.run()
      } else if op == "--fit-lift-stop-current" {
        try doc.lift!.fitStopCurrent()
        try doc.lift!.run()
      } else {
        try doc.lift!.fit()
      }
      try doc.write(url(2))
    case "--make-mechanism":
      guard args.count == 3 else {
        throw NetworkError("--make-mechanism MODEL.xml OUTPUT.numibench")
      }
      var doc = Self(mechanism: try MechanismRecord.load(url(1), workingDocument: url(2)))
      try doc.run()
      try doc.write(url(2))
    case "--run-bench", "--verify-bench", "--export-bench":
      guard args.count == (op == "--verify-bench" ? 2 : 3) else {
        throw NetworkError("Supply a workbench document and the requested output path.")
      }
      var doc = try read(url(1))
      if op == "--verify-bench" {
        try doc.verify()
        print("Workbench replay passed.")
      } else if op == "--run-bench" {
        try doc.run()
        try doc.write(url(2))
      } else {
        try doc.verify()
        try (doc.lift?.csv() ?? doc.mechanism!.trace).write(
          to: url(2), atomically: true, encoding: .utf8)
      }
    case "--render-bench":
      guard args.count == 4, let fraction = Double(args[2]),
        let mechanism = try read(url(1)).mechanism
      else {
        throw NetworkError("--render-bench MECHANISM FRACTION OUTPUT.png")
      }
      try MainActor.assumeIsolated {
        try MechanismSceneView.exportPNG(mechanism, fraction: fraction, to: url(3))
      }
    case "--compare-bench":
      guard args.count == 3 else { throw NetworkError("--compare-bench MECHANISM OUTPUT") }
      var doc = try read(url(1))
      guard doc.mechanism != nil else { throw NetworkError("Choose a mechanism.") }
      if let reproduced = try doc.mechanism!.verify() {
        doc.mechanism!.referenceTrace = reproduced
      } else {
        try doc.mechanism!.compare()
      }
      try doc.write(url(2))
    default: return false
    }
    return true
  }
}
