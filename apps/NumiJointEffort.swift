import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

extension UTType {
  static let numiEffort = UTType(exportedAs: "com.numilab.effort", conformingTo: .json)
}

struct JointEffortRecord: Codable {
  struct Load: Codable {
    let body: String
    let kg: Double
    let offset: [Double]
    func validate() throws {
      guard !body.isEmpty, kg.isFinite, kg >= 0, offset.count == 3, offset.allSatisfy(\.isFinite)
      else {
        throw NetworkError(
          "Enter a body, a nonnegative mass and three finite offsets from the body center of mass in metres."
        )
      }
    }
  }
  struct Plot {
    let time: [Double]
    let signals: [RecordedSignal]
    let observed: [String: StudyCurve]
    let attachment: [Double]?
    let support: [Double]?
    let differences: [String]
  }
  let format: Int
  let projectName: String
  let motionName: String
  let measurementName: String?
  let revision: String?
  let world: Data
  let states: Data
  let measurements: Data?
  let load: Load?
  var result: Data

  static func bounded(_ url: URL, _ limit: Int) throws -> Data {
    guard let count = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, count > 0,
      count <= limit
    else {
      throw NetworkError("File exceeds the supported size or is empty: " + url.lastPathComponent)
    }
    return try Data(contentsOf: url)
  }
  private func temporary<T>(_ body: (URL) throws -> T) throws -> T {
    let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: folder) }
    return try body(folder)
  }
  private static func payloadColumns(_ motion: Data) -> (scheduled: Bool, supported: Bool) {
    let header = motion.prefix { $0 != 10 && $0 != 13 }
    let columns = String(decoding: header, as: UTF8.self).split(separator: ",")
    return (columns.contains("payload_attached"), columns.contains("payload_support_z_N"))
  }
  private var scheduled: Bool {
    format == 4 ? Self.payloadColumns(states).scheduled : format == 2 || format == 3
  }
  private var supported: Bool {
    format == 4 ? Self.payloadColumns(states).supported : format == 3
  }
  private func checkInputs() throws {
    guard (1...4).contains(format), (!scheduled || load != nil), (!supported || scheduled), !world.isEmpty, world.count <= 64 << 20, !states.isEmpty,
      states.count <= 8 << 20,
      (measurements?.count ?? 0) <= 8 << 20, result.count <= 8 << 20
    else { throw NetworkError("Unsupported effort record or table size.") }
    try load?.validate()
  }
  private func compute() throws -> Data {
    try checkInputs()
    guard let resources = numiWindowAppResources() else {
      throw NetworkError("Use the installed Mac app to replay joint effort.")
    }
    return try temporary { dir in
      let pack = dir.appending(path: format == 4 ? "model.urdf" : "model.worldpack")
      let csv = dir.appending(path: "states.csv")
      let dest = dir.appending(path: "effort.csv")
      try world.write(to: pack)
      try states.write(to: csv)
      let log = dir.appending(path: "errors")
      try Data().write(to: log)
      let errors = try FileHandle(forWritingTo: log)
      defer { try? errors.close() }
      let process = Process()
      process.executableURL = resources.deletingLastPathComponent().appending(
        path: "Helpers/metalrobo_numi_window_catalog_compile")
      var args = ["--joint-effort", pack.path, csv.path, dest.path, "--link-side"]
      if let load {
        args += ["--point-load", load.body, String(load.kg)] + load.offset.map { String($0) }
      }
      if scheduled { args.append("--payload-schedule") }
      process.arguments = args
      process.standardError = errors
      try process.run()
      process.waitUntilExit()
      guard process.terminationStatus == 0 else {
        throw NetworkError(String(decoding: try Data(contentsOf: log).suffix(2000), as: UTF8.self))
      }
      return try Self.bounded(dest, 8 << 20)
    }
  }
  func plot(results: Data? = nil) throws -> Plot {
    try checkInputs()
    return try temporary { dir in
      let csv = dir.appending(path: "results.csv")
      try (results ?? result).write(to: csv)
      let table = try StudyCSV(csv)
      var observations = [String: StudyCurve]()
      var signals = [RecordedSignal]()
      var time = [Double]()
      var differences = [String]()
      var measured: StudyCSV?
      if let measurements {
        let source = dir.appending(path: "measured.csv")
        try measurements.write(to: source)
        measured = try StudyCSV(source)
      }
      for name in table.headers where name != "time_s" {
        let torque = name.hasPrefix("torque_Nm.")
        guard torque || name.hasPrefix("force_N.") else {
          throw NetworkError("Unknown effort unit in " + name)
        }
        let joint = String(name.dropFirst(torque ? "torque_Nm.".count : "force_N.".count))
        let curve = try table.curve(time: "time_s", signal: name)
        time = curve.time
        signals.append(
          .init(
            signal: .init(id: name, label: joint, unit: torque ? "N·m" : "N"), values: curve.value))
        let sensor = (torque ? "measured_Nm." : "measured_N.") + joint
        if let measured, measured.headers.contains(sensor) {
          let observed = try measured.curve(time: "time_s", signal: sensor)
          let delta = try curve.difference(from: observed)
          differences.append(
            joint + " " + delta.rms.formatted(.number.precision(.fractionLength(2)))
              + (torque ? " N·m" : " N"))
          observations[name] = observed
        }
      }
      guard !signals.isEmpty, measured == nil || !observations.isEmpty else {
        throw NetworkError(
          "The sensor CSV needs time_s and at least one measured_Nm.<joint> or measured_N.<joint> column matching the model."
        )
      }
      var attachment: [Double]?
      var support: [Double]?
      if scheduled {
        let motion = dir.appending(path: "states.csv")
        try states.write(to: motion)
        let inputs = try StudyCSV(motion)
        let schedule = try inputs.curve(time: "time_s", signal: "payload_attached")
        guard schedule.time == time, schedule.value.allSatisfy({ $0 == 0 || $0 == 1 }) else {
          throw NetworkError("Payload attachment must specify 0 or 1 at every effort sample.")
        }
        attachment = schedule.value
        if supported {
          let force = try inputs.curve(time: "time_s", signal: "payload_support_z_N")
          guard zip(force.value, schedule.value).allSatisfy({ $0 >= 0 && ($1 == 1 || $0 == 0) }) else {
            throw NetworkError("Upward support must be nonnegative and zero for detached samples.")
          }
          support = force.value
        }
      }
      return Plot(time: time, signals: signals, observed: observations, attachment: attachment, support: support,
                  differences: differences)
    }
  }
  func verify() throws {
    let saved = try plot()
    let fresh = try plot(results: compute())
    guard saved.time == fresh.time, saved.signals.count == fresh.signals.count else {
      throw NetworkError("The replay channels or timestamps differ.")
    }
    for (a, b) in zip(saved.signals, fresh.signals) {
      guard a.signal == b.signal, a.values.count == b.values.count,
        zip(a.values, b.values).allSatisfy({ abs($0 - $1) <= 1e-9 * (1 + abs($0)) })
      else {
        throw NetworkError("Joint effort replay differs on " + a.signal.label)
      }
    }
  }
  static func read(_ url: URL) throws -> Self {
    let record = try JSONDecoder().decode(Self.self, from: bounded(url, 128 << 20))
    try record.checkInputs()
    return record
  }
  static func create(project: URL, states: URL, observed: URL?, load: Load?, at output: URL) throws
    -> Self
  {
    let pack: URL
    if project.pathExtension.lowercased() == "numiproject" {
      let candidates = ["tabletop.worldpack", "robot.worldpack"].map { project.appending(path: $0) }
        .filter { FileManager.default.fileExists(atPath: $0.path) }
      guard candidates.count == 1 else {
        throw NetworkError("Choose a project containing one cooked arm.")
      }
      pack = candidates[0]
    } else {
      pack = project
    }
    guard output.pathExtension.lowercased() == "numieffort",
      ![pack, states, observed].compactMap({ $0?.resolvingSymlinksInPath() }).contains(
        output.resolvingSymlinksInPath())
    else { throw NetworkError("Choose a separate .numieffort output.") }
    let motion = try bounded(states, 8 << 20)
    let (scheduled, supported) = payloadColumns(motion)
    if supported && !scheduled { throw NetworkError("Include payload_attached with the support force.") }
    if scheduled && load == nil { throw NetworkError("Specify a point payload for the attachment schedule.") }
    var record = Self(
      format: pack.pathExtension.lowercased() == "urdf" ? 4 : (supported ? 3 : (scheduled ? 2 : 1)), projectName: project.lastPathComponent, motionName: states.lastPathComponent,
      measurementName: observed?.lastPathComponent,
      revision: Bundle.main.object(forInfoDictionaryKey: "NumiSourceRevision") as? String,
      world: try bounded(pack, 64 << 20),
      states: motion,
      measurements: try observed.map { try bounded($0, 8 << 20) }, load: load, result: Data())
    record.result = try record.compute()
    _ = try record.plot()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let data = try encoder.encode(record)
    guard data.count <= 128 << 20 else { throw NetworkError("Effort record exceeds 128 MiB.") }
    try data.write(to: output, options: .atomic)
    return record
  }
  static func command(_ args: [String]) throws -> Bool {
    if args.first == "--export-results" {
      guard args.count == 3 else { throw NetworkError("--export-results DOCUMENT OUTPUT.csv") }
      let input = URL(fileURLWithPath: args[1]), output = URL(fileURLWithPath: args[2])
      switch input.pathExtension.lowercased() {
      case "numieffort": try NumiResultsCSV.export(read(input), to: output)
      case "numistudy": try NumiResultsCSV.export(DesignStudy.read(input), to: output)
      default: throw NetworkError("Choose a saved design study or joint effort comparison.")
      }
      return true
    }
    if args.first == "--verify-effort" {
      guard args.count == 2 else { throw NetworkError("--verify-effort FILE.numieffort") }
      try read(URL(fileURLWithPath: args[1])).verify()
      print("Joint effort replay passed.")
      return true
    }
    guard args.first == "--save-effort" else { return false }
    guard args.count >= 4 else {
      throw NetworkError(
        "--save-effort PROJECT STATES.csv OUT.numieffort [--measurements CSV] [--point-load BODY KG X Y Z]"
      )
    }
    var i = 4
    var measured: URL?
    var load: Load?
    while i < args.count {
      if args[i] == "--measurements", measured == nil, i + 1 < args.count {
        measured = URL(fileURLWithPath: args[i + 1])
        i += 2
      } else if args[i] == "--point-load", load == nil, i + 5 < args.count,
        let kg = Double(args[i + 2])
      {
        let offset = args[i + 3...i + 5].compactMap(Double.init)
        load = Load(body: args[i + 1], kg: kg, offset: offset)
        try load?.validate()
        i += 6
      } else {
        throw NetworkError("Invalid effort option: " + args[i])
      }
    }
    _ = try create(
      project: URL(fileURLWithPath: args[1]), states: URL(fileURLWithPath: args[2]),
      observed: measured, load: load, at: URL(fileURLWithPath: args[3]))
    return true
  }
}

@MainActor final class EffortWindow: NSObject, NSWindowDelegate {
  let window: NSWindow
  let record: JointEffortRecord
  let plot: JointEffortRecord.Plot
  var onClose: (() -> Void)?
  init(_ record: JointEffortRecord, name: String) throws {
    self.record = record
    self.plot = try record.plot()
    window = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 790, height: 620),
      styleMask: [.titled, .closable, .resizable, .miniaturizable], backing: .buffered, defer: false
    )
    super.init()
    window.isReleasedWhenClosed = false
    window.delegate = self
    window.title = name
    window.contentView = NSHostingView(rootView: EffortResults(record: record, plot: plot))
    window.center()
  }
  func present() { window.makeKeyAndOrderFront(nil) }
  func windowWillClose(_ notification: Notification) { onClose?() }
}
private struct EffortResults: View {
  let record: JointEffortRecord
  let plot: JointEffortRecord.Plot
  @State private var index = 0
  @State private var status = ""
  @State private var busy = false
  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        Text("Link-side joint effort").font(.title2.bold())
        Spacer()
        Button("Export CSV…") {
          guard let url = NumiResultsCSV.choose("Joint effort results") else { return }
          busy = true
          Task {
            do {
              try await Task.detached { try NumiResultsCSV.export(record, to: url) }.value
              status = "Exported " + url.lastPathComponent
            } catch { status = error.localizedDescription }
            busy = false
          }
        }.disabled(busy)
        Button("Replay from model") {
          busy = true
          Task {
            do {
              try await Task.detached { try record.verify() }.value
              status = "All effort channels reproduced."
            } catch { status = error.localizedDescription }
            busy = false
          }
        }.disabled(busy)
      }
      Text(record.projectName + " · " + record.motionName)
      if let load = record.load {
        let xyz = load.offset.map { $0.formatted() }.joined(separator: ", ")
        Text("Point payload · \(load.kg.formatted()) kg on \(load.body) · COM offset \(xyz) m")
      }
      if let states = plot.attachment, states.indices.contains(index) {
        Text(states[index] == 1 ? "Payload attached at this sample" : "Payload detached at this sample")
      }
      if let support = plot.support, support.indices.contains(index) {
        Text("Upward support at this sample · \(support[index].formatted(.number.precision(.fractionLength(2)))) N")
      }
      if let measured = record.measurementName {
        Text("Sensor readings · " + measured).foregroundStyle(.secondary)
      }
      SynchronizedPlots(
        time: plot.time, signals: plot.signals, sample: $index, observations: plot.observed)
      if !plot.differences.isEmpty {
        Text("RMS error · " + plot.differences.joined(separator: " · ")).font(.caption)
          .textSelection(.enabled)
      }
      if !status.isEmpty { Text(status).textSelection(.enabled) }
    }.padding(18).frame(minWidth: 560, minHeight: 420)
  }
}

struct EffortImport {
  let project: URL
  let states: URL
  let measured: URL?
  let load: JointEffortRecord.Load?
  let output: URL

  func save() throws -> JointEffortRecord {
    try JointEffortRecord.create(
      project: project, states: states, observed: measured, load: load, at: output)
  }

  @MainActor static func choose() throws -> Self? {
    func pick(_ title: String, _ message: String, _ types: [UTType]) -> URL? {
      let panel = NSOpenPanel()
      panel.title = title
      panel.message = message
      panel.allowedContentTypes = types
      return panel.runModal() == .OK ? panel.url : nil
    }
    guard
      let project = pick(
        "Choose an arm model", "Select a fixed-base URDF, robot project or worldpack. URDF effort uses the joint and inertial data.",
        ["urdf", "numiproject", "worldpack"].compactMap { UTType(filenameExtension: $0) }),
      let states = pick(
        "Choose joint states",
        "Include time_s and q.<joint>. For motion, also include v.<joint> and a.<joint> for every moving joint.",
        [.commaSeparatedText])
    else { return nil }
    let options = NSAlert()
    options.messageText = "Compare joint effort"
    options.informativeText = "Add sensor readings or a point payload. A payload_attached column in the motion CSV selects the samples that carry the payload."
    let sensors = NSButton(
      checkboxWithTitle: "Include measured joint effort from CSV", target: nil, action: nil)
    let body = NSTextField()
    let mass = NSTextField()
    let offset = NSTextField(string: "0 0 0")
    body.placeholderString = "Body name (optional)"
    mass.placeholderString = "Kilograms"
    let fields = NSGridView(views: [
      [sensors, NSGridCell.emptyContentView], [NSTextField(labelWithString: "Payload body"), body],
      [NSTextField(labelWithString: "Mass (kg)"), mass],
      [NSTextField(labelWithString: "Offset from body COM (x y z, m)"), offset],
    ])
    fields.mergeCells(
      inHorizontalRange: NSRange(location: 0, length: 2),
      verticalRange: NSRange(location: 0, length: 1))
    fields.frame.size = NSSize(width: 410, height: 112)
    options.accessoryView = fields
    options.addButton(withTitle: "Continue")
    options.addButton(withTitle: "Cancel")
    var payload: JointEffortRecord.Load?
    while true {
      guard options.runModal() == .alertFirstButtonReturn else { return nil }
      if body.stringValue.isEmpty && mass.stringValue.isEmpty { break }
      if let kg = Double(mass.stringValue) {
        let pieces = offset.stringValue.split(whereSeparator: { $0.isWhitespace || $0 == "," })
        let xyz = pieces.compactMap { Double($0) }
        let load = JointEffortRecord.Load(body: body.stringValue, kg: kg, offset: xyz)
        if pieces.count == 3, (try? load.validate()) != nil {
          payload = load
          break
        }
      }
      options.informativeText =
        "Enter a body name, nonnegative mass and three finite offset coordinates."
    }
    var measured: URL?
    if sensors.state == .on {
      guard
        let csv = pick(
          "Choose sensor readings",
          "Include time_s and measured_Nm.<joint> for torque or measured_N.<joint> for force.",
          [.commaSeparatedText])
      else { return nil }
      measured = csv
    }
    let save = NSSavePanel()
    save.title = "Save joint effort comparison"
    save.allowedContentTypes = [.numiEffort]
    save.nameFieldStringValue = states.deletingPathExtension().lastPathComponent + ".numieffort"
    guard save.runModal() == .OK, let output = save.url else { return nil }
    return Self(project: project, states: states, measured: measured, load: payload, output: output)
  }
}
