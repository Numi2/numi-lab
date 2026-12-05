import CryptoKit
import Foundation

struct LogUnit {
  let name, dimension: String
  let scale: Double
  static let all = [
    Self("s", "time"), Self("ms", "time", 0.001), Self("us", "time", 0.000001),
    Self("rad", "angle"), Self("deg", "angle", .pi / 180), Self("m", "length"),
    Self("cm", "length", 0.01), Self("mm", "length", 0.001), Self("in", "length", 0.0254),
    Self("rad/s", "angular speed"), Self("deg/s", "angular speed", .pi / 180),
    Self("rpm", "angular speed", 2 * .pi / 60),
    Self("m/s", "speed"), Self("cm/s", "speed", 0.01), Self("mm/s", "speed", 0.001),
    Self("N", "force"), Self("kN", "force", 1000), Self("mN", "force", 0.001),
    Self("lbf", "force", 4.4482216152605),
    Self("Nm", "torque"), Self("Nmm", "torque", 0.001), Self("A", "current"),
    Self("mA", "current", 0.001),
    Self("V", "voltage"), Self("mV", "voltage", 0.001), Self("1", "ratio"),
    Self("%", "ratio", 0.01), Self("native", "native"),
  ]
  init(_ name: String, _ dimension: String, _ scale: Double = 1) {
    self.name = name
    self.dimension = dimension
    self.scale = scale
  }
  static func named(_ s: String) -> Self? {
    let aliases = [
      "°": "deg", "°/s": "deg/s", "μs": "us", "µs": "us", "N·m": "Nm", "N*m": "Nm", "N·mm": "Nmm",
      "N*mm": "Nmm", "sec": "s", "degrees": "deg", "radians": "rad",
    ]
    let name = aliases[s] ?? s
    return all.first { $0.name == name }
  }
  static func factor(_ from: String, _ to: String) throws -> Double {
    guard let a = named(from), let b = named(to), a.dimension == b.dimension else {
      throw NetworkError("Cannot convert \(from) to \(to). Choose compatible units.")
    }
    return a.scale / b.scale
  }
}
struct LogTarget: Identifiable {
  let id, name, alias, unit: String
  let joint: Int?, body: Int?
  var isInput: Bool {
    id.hasPrefix("ctrl.") || id.hasPrefix("applied.") || id.hasPrefix("servo.")
      || id.hasPrefix("refvel.")
  }
}
struct MechanismChannels {
  let targets: [LogTarget]
  let geomNames: [String], geomBodies: [Int], parents: [Int], bodyNames: [String]
  let joints: [(id: Int, body: Int, name: String)]
  let dt: Double
  func geom(_ i: Int) -> String { geomNames.indices.contains(i) ? geomNames[i] : "Geom \(i)" }
  func jointNames(for geom: Int) -> String {
    guard geomBodies.indices.contains(geom) else { return "" }
    var body = geomBodies[geom]
    while body > 0 && parents.indices.contains(body) {
      let names = joints.filter { $0.body == body }.map(\.name)
      if !names.isEmpty { return names.joined(separator: ", ") }
      let parent = parents[body]
      guard parent < body else { break }
      body = parent
    }
    return "world"
  }
  func target(_ key: String) -> LogTarget? {
    if let t = targets.first(where: { $0.id == key }) { return t }
    let c = key.split(separator: ".")
    guard c.count == 3, c[0] == "pair", let a = Int(c[1]), let b = Int(c[2]), a >= 0, b > a,
      geomNames.indices.contains(b)
    else { return nil }
    return .init(
      id: key, name: "\(geom(a)) ↔ \(geom(b)) normal", alias: "normal.\(geom(a)).\(geom(b))",
      unit: "N", joint: nil, body: nil)
  }
  init(inventory: String, catalog: String) throws {
    let lines = inventory.split(whereSeparator: \.isNewline).map {
      $0.components(separatedBy: "\t")
    }
    guard let model = lines.first, model.count >= 5, let dt = Double(model[4]), dt.isFinite, dt > 0
    else { throw NetworkError("Invalid model timestep.") }
    self.dt = dt
    var result = [LogTarget]()
    var names = [String]()
    var bodies = [Int]()
    var parent = [Int]()
    var bn = [String]()
    var js = [(id: Int, body: Int, name: String)]()
    let ctrl = catalog.split(whereSeparator: \.isNewline).map { $0.components(separatedBy: "\t") }
    var q = 0
    var v = 0
    for row in lines.dropFirst() {
      guard row.count >= 4, let i = Int(row[1]) else {
        throw NetworkError("Invalid compiled model inventory.")
      }
      let name = row[2].isEmpty ? "\(row[0]) \(i)" : row[2]
      switch row[0] {
      case "body":
        guard i == parent.count, let p = Int(row[3]) else {
          throw NetworkError("Invalid body inventory.")
        }
        parent.append(p)
        bn.append(name)
      case "geom":
        guard i == names.count, let b = Int(row[3]) else {
          throw NetworkError("Invalid geometry inventory.")
        }
        names.append(name)
        bodies.append(b)
      case "joint":
        guard row.count > 4, let body = Int(row[3]), let kind = Int(row[4]), (0...3).contains(kind)
        else { throw NetworkError("Invalid joint inventory.") }
        js.append((i, body, name))
        let positions =
          kind == 0
          ? ["x", "y", "z", "qw", "qx", "qy", "qz"] : kind == 1 ? ["qw", "qx", "qy", "qz"] : [""]
        let velocities =
          kind == 0 ? ["x", "y", "z", "wx", "wy", "wz"] : kind == 1 ? ["wx", "wy", "wz"] : [""]
        for (j, component) in positions.enumerated() {
          let label = name + (component.isEmpty ? "" : "." + component)
          let unit = (kind == 0 && j >= 3) || kind == 1 ? "1" : kind == 0 || kind == 2 ? "m" : "rad"
          result.append(
            .init(
              id: "q.\(q+j)", name: label + " position", alias: "q." + label, unit: unit, joint: i,
              body: body))
        }
        for (j, component) in velocities.enumerated() {
          let label = name + (component.isEmpty ? "" : "." + component)
          let linear = kind == 2 || (kind == 0 && j < 3)
          result.append(
            .init(
              id: "v.\(v+j)", name: label + " velocity", alias: "v." + label,
              unit: linear ? "m/s" : "rad/s", joint: i, body: body))
          result.append(
            .init(
              id: "applied.\(v+j)", name: label + (linear ? " applied force" : " applied torque"),
              alias: "applied." + label, unit: linear ? "N" : "Nm", joint: i, body: body))
          result.append(
            .init(
              id: "effort.\(v+j)", name: label + " actuator effort", alias: "effort." + label,
              unit: linear ? "N" : "Nm", joint: i, body: body))
        }
        q += positions.count
        v += velocities.count
      case "actuator":
        guard ctrl.indices.contains(i),
          ctrl[i].count == 3 || (ctrl[i].count == 4 && ctrl[i][3] == "raw-only"),
          Int(ctrl[i][0]) == i,
          let j = Int(ctrl[i][1])
        else { throw NetworkError("Actuator catalog no longer matches the model.") }
        result.append(
          .init(
            id: "ctrl.\(i)", name: name + " command", alias: "ctrl." + name, unit: ctrl[i][2],
            joint: j >= 0 ? j : nil, body: js.first { $0.id == j }?.body))
        let unit = ctrl[i][2]
        if ctrl[i].count == 3 && j >= 0 && (unit == "rad" || unit == "m") {
          let b = js.first { $0.id == j }?.body
          result.append(
            .init(
              id: "servo.\(i)", name: name + " gravity-compensated target", alias: "servo." + name,
              unit: unit, joint: j, body: b))
          result.append(
            .init(
              id: "refvel.\(i)", name: name + " target velocity", alias: "refvel." + name,
              unit: unit + "/s", joint: j, body: b))
        }
      default: break
      }
    }
    guard q == Int(model[1]), v == Int(model[2]), ctrl.count == Int(model[3]) else {
      throw NetworkError("Model coordinates do not match the inventory.")
    }
    result.append(
      .init(
        id: "normal", name: "Total contact normal force", alias: "contact_normal", unit: "N",
        joint: nil, body: nil))
    targets = result
    geomNames = names
    geomBodies = bodies
    parents = parent
    bodyNames = bn
    joints = js
  }
}
struct LogBinding: Codable, Equatable {
  var column: String
  var target = "", unit = "", modelUnit = ""
}
struct LogMapping: Codable, Equatable {
  var time: String, timeUnit: String, interpolation: String
  var channels: [LogBinding]
  static func splitHeader(_ raw: String) -> (String, String) {
    let s = raw.trimmingCharacters(in: .whitespaces)
    for (open, close) in [("[", "]"), ("(", ")")] where s.hasSuffix(close) {
      if let i = s.lastIndex(of: Character(open)) {
        return (
          String(s[..<i]).trimmingCharacters(in: .whitespaces),
          String(s[s.index(after: i)..<s.index(before: s.endIndex)]).trimmingCharacters(
            in: .whitespaces)
        )
      }
    }
    for u in LogUnit.all.sorted(by: { $0.name.count > $1.name.count })
    where s.hasSuffix("_" + u.name) {
      return (String(s.dropLast(u.name.count + 1)), u.name)
    }
    return (s, "")
  }
  static func suggested(headers: [String], model: MechanismChannels) -> Self {
    let time =
      headers.first { ["time", "timestamp", "t"].contains(splitHeader($0).0.lowercased()) } ?? ""
    let tu = LogUnit.named(splitHeader(time).1)?.name ?? ""
    return .init(
      time: time, timeUnit: tu, interpolation: "hold",
      channels: headers.map { column in
        let (base, rawUnit) = splitHeader(column)
        let foundUnit = LogUnit.named(rawUnit)?.name
        func key(_ s: String) -> String {
          s.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted).filter {
            !$0.isEmpty
          }.joined(separator: ".")
        }
        let k = key(base)
        var candidates = model.targets.filter { t in
          var names = [t.alias, t.id, t.name]
          let parts = t.alias.split(separator: ".", maxSplits: 1)
          if parts.count == 2 {
            let joint = String(parts[1])
            switch parts[0] {
            case "ctrl":
              names += [
                "cmd." + joint, joint + ".cmd", "command." + joint, joint + ".command", joint,
              ]
            case "q": names += ["position." + joint, joint + ".position", joint]
            case "v": names += ["velocity." + joint, joint + ".velocity", joint]
            case "applied":
              names += [
                "input." + joint + ".effort", "applied." + joint + ".effort", joint + ".applied",
              ]
            case "effort":
              names += [
                "effort." + joint, joint + ".effort", "torque." + joint, joint + ".torque", joint,
              ]
            default: break
            }
          }
          if let u = foundUnit, t.unit != "native",
            LogUnit.named(u)?.dimension != LogUnit.named(t.unit)?.dimension
          {
            return false
          }
          return names.contains { key($0) == k }
        }
        if candidates.isEmpty, base.lowercased().hasPrefix("normal.") {
          let pair = String(base.dropFirst(7))
          for (i, a) in model.geomNames.enumerated()
          where pair.lowercased().hasPrefix(a.lowercased() + ".") {
            let b = String(pair.dropFirst(a.count + 1))
            for j in model.geomNames.indices
            where j != i && model.geomNames[j].caseInsensitiveCompare(b) == .orderedSame {
              if let t = model.target("pair.\(min(i,j)).\(max(i,j))") { candidates.append(t) }
            }
          }
        }
        let t = candidates.count == 1 ? candidates[0] : nil
        return LogBinding(
          column: column, target: t?.id ?? "", unit: foundUnit ?? "", modelUnit: t?.unit ?? "")
      })
  }
}
struct ControlRecording: Codable {
  let name: String, csv: Data, sha256: String, catalog: String
  var mapping: LogMapping
  init(name: String, csv: Data, catalog: String, mapping: LogMapping) {
    self.name = name
    self.csv = csv
    self.catalog = catalog
    self.mapping = mapping
    sha256 = Self.digest(csv)
  }
  static func digest(_ bytes: Data) -> String {
    SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
  }
  func prepare(inventory: String) throws -> PreparedRecording {
    guard Self.digest(csv) == sha256 else {
      throw NetworkError("The embedded log checksum changed.")
    }
    return try PreparedRecording(
      table: StudyCSV(data: csv), model: MechanismChannels(inventory: inventory, catalog: catalog),
      mapping: mapping)
  }
}
struct PreparedRecording {
  let times: [Double], origin: Double, values: [[Double]], bindings: [LogBinding],
    targets: [LogTarget], units: [String], steps: Int, linear: Bool
  init(table: StudyCSV, model: MechanismChannels, mapping: LogMapping) throws {
    let factor = try LogUnit.factor(mapping.timeUnit, "s")
    let t = try table.numericColumn(mapping.time)
    guard let first = t.first, t.count >= 2, zip(t, t.dropFirst()).allSatisfy({ $0 < $1 }) else {
      throw NetworkError("Use two or more strictly increasing timestamps.")
    }
    origin = first * factor
    times = t.map { ($0 - first) * factor }
    let count = times.last! / model.dt
    let ticks = ceil(count - 8 * Double.ulpOfOne * max(1, count))
    guard origin.isFinite, ticks.isFinite, ticks <= 10000,
      zip(times, times.dropFirst()).allSatisfy({ $0 < $1 })
    else {
      throw NetworkError("The log must span at most 10,000 model steps with distinct timestamps.")
    }
    steps = max(1, Int(ticks))
    guard ["hold", "linear"].contains(mapping.interpolation) else {
      throw NetworkError("Unknown command interpolation.")
    }
    linear = mapping.interpolation == "linear"
    bindings = mapping.channels.filter { !$0.target.isEmpty }
    guard mapping.channels.count <= 128, !bindings.isEmpty, bindings.count <= 127,
      Set(bindings.map(\.target)).count == bindings.count,
      Set(bindings.map(\.column)).count == bindings.count,
      !bindings.contains(where: { $0.column == mapping.time })
    else {
      throw NetworkError("Map at least one signal and use each log column and model channel once.")
    }
    let selected = Set(bindings.map(\.target))
    for id in selected where id.hasPrefix("refvel.") || id.hasPrefix("servo.") {
      let suffix = String(id.split(separator: ".").last ?? "")
      guard selected.contains("servo." + suffix), !selected.contains("ctrl." + suffix) else {
        throw NetworkError(
          "Pair target velocity with its compensated servo, and map only one position command per actuator."
        )
      }
    }
    var ts = [LogTarget]()
    var vs = [[Double]]()
    var us = [String]()
    for b in bindings {
      guard let target = model.target(b.target) else {
        throw NetworkError("Missing model channel for " + b.column)
      }
      let unit = target.unit == "native" ? b.modelUnit : target.unit
      guard target.unit == "native" || b.modelUnit.isEmpty || b.modelUnit == target.unit else {
        throw NetworkError("The model unit of " + target.name + " is " + target.unit)
      }
      let scale = try LogUnit.factor(b.unit, unit)
      let y = try table.numericColumn(b.column).map { $0 * scale }
      guard y.allSatisfy(\.isFinite) else {
        throw NetworkError("Unit conversion overflow for " + b.column)
      }
      ts.append(target)
      vs.append(y)
      us.append(unit)
    }
    targets = ts
    values = vs
    units = us
  }
  func write(to url: URL) throws {
    let kinds = [
      "ctrl": 0, "q": 1, "v": 2, "effort": 3, "normal": 4, "pair": 5, "applied": 6, "servo": 7,
      "refvel": 8,
    ]
    var output = "NREC1 \(times.count) \(targets.count) \(linear ? 1:0)\n"
    for t in targets {
      let c = t.id.components(separatedBy: ".")
      output += "\(kinds[c[0]]!) \(c.count>1 ? c[1]:"0") \(c.count>2 ? c[2]:"0")\n"
    }
    for (i, t) in times.enumerated() {
      output += String(t)
      for col in values { output += " " + String(col[i]) }
      output += "\n"
    }
    try output.write(to: url, atomically: false, encoding: .utf8)
  }
}

struct LogPeak: Codable, Equatable {
  let row, step, clipped, a, b: Int
  let normal, x, y, z: Double
  init(_ line: Substring) throws {
    let fields = line.split(separator: " ")
    guard fields.count == 9, let row = Int(fields[0]), let step = Int(fields[1]),
      let clipped = Int(fields[2]),
      let a = Int(fields[3]), let b = Int(fields[4]), let f = Double(fields[5]),
      let x = Double(fields[6]), let y = Double(fields[7]), let z = Double(fields[8])
    else { throw NetworkError("Invalid recorded peak.") }
    self.row = row
    self.step = step
    self.clipped = clipped
    self.a = a
    self.b = b
    normal = f
    self.x = x
    self.y = y
    self.z = z
  }
}
struct LogInspection: Codable {
  let samples, poses: Data
  let peaks: [LogPeak]
  init(request: URL) throws {
    samples = try Data(contentsOf: URL(fileURLWithPath: request.path + ".samples"))
    poses = try Data(contentsOf: URL(fileURLWithPath: request.path + ".poses"))
    peaks = try String(contentsOfFile: request.path + ".peaks", encoding: .utf8).split(
      whereSeparator: \.isNewline
    ).map(LogPeak.init)
  }
  func verify(_ other: Self) throws {
    func close(_ x: Double, _ y: Double, _ tolerance: Double) -> Bool {
      abs(x - y) <= tolerance * max(1, abs(y))
    }
    func matches(_ x: Data, _ y: Data, width: Int) -> Bool {
      guard x.count == y.count, x.count.isMultiple(of: width) else { return false }
      if x == y { return true }
      return x.withUnsafeBytes { a in
        y.withUnsafeBytes { b in
          stride(from: 0, to: x.count, by: width).allSatisfy { i in
            if width == 4 {
              return close(
                Double(a.loadUnaligned(fromByteOffset: i, as: Float.self)),
                Double(b.loadUnaligned(fromByteOffset: i, as: Float.self)), 1e-5)
            }
            return close(
              a.loadUnaligned(fromByteOffset: i, as: Double.self),
              b.loadUnaligned(fromByteOffset: i, as: Double.self), 1e-8)
          }
        }
      }
    }
    guard peaks.count == other.peaks.count,
      zip(peaks, other.peaks).allSatisfy({ a, b in
        a.row == b.row && a.step == b.step && a.clipped == b.clipped && a.a == b.a && a.b == b.b
          && zip([a.normal, a.x, a.y, a.z], [b.normal, b.x, b.y, b.z]).allSatisfy {
            close($0, $1, 1e-8)
          }
      }), matches(samples, other.samples, width: 8), matches(poses, other.poses, width: 4)
    else { throw NetworkError("Replay changed a recorded sample, peak, or contact.") }
  }
}
struct LogFocus {
  let pose: Data, geoms: Set<Int>, contact: LogPeak
}
struct ChannelScore: Codable, Identifiable {
  let id, column, name, unit: String
  let samples, clippedSteps: Int
  let rms, peak: Double?
  let row, step: Int?
  let logTime, modelTime, logged, simulated: Double?
  let joint, contact: String?
  let geomIDs: [Int]
  let contactNormal: Double?
  let contactPoint: [Double]?
  var worstInGroup: String?
  fileprivate var errorGroup: String {
    switch id.split(separator: ".").first {
    case "q": return "Position tracking (" + unit + ")"
    case "v": return "Velocity tracking (" + unit + ")"
    case "effort": return "Actuator effort (" + unit + ")"
    default: return "Contact normal force (" + unit + ")"
    }
  }
}
struct LogAnalysis {
  let data: PreparedRecording, inspection: LogInspection, model: MechanismChannels
  let scores: [ChannelScore], predictions: [[Double]], modelTimes: [Double], plotRows: [[Int]]
  init(_ m: MechanismRecord) throws {
    guard let rec = m.recording, let ins = m.inspection else {
      throw NetworkError("Attach and run a recording first.")
    }
    let plan = try rec.prepare(inventory: m.inventory)
    let model = try MechanismChannels(inventory: m.inventory, catalog: rec.catalog)
    let n = plan.times.count
    let k = plan.targets.count
    let strideBytes = (1 + model.geomNames.count * 7) * 4
    let measurementCount = plan.targets.filter { !$0.isInput }.count
    guard ins.samples.count == n * (k + 1) * 8, ins.peaks.count == k,
      ins.poses.count == strideBytes * measurementCount, plan.steps == m.steps
    else { throw NetworkError("Recorded sample or pose count changed.") }
    let flat = ins.samples.withUnsafeBytes { raw in
      (0..<(n * (k + 1))).map { raw.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self) }
    }
    guard flat.allSatisfy(\.isFinite) else { throw NetworkError("Nonfinite recorded state.") }
    let mt = (0..<n).map { flat[$0 * (k + 1)] }
    var scores = [ChannelScore]()
    var predictions = [[Double]]()
    for j in 0..<k {
      let target = plan.targets[j]
      let p = ins.peaks[j]
      let ys = (0..<n).map { flat[$0 * (k + 1) + j + 1] }
      let isCommand = target.isInput
      guard (0...plan.steps).contains(p.clipped), [p.normal, p.x, p.y, p.z].allSatisfy(\.isFinite),
        p.a == -1 && p.b == -1
          || model.geomNames.indices.contains(p.a) && model.geomNames.indices.contains(p.b)
      else { throw NetworkError("Invalid recorded contact.") }
      var peak = -1.0
      var best = 0
      var norm = 0.0
      for i in 0..<n {
        let e = abs(ys[i] - plan.values[j][i])
        if e > peak {
          peak = e
          best = i
        }
        norm = hypot(norm, e / sqrt(Double(n)))
      }
      guard
        isCommand
          ? p.row == -1 : p.row == best && p.step == Int((plan.times[best] / model.dt).rounded())
      else { throw NetworkError("Peak does not match the measured samples.") }
      let ids = p.a >= 0 ? [p.a, p.b] : []
      let pair =
        target.id.hasPrefix("pair.")
        ? target.id.split(separator: ".").dropFirst().compactMap { Int($0) } : []
      let joint =
        target.joint.flatMap { id in model.joints.first { $0.id == id }?.name }
        ?? Array(Set((ids.isEmpty ? pair : ids).map { model.jointNames(for: $0) })).sorted().joined(
          separator: " / ")
      scores.append(
        .init(
          id: target.id, column: plan.bindings[j].column, name: target.name, unit: plan.units[j],
          samples: n, clippedSteps: p.clipped, rms: isCommand ? nil : norm,
          peak: isCommand ? nil : peak, row: isCommand ? nil : best, step: isCommand ? nil : p.step,
          logTime: isCommand ? nil : plan.origin + plan.times[best],
          modelTime: isCommand ? nil : mt[best], logged: isCommand ? nil : plan.values[j][best],
          simulated: isCommand ? nil : ys[best], joint: joint.isEmpty ? nil : joint,
          contact: ids.isEmpty ? nil : ids.map { model.geom($0) }.joined(separator: " ↔ "),
          geomIDs: ids, contactNormal: ids.isEmpty ? nil : p.normal,
          contactPoint: ids.isEmpty ? nil : [p.x, p.y, p.z]))
      predictions.append(ys)
    }
    // Compare like physical quantities; resolve equal magnitudes at the earliest observation.
    var leaders = [String: Int]()
    for i in scores.indices {
      let candidate = scores[i]
      guard let peak = candidate.peak else { continue }
      let group = candidate.errorGroup
      if let current = leaders[group], let previous = scores[current].peak {
        if peak < previous || (peak == previous && candidate.row! >= scores[current].row!) {
          continue
        }
      }
      leaders[group] = i
    }
    for (group, winner) in leaders { scores[winner].worstInGroup = group }
    // Keep extrema from both traces in each display bucket, even for one-sample spikes.
    plotRows = predictions.indices.map { j in
      let width = max(1, (n + 119) / 120)
      var kept: Set<Int> = [0, n - 1]
      if let peak = scores[j].row { kept.insert(peak) }
      for first in stride(from: 0, to: n, by: width) {
        let bucket = first..<min(first + width, n)
        for values in [predictions[j], plan.values[j]] {
          if let lo = bucket.min(by: { values[$0] < values[$1] }),
            let hi = bucket.max(by: { values[$0] < values[$1] })
          {
            kept.insert(lo)
            kept.insert(hi)
          }
        }
      }
      return kept.sorted()
    }
    self.model = model
    data = plan
    inspection = ins
    self.scores = scores
    self.predictions = predictions
    modelTimes = mt
  }
  func focus(_ j: Int) -> LogFocus? {
    guard scores.indices.contains(j), scores[j].peak != nil else { return nil }
    let k = scores[..<j].filter { $0.peak != nil }.count
    let bytes = (1 + model.geomNames.count * 7) * 4
    var ids = Set(scores[j].geomIDs)
    if let b = data.targets[j].body {
      ids.formUnion(model.geomBodies.indices.filter { model.geomBodies[$0] == b })
    }
    if data.targets[j].id.hasPrefix("pair.") {
      ids.formUnion(data.targets[j].id.split(separator: ".").dropFirst().compactMap { Int($0) })
    }
    return .init(
      pose: inspection.poses.subdata(in: k * bytes..<(k + 1) * bytes), geoms: ids,
      contact: inspection.peaks[j])
  }
  func csv() -> String {
    func quote(_ s: String) -> String {
      "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
    var out = "log_time_s,model_time_s"
    for s in scores {
      let roles = s.peak == nil ? ["requested", "applied"] : ["measured", "simulated"]
      for role in roles { out += "," + quote(s.column + " " + role + " [" + s.unit + "]") }
    }
    out += "\n"
    for i in data.times.indices {
      out += String(data.origin + data.times[i]) + "," + String(modelTimes[i])
      for j in scores.indices {
        out += "," + String(data.values[j][i]) + "," + String(predictions[j][i])
      }
      out += "\n"
    }
    return out
  }
}
