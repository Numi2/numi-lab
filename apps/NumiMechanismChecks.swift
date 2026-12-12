import Foundation

extension BenchProject {
  static func checkMechanismSession(_ urls: [String]) throws {
    guard urls.count == 2, var model = try read(URL(fileURLWithPath: urls[0])).mechanism,
          let other = try read(URL(fileURLWithPath: urls[1])).mechanism else {
      throw NetworkError("Supply two different mechanism projects.")
    }
    model.backend = "projected"; model.solverRevision = 5
    try model.run()
    let base = model
    func checkForces(_ result: MechanismRecord) throws {
      let saved = result.trace.split(separator: "\n").dropFirst().compactMap { row in
        row.split(separator: ",").dropLast().last.flatMap { Double($0) }
      }
      guard saved.count == result.steps + 1 else { throw NetworkError("Missing force samples.") }
      if result.diagnostics.contains("result_transport=memory") {
        guard result.normalSamples == saved else { throw NetworkError("Displayed forces differ from CSV.") }
      } else if result.normalSamples != nil { throw NetworkError("Stale force samples.") }
    }
    try checkForces(base)
    func same(_ a: MechanismRecord, _ b: MechanismRecord) throws {
      guard a.trace == b.trace, a.poses == b.poses else { throw NetworkError("Resident state contaminated a later run.") }
    }
    let bodies = model.inventory.split(separator: "\n").filter { $0.hasPrefix("body\t") }
    guard let moving = bodies.dropFirst().first(where: { line in
      let f = line.split(separator: "\t", omittingEmptySubsequences: false)
      return f.count > 4 && (Double(f[4]) ?? 0) > 0
    }), let body = Int(moving.split(separator: "\t")[1]) else { throw NetworkError("No moving body to test.") }
    model.body = body; model.massScale = 1.4
    if model.inventory.contains("actuator\t0\t") { model.rangeEdits = "actuator 0 -0.01 0.01" }
    try model.run()
    var clean = model; clean.session = MechanismSession(); try clean.run(); try same(model, clean)
    model.rangeEdits = "actuator 0 -0.01 0.01\nunknown 0 0 1"
    do { try model.run(); throw NetworkError("Invalid edit was accepted.") }
    catch let error as NetworkError { guard error.localizedDescription.contains("Unknown range edit") else { throw error } }
    model = base; try model.run(); try same(base, model)
    var longRun = base
    longRun.steps = 3000
    try longRun.run()
    guard longRun.diagnostics.contains("result_transport=file") else { throw NetworkError("Long trace did not use file transport.") }
    try checkForces(longRun)
    try model.run()
    try same(base, model)
    try checkForces(model)
    try model.compare()
    model.sweep = try MechanismSweep.run(model, parameter: .drive, values: [0,0.08,0.13])
    try model.verify()
    for arm in ["projected", "active-set", "mujoco"] {
      var trial = base
      trial.backend = arm
      let settings = [0.125, 0.0, -0.07, 0.04, 0.1]
      let serial = try MechanismSweep.serial(trial, parameter: .drive, values: settings)
      let batch = try MechanismSweep.run(trial, parameter: .drive, values: settings)
      guard serial.trials.map(\.peakNormalN) == batch.trials.map(\.peakNormalN),
            batch.trials.map(\.setting) == settings else { throw NetworkError("Sweep order or peak changed.") }
      try trial.run()
      try checkForces(trial)
      var clean = trial
      clean.session = MechanismSession()
      try clean.run()
      try same(trial, clean)
    }
    var edited = base
    edited.body = body
    let scales = [0.9, 1.2, 1.0]
    let mass = try MechanismSweep.run(edited, parameter: .mass, values: scales)
    let expected = try MechanismSweep.serial(edited, parameter: .mass, values: scales)
    guard mass.trials.map(\.peakNormalN) == expected.trials.map(\.peakNormalN) else {
      throw NetworkError("Mass sweep changed force peaks.")
    }
    guard model.session.loadCount == 1 else { throw NetworkError("Comparison or sweep reloaded the model.") }
    var replacement = other; replacement.session = model.session; replacement.backend = "projected"; replacement.solverRevision = 5
    try replacement.run(); var independent = replacement; independent.session = MechanismSession(); try independent.run()
    try same(replacement, independent)
    model = base; try model.run(); try same(base, model)
    guard model.session.loadCount == 3 else { throw NetworkError("The replacement asset was not invalidated.") }
    print("Edit isolation, memory/file force samples, reference, parallel drive sweeps, mass sweeps and asset replacement passed.")
  }

  static func benchmarkMechanism(_ args: [String]) throws {
    guard args.count == 5, let pairs = Int(args[3]), (2...500).contains(pairs), let seed = UInt64(args[4]),
          var model = try read(URL(fileURLWithPath: args[1])).mechanism else { throw NetworkError("Expected a mechanism, result path, pair count and seed.") }
    model.solverRevision = 5
    let out = URL(fileURLWithPath: args[2])
    func timed(_ work: () throws -> Void) rethrows -> Double {
      let start = DispatchTime.now().uptimeNanoseconds
      try work()
      return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
    var random = seed
    func reversed() -> Bool {
      random ^= random << 13; random ^= random >> 7; random ^= random << 17
      return random & 1 != 0
    }
    var rows = [[String:Double]](), cold = [String:Double]()
    // Independent first uses, then both backends get the same resident asset.
    for arm in (reversed() ? ["mujoco","projected"] : ["projected","mujoco"]) {
      var first = model
      first.session = MechanismSession()
      first.backend = arm
      cold[arm] = try timed { try first.run() }
    }
    var numi = model, reference = model
    numi.backend = "projected"; reference.backend = "mujoco"
    try numi.run(); try reference.run()
    guard let poses = numi.poses, poses.count == reference.poses?.count else { throw NetworkError("Unmatched benchmark outputs.") }
    for _ in 0..<pairs {
      var row = [String:Double]()
      for arm in (reversed() ? ["mujoco","projected"] : ["projected","mujoco"]) {
        if arm == "projected" { row[arm] = try timed { try numi.run() } }
        else { row[arm] = try timed { try reference.run() } }
      }
      rows.append(row)
    }
    let compare = try timed { try numi.compare() }
    let sweep = try timed { _ = try MechanismSweep.run(numi, parameter: .drive, values: [0.04,0.08,0.12]) }
    guard model.session.loadCount == 1, numi.referenceTrace == reference.trace else { throw NetworkError("A run reloaded the model or changed the reference.") }
    var report: [String:Any] = ["seed":seed,"cold_ms":cold,"pairs_ms":rows,"compare_ms":compare,
      "three_drive_sweep_ms":sweep,"loads":model.session.loadCount,"pose_bytes":poses.count,
      "numi_csv_bytes":numi.trace.utf8.count,"mujoco_csv_bytes":reference.trace.utf8.count,
      "steps":numi.steps,"drive":numi.drive,"diagnostics":numi.diagnostics]
    if ProcessInfo.processInfo.environment["NUMI_BENCHMARK_SWEEPS"] == "1" {
      let settings = (0..<32).map { Double($0 - 12) * 0.01 }
      var batches = [[String:Double]]()
      for _ in 0..<7 {
        var serial: MechanismSweep?, parallel: MechanismSweep?
        var times = [String:Double]()
        for mode in (reversed() ? ["serial", "parallel"] : ["parallel", "serial"]) {
          if mode == "serial" {
            times[mode] = try timed { serial = try MechanismSweep.serial(numi, parameter: .drive, values: settings) }
          } else {
            times[mode] = try timed { parallel = try MechanismSweep.run(numi, parameter: .drive, values: settings) }
          }
        }
        guard let serial, let parallel, serial.trials.map(\.peakNormalN) == parallel.trials.map(\.peakNormalN),
              parallel.trials.map(\.setting) == settings else { throw NetworkError("Batch sweep differs from full runs.") }
        batches.append(times)
      }
      report["sweep_32_ms"] = batches
    }
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: out, options: .atomic)
  }
}
