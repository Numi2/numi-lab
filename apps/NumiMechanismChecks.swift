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
    try model.compare()
    model.sweep = try MechanismSweep.run(model, parameter: .drive, values: [0,0.08,0.13])
    try model.verify()
    guard model.session.loadCount == 1 else { throw NetworkError("Comparison or sweep reloaded the model.") }
    var replacement = other; replacement.session = model.session; replacement.backend = "projected"; replacement.solverRevision = 5
    try replacement.run(); var independent = replacement; independent.session = MechanismSession(); try independent.run()
    try same(replacement, independent)
    model = base; try model.run(); try same(base, model)
    guard model.session.loadCount == 3 else { throw NetworkError("The replacement asset was not invalidated.") }
    print("Session edit isolation, reference, sweep and asset replacement passed.")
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
    let report: [String:Any] = ["seed":seed,"cold_ms":cold,"pairs_ms":rows,"compare_ms":compare,
      "three_drive_sweep_ms":sweep,"loads":model.session.loadCount,"pose_bytes":poses.count,
      "numi_csv_bytes":numi.trace.utf8.count,"mujoco_csv_bytes":reference.trace.utf8.count,
      "steps":numi.steps,"drive":numi.drive,"diagnostics":numi.diagnostics]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: out, options: .atomic)
  }
}
