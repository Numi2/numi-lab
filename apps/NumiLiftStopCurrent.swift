import Accelerate
import Foundation

/// Observation model for logged torque current near the ends of an instrumented lift.
struct LiftStopCurrentForecast: Codable, Equatable {
  let weights: [Double]
  let calibrationRuns: [String]
  let calibrationSamples: Int
  // The fit uses one column per feature in featureRows, in the order listed there.
  private static let columns = 9
  private static let lag = 0.010
  private static let stopMemory = 0.020

  func validate() throws {
    guard weights.count == Self.columns, weights.allSatisfy(\.isFinite),
          !calibrationRuns.isEmpty, calibrationSamples >= Self.columns else {
      throw NetworkError("Invalid lift end-stop current calibration.")
    }
  }

  /// Only the first measured state and the terminal voltage history enter the forecast.
  /// The comparison trajectory measures sensitivity to stop timing. It never moves
  /// the displayed carriage or feeds back into torque, temperature or the integrator.
  private static func featureRows(
    _ trial: LiftTrial, motion: [LiftReading], parameters p: LiftParameters,
    response: LiftCurrentResponse, visit: (Int, [Double]) throws -> Void
  ) throws {
    let bounded = try response.trace(trial, motion: motion, parameters: p, encoder: false)
    var free = bounded
    if p.lowerStop != nil || p.upperStop != nil {
      var released = p
      released.lowerStop = nil
      released.upperStop = nil
      let unbounded = try LiftRecord.simulate(released, trial)
      free = try response.trace(trial, motion: unbounded, parameters: released, encoder: false)
    }
    var steady = [Double]()
    steady.reserveCapacity(motion.count)
    var gate = 0.0, earlier = 0
    for i in motion.indices {
      let s = trial.samples[i], m = motion[i]
      guard let base = bounded[i], let released = free[i] else {
        throw NetworkError("Missing simulated motor speed in the current forecast.")
      }
      let scale = 1 + p.copperAlpha * (m.winding - 20)
      let voltage = s.volts / scale, speed = m.velocity * p.ratio / p.radius / scale
      let demand = (voltage - response.backEMFVsPerRad * speed) / response.resistanceOhm
      steady.append(demand)
      let target = max(trial.samples[0].t, s.t - lag)
      while earlier < i && trial.samples[earlier + 1].t <= target { earlier += 1 }
      var lagged = steady[earlier]
      if earlier < i {
        let a = trial.samples[earlier].t, b = trial.samples[earlier + 1].t
        lagged += (target - a) / (b - a) * (steady[earlier + 1] - lagged)
      }
      let lower = p.lowerStop.map { m.position <= $0 + 1e-9 } ?? false
      let upper = p.upperStop.map { m.position >= $0 - 1e-9 } ?? false
      if lower || upper { gate = 1 }
      else if i > 0 { gate *= exp(-(s.t - trial.samples[i-1].t) / stopMemory) }
      try visit(i, [1, base, m.current, gate * (released - base), lower ? 1 : 0,
                    upper ? 1 : 0, voltage, speed, lagged - demand])
    }
  }

  func trace(_ trial: LiftTrial, motion: [LiftReading], parameters: LiftParameters,
             response: LiftCurrentResponse) throws -> [Double] {
    try validate()
    var result = [Double]()
    result.reserveCapacity(motion.count)
    try Self.featureRows(trial, motion: motion, parameters: parameters, response: response) { _, row in
      var amps = 0.0
      for j in weights.indices { amps += weights[j] * row[j] }
      guard amps.isFinite else { throw NetworkError("End-stop current forecast overflowed.") }
      result.append(amps)
    }
    return result
  }

  static func fit(_ record: LiftRecord) throws -> Self {
    guard let response = record.currentResponse else {
      throw NetworkError("Fit the logged electrical current response first.")
    }
    let trials = record.trials.filter(\.calibration)
    guard !trials.isEmpty, trials.reduce(0, { $0 + $1.samples.count }) <= 20000 else {
      throw NetworkError("Mark calibration recordings with up to 20,000 samples.")
    }
    var features = [[Double]](repeating: [], count: columns), targets = [Double]()
    var names = [String]()
    for trial in trials {
      let before = targets.count
      let motion = try LiftRecord.simulate(record.parameters, trial)
      try featureRows(trial, motion: motion, parameters: record.parameters, response: response) { i, row in
        guard let amps = trial.samples[i].current else { return }
        for k in row.indices { features[k].append(row[k]) }
        targets.append(amps)
      }
      if targets.count > before { names.append(trial.name) }
    }
    // Pivoted least squares on scaled columns detects an unobserved stop or an
    // unexcited motor without forming the ill-conditioned normal equations.
    let insufficient = NetworkError("Calibration needs signed current readings during independent motor changes and travel to both end stops.")
    guard targets.count >= columns else { throw insufficient }
    let scales = features.map { sqrt($0.reduce(0) { $0 + $1 * $1 }) }
    guard scales.allSatisfy({ $0.isFinite && $0 > 0 }) else { throw insufficient }
    var a = features.enumerated().flatMap { k, col in col.map { $0 / scales[k] } }
    var b = targets
    var m = Int32(targets.count), n = Int32(columns), rhs: Int32 = 1
    var lda = m, ldb = m, rank: Int32 = 0, info: Int32 = 0
    var pivot = [Int32](repeating: 0, count: columns)
    var tolerance = 1e-8
    var work = [Double](repeating: 0, count: (columns + 1) * 128)
    var length = Int32(work.count)
    dgelsy_(&m, &n, &rhs, &a, &lda, &b, &ldb, &pivot, &tolerance, &rank, &work, &length, &info)
    guard info == 0, rank == n else { throw insufficient }
    let result = Self(weights: scales.indices.map { b[$0] / scales[$0] },
                      calibrationRuns: names, calibrationSamples: targets.count)
    try result.validate()
    return result
  }
}
