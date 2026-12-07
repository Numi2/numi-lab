import Foundation

/// Effective terminal-voltage response of one logged motor-current channel.
/// The drive current used for torque and heat remains a separate physical quantity.
struct LiftCurrentResponse: Codable, Equatable {
  let resistanceOhm: Double
  let backEMFVsPerRad: Double
  let timeConstantS: Double
  let calibrationRuns: [String]
  let calibrationSamples: Int

  var stopForecast: LiftStopCurrentForecast?
  var stopForecastEnabled: Bool?
  var usesStopForecast: Bool { stopForecast != nil && stopForecastEnabled != false }

  func validate() throws {
    try stopForecast?.validate()
    if stopForecastEnabled == true && stopForecast == nil {
      throw NetworkError("The selected end-stop current calibration is missing.")
    }
    guard resistanceOhm.isFinite, resistanceOhm > 0, backEMFVsPerRad.isFinite,
      backEMFVsPerRad > 0, timeConstantS.isFinite, timeConstantS >= 0,
      !calibrationRuns.isEmpty, calibrationSamples >= 8
    else { throw NetworkError("Invalid motor-current response calibration.") }
  }

  // Integrate an effective R-L circuit for linearly sampled terminal voltage
  // and shaft speed. Basis channels keep the electrical fit linear at fixed tau.
  private static func basis(
    _ trial: LiftTrial, motion: [LiftReading], parameters p: LiftParameters,
    encoder: Bool, tau: Double, visit: (Int, SIMD2<Double>?) throws -> Void
  ) throws {
    guard trial.samples.count == motion.count else { throw NetworkError("Incomplete lift motion.") }
    let gear = p.ratio / p.radius
    var state = SIMD2<Double>.zero, previous: SIMD2<Double>?
    var previousScale = 1.0
    for (i,s) in trial.samples.enumerated() {
      let speed: Double? = encoder ? s.velocity : motion[i].velocity
      guard let speed else {
        previous = nil
        try visit(i,nil)
        continue
      }
      let input = SIMD2(s.volts, -speed * gear)
      let scale = 1 + p.copperAlpha * (motion[i].winding - 20)
      guard scale.isFinite, scale > 0 else { throw NetworkError("Invalid winding resistance.") }
      if let previous, tau > 0 {
        let mid = (scale + previousScale) * 0.5
        let x = (s.t - trial.samples[i-1].t) * mid / tau
        let blend = -expm1(-x)
        let ramp = x < 1e-4 ? x * (0.5 - x/6 + x*x/24) : 1 - blend/x
        state += blend * (previous/mid - state) + ramp * ((input-previous)/mid)
      } else {
        state = input / scale
      }
      try visit(i,state)
      previous = input
      previousScale = scale
    }
  }

  func trace(_ trial: LiftTrial, motion: [LiftReading], parameters: LiftParameters,
             encoder: Bool) throws -> [Double?] {
    try validate()
    var series = [Double?]()
    series.reserveCapacity(trial.samples.count)
    try Self.basis(trial, motion: motion, parameters: parameters, encoder: encoder, tau: timeConstantS) { _, feature in
      let value = feature.map { ($0.x + backEMFVsPerRad * $0.y) / resistanceOhm }
      guard value?.isFinite != false else { throw NetworkError("Motor-current estimate overflowed.") }
      series.append(value)
    }
    return series
  }

  static func fit(_ record: LiftRecord) throws -> Self {
    let training = record.trials.filter { $0.calibration }
    guard !training.isEmpty else { throw NetworkError("Mark an instrumented run for calibration.") }
    let count = training.reduce(0) { $0 + $1.samples.count }
    guard count <= 20000 else { throw NetworkError("Choose up to 20,000 calibration samples.") }
    // Recompute winding temperature from the declared drive, so fitting never
    // depends on a previously saved prediction or an evaluation measurement.
    let runs = try training.map { ($0, try LiftRecord.simulate(record.parameters,$0)) }
    let steps = training.flatMap { run in
      zip(run.samples,run.samples.dropFirst()).map { $1.t - $0.t }
    }.sorted()
    guard let duration = training.compactMap({ $0.samples.last?.t }).max(), !steps.isEmpty else {
      throw NetworkError("Missing calibration times.")
    }
    struct Fit {
      let model: LiftCurrentResponse, error: Double
    }
    func evaluate(_ tau: Double) throws -> Fit? {
      var xx=0.0, xy=0.0, yy=0.0, xi=0.0, yi=0.0, ii=0.0, n=0
      var names = [String]()
      for (trial,motion) in runs {
        let before = n
        try basis(trial, motion: motion, parameters: record.parameters, encoder: true, tau: tau) { index, pair in
          guard let pair, let amps=trial.samples[index].current else { return }
          xx += pair.x*pair.x
          xy += pair.x*pair.y
          yy += pair.y*pair.y
          xi += pair.x*amps
          yi += pair.y*amps
          ii += amps*amps
          n += 1
        }
        if n > before { names.append(trial.name) }
      }
      let det=xx*yy-xy*xy
      guard n >= 8, ii > 0, det > 1e-8*xx*yy else { return nil }
      let a=(yy*xi-xy*yi)/det, b=(xx*yi-xy*xi)/det
      guard a > 0, b > 0 else { return nil }
      let model=Self(resistanceOhm:1/a, backEMFVsPerRad:b/a, timeConstantS:tau,
                     calibrationRuns:names, calibrationSamples:n)
      try model.validate()
      let error=max(0,ii-a*xi-b*yi)/Double(n)
      return error.isFinite ? Fit(model:model,error:error) : nil
    }
    let middleStep=steps[steps.count/2]
    var times=[0.0], tau=middleStep/32
    while tau < duration, tau > 0 {
      times.append(tau)
      tau *= 2
    }
    times.append(duration)
    let grid=try times.map(evaluate)
    guard let bestIndex=grid.indices.filter({ grid[$0] != nil }).min(by: {
      grid[$0]!.error < grid[$1]!.error
    }), var best=grid[bestIndex] else {
      throw NetworkError("Calibration needs independent changes in voltage and measured speed, plus signed motor current.")
    }
    var low=times[max(0,bestIndex-1)], high=times[min(times.count-1,bestIndex+1)]
    for _ in 0..<14 {
      let a=low+(high-low)/3, b=high-(high-low)/3
      let left=try evaluate(a), right=try evaluate(b)
      for fit in [left,right].compactMap({$0}) where fit.error < best.error { best=fit }
      if (left?.error ?? .infinity) < (right?.error ?? .infinity) { high=b } else { low=a }
    }
    return best.model
  }
}
