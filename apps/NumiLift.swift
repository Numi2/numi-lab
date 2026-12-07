import Foundation

// SI units throughout. Electrical current and thermal states are per motor.
struct LiftParameters: Codable, Equatable {
  var mass = 9.07185
  var motors = 2.0
  var ratio = 16.0
  var radius = 0.0286512
  var resistance = 12.0 / 105.0
  var torqueConstant = 2.6 / 105.0
  var backEMF = (12.0 - 1.8 * 12.0 / 105.0) / (5676.0 * 2.0 * Double.pi / 60.0)
  var currentLimit = 40.0
  var equivalentMass = 25.0
  var dryFriction = 55.0
  var viscousDrag = 20.0
  var counterweightForce = 0.0
  var identifiedDeadLoadN: Double?
  var ambient = 22.0
  var windingCapacity = 70.0
  var caseCapacity = 260.0
  var windingToCase = 0.7
  var caseToAmbient = 2.0
  var lowerStop: Double?
  var upperStop: Double?
  var copperAlpha = 0.00393

  func validate() throws {
    let positive = [
      mass, motors, ratio, radius, resistance, torqueConstant, backEMF, currentLimit,
      windingCapacity, caseCapacity, windingToCase, caseToAmbient,
    ]
    guard positive.allSatisfy({ $0.isFinite && $0 > 0 }), motors.rounded() == motors, motors <= 64,
      [equivalentMass, dryFriction, viscousDrag, counterweightForce, copperAlpha].allSatisfy({
        $0.isFinite && $0 >= 0
      }),
      lowerStop == nil && upperStop == nil
        || (lowerStop?.isFinite == true && upperStop?.isFinite == true && lowerStop! < upperStop!),
      (identifiedDeadLoadN ?? 0).isFinite, ambient.isFinite, ambient > -100, ambient < 200
    else { throw NetworkError("Invalid lift dimensions, motor or thermal parameters.") }
  }
}
struct LiftSample: Codable, Equatable {
  var t: Double
  var volts: Double
  var position: Double?
  var velocity: Double?
  var current: Double?
  var winding: Double?
  var housing: Double?
}
struct LiftTrial: Codable, Equatable {
  struct Source: Codable, Equatable {
    let file: String, sha256: String, timeOrigin: Double, mapping: LiftMapping
  }
  var name: String
  var calibration: Bool
  var samples: [LiftSample]
  var source: Source?
  func validate() throws {
    if let source {
      guard !source.file.isEmpty, source.sha256.count == 64,
            source.sha256.allSatisfy({ "0123456789abcdef".contains($0) }), source.timeOrigin.isFinite,
            [source.mapping.timeScale, source.mapping.positionScale, source.mapping.velocityScale].allSatisfy({ $0.isFinite && $0 > 0 })
      else { throw NetworkError("Invalid source information for the lift recording.") }
    }
    guard (2...10001).contains(samples.count), samples[0].t == 0, let last = samples.last,
      last.t <= 900,
      samples.allSatisfy({ s in
        [s.t, s.volts, s.position, s.velocity, s.current, s.winding, s.housing].compactMap { $0 }
          .allSatisfy(\.isFinite) && abs(s.volts) <= 1000
      }),
      zip(samples, samples.dropFirst()).allSatisfy({ $1.t > $0.t })
    else {
      throw NetworkError(
        "Use 2–10,001 increasing timestamps over at most 900 s and finite readings.")
    }
  }
}
struct LiftReading: Codable, Equatable {
  var position: Double
  var velocity: Double
  var current: Double
  var winding: Double
  var housing: Double
  var reportedCurrent: Double?
  subscript(_ index: Int) -> Double { [position, velocity, current, winding, housing][index] }
}
struct LiftRecord: Codable {
  var parameters = LiftParameters()
  var trials: [LiftTrial]
  var predictions: [[LiftReading]] = []
  var fitLog: String?
  var currentResponse: LiftCurrentResponse?
  static let channels = ["position_m", "speed_m_s", "current_A", "winding_C", "case_C"]
  var signalNames: [String] { Self.channels + (currentResponse == nil ? [] : ["reported_motor_current_A"]) }
  static func prediction(_ reading: LiftReading, _ channel: Int) -> Double? {
    channel == 5 ? reading.reportedCurrent : reading[channel]
  }
  static func measured(_ sample: LiftSample, _ index: Int) -> Double? {
    index == 5 ? sample.current : [sample.position, sample.velocity, sample.current, sample.winding, sample.housing][index]
  }
  static func example() -> LiftRecord {
    var p = LiftParameters()
    p.lowerStop = 0
    p.upperStop = 0.72
    func schedule(_ name: String, _ rest: Int) -> LiftTrial {
      var samples = [LiftSample]()
      let period = 90 + rest
      for i in 0...(period * 6) {
        let tick = i % period
        let volts: Double = tick < 40 ? 5 : (tick < 50 ? 0.8 : (tick < 90 ? -4 : 0))
        samples.append(LiftSample(t: Double(i) * 0.02, volts: volts))
      }
      return LiftTrial(name: name, calibration: false, samples: samples)
    }
    return LiftRecord(
      parameters: p,
      trials: [schedule("Rapid lifting", 10), schedule("Lifting with cooling intervals", 100)])

  }
  // Velocity, displacement and temperature advance together. The electrical
  // state is quasi-static, with current regulation at the configured limit.
  static func simulate(_ p: LiftParameters, _ trial: LiftTrial) throws -> [LiftReading] {
    try p.validate()
    try trial.validate()
    let g = p.ratio / p.radius
    let kt = p.torqueConstant * g * p.motors
    let load = p.mass * 9.80665 + (p.identifiedDeadLoadN ?? 0) - p.counterweightForce
    let inertia = p.mass + p.equivalentMass
    var x = trial.samples[0].position ?? 0
    var v = trial.samples[0].velocity ?? 0
    var tcase = trial.samples[0].housing ?? p.ambient
    var tw = trial.samples[0].winding ?? tcase
    func electric(_ supply: Double) -> (Double, Double) {
      let r = p.resistance * (1 + p.copperAlpha * (tw - 20))
      let amps = max(-p.currentLimit, min(p.currentLimit, (supply - p.backEMF * g * v) / r))
      return (amps, r)
    }
    var result = [LiftReading]()
    result.reserveCapacity(trial.samples.count)
    for i in trial.samples.indices {
      let s = trial.samples[i]
      if i > 0 {
        let previous = trial.samples[i - 1]
        let dt = s.t - previous.t
        let count = max(1, Int(ceil(dt / 0.001)))
        let h = dt / Double(count)
        for _ in 0..<count {
          let (amps, r) = electric(previous.volts)
          let net = kt * amps - load - p.viscousDrag * v
          // Backward step for Coulomb friction enforces sticking at zero.
          let free = v + h * net / inertia
          let next = copysign(max(0, abs(free) - h * p.dryFriction / inertia), free)
          x += h * (v + next) * 0.5
          v = next
          if let lower = p.lowerStop, x < lower {
            x = lower
            v = max(0, v)
          }
          if let upper = p.upperStop, x > upper {
            x = upper
            v = min(0, v)
          }
          let exchanged = (tw - tcase) / p.windingToCase
          tw += h * (amps * amps * r - exchanged) / p.windingCapacity
          tcase += h * (exchanged - (tcase - p.ambient) / p.caseToAmbient) / p.caseCapacity
        }
      }
      let reading = LiftReading(
        position: x, velocity: v, current: electric(s.volts).0, winding: tw, housing: tcase)
      guard (0..<5).allSatisfy({ reading[$0].isFinite }), tw > -200, tw < 1200 else {
        throw NetworkError("Lift state left the supported model range.")
      }
      result.append(reading)
    }
    return result
  }
  mutating func run() throws {
    guard (1...64).contains(trials.count), trials.reduce(0, { $0 + $1.samples.count }) <= 60000
    else { throw NetworkError("Use at most 64 runs and 60,000 total samples.") }
    predictions = try trials.map { trial in
      var motion = try Self.simulate(parameters, trial)
      if let currentResponse {
        if currentResponse.usesStopForecast, let forecast = currentResponse.stopForecast {
          let amps = try forecast.trace(trial, motion: motion, parameters: parameters, response: currentResponse)
          for i in motion.indices { motion[i].reportedCurrent = amps[i] }
        } else {
          let amps = try currentResponse.trace(trial, motion: motion, parameters: parameters, encoder: false)
          for i in motion.indices { motion[i].reportedCurrent = amps[i] }
        }
      }
      return motion
    }
  }
  mutating func fitStopCurrent() throws {
    let forecast = try LiftStopCurrentForecast.fit(self)
    currentResponse?.stopForecast = forecast
    currentResponse?.stopForecastEnabled = true
  }

  func verify() throws {
    var fresh = self
    try fresh.run()
    guard predictions.count == fresh.predictions.count else {
      throw NetworkError("Missing lift predictions.")
    }
    for (old, new) in zip(predictions, fresh.predictions) {
      guard old.count == new.count,
        zip(old, new).allSatisfy({ a, b in
          guard (0..<5).allSatisfy({ abs(a[$0]-b[$0]) <= 1e-9 * max(1,abs(b[$0])) }) else { return false }
          if let expected = b.reportedCurrent, let saved = a.reportedCurrent {
            return abs(saved-expected) <= 1e-9 * max(1,abs(expected))
          }
          return a.reportedCurrent == nil && b.reportedCurrent == nil
        })
      else { throw NetworkError("Lift replay differs from saved predictions.") }
    }
  }
  var onlyAuthoredSchedules: Bool {
    trials.count == 2 && trials == Self.example().trials
  }
  mutating func fit() throws {
    let train = trials.filter(\.calibration)
    guard train.count >= 1,
      train.allSatisfy({ $0.samples.allSatisfy { $0.position != nil && $0.velocity != nil } })
    else { throw NetworkError("Mark calibration runs with measured position and speed.") }
    for trial in train { try trial.validate() }
    let count = train.reduce(0, { $0 + $1.samples.count })
    guard (8...20000).contains(count), train.reduce(0, { $0 + ($1.samples.last?.t ?? 0) }) <= 180
    else { throw NetworkError("Choose up to 180 s and 20,000 calibration samples.") }
    // On instrumented runs, use the terminal voltage equation to identify
    // effective resistance and back EMF without using held-out readings.
    var ii = 0.0
    var iw = 0.0
    var ww = 0.0
    var iu = 0.0
    var wu = 0.0
    for t in train {
      for s in t.samples {
        guard let i = s.current, let v = s.velocity, abs(i) > 2,
          abs(i) < parameters.currentLimit * 0.95
        else { continue }
        let a = i * (1 + parameters.copperAlpha * ((s.housing ?? parameters.ambient) - 20))
        let w = v * parameters.ratio / parameters.radius
        ii += a * a
        iw += a * w
        ww += w * w
        iu += a * s.volts
        wu += w * s.volts
      }
    }
    let det = ii * ww - iw * iw
    if det > 1e-6 * ii * ww && det > 0 {
      let r = (iu * ww - wu * iw) / det
      let ke = (wu * ii - iu * iw) / det
      if (0.25 * parameters.resistance...4 * parameters.resistance).contains(r),
        (0.35 * parameters.backEMF...2 * parameters.backEMF).contains(ke)
      {
        parameters.resistance = r
        parameters.backEMF = ke
      }
    }
    // Use several complete local motion windows per long calibration
    // recording to identify mechanics without letting a travel stop dominate.
    var motion = [LiftTrial]()
    for t in train {
      if t.samples.last!.t < 12 {
        motion.append(t)
        continue
      }
      var start = 0
      while start < t.samples.count && motion.count < 20 {
        let end = min(t.samples.count, start + 151)
        var chunk = Array(t.samples[start..<end])
        if chunk.count >= 10, chunk.contains(where: { abs($0.volts) > 1 }),
          chunk.contains(where: { abs($0.velocity ?? 0) > 0.06 })
        {
          let origin = chunk[0].t
          for i in chunk.indices { chunk[i].t -= origin }
          motion.append(LiftTrial(name: t.name, calibration: true, samples: chunk))
        }
        start = end
      }
    }
    guard !motion.isEmpty else {
      throw NetworkError("Calibration recordings contain no driven motion.")
    }
    let stationaryCurrent = train.flatMap(\.samples).compactMap { s -> Double? in
      guard let x = s.position, let v = s.velocity, let current = s.current, abs(v) < 0.015,
        x > (parameters.lowerStop ?? -.infinity) + 0.04,
        x < (parameters.upperStop ?? .infinity) - 0.04
      else { return nil }
      return current
    }.sorted()
    let instrumented = stationaryCurrent.count >= 20
    if instrumented {
      let holding = stationaryCurrent[stationaryCurrent.count / 2]
      parameters.identifiedDeadLoadN =
        holding * parameters.torqueConstant * parameters.motors * parameters.ratio
        / parameters.radius - parameters.mass * 9.80665
      motion = train
    }
    func loss(_ p: LiftParameters) throws -> Double {
      var sum = 0.0
      for trial in motion {
        let y = try Self.simulate(p, trial)
        for (r, s) in zip(y, trial.samples) {
          let dx = r.position - s.position!
          let dv = r.velocity - s.velocity!
          let currentError = s.current.map { r.current - $0 } ?? 0
          sum += dx * dx + 0.04 * dv * dv + 0.00001 * currentError * currentError
        }
      }
      return sum / Double(count)
    }
    // Identifiable mechanical loss and effective inertia are estimated;
    // the motor constants and thermometer parameters retain their source values.
    let keys: [WritableKeyPath<LiftParameters, Double>] = [
      \.dryFriction, \.viscousDrag, \.equivalentMass, \.counterweightForce,
    ]
    let bounds = [500.0, 1500.0, 2000.0, parameters.mass * 9.80665 * 2]
    var steps = [45.0, 80.0, 70.0, 25.0]
    var best = try loss(parameters)
    for _ in 0..<80 {
      var improved = false
      for k in keys.indices {
        if instrumented && k == 3 { continue }
        let start = parameters
        for sign in [-1.0, 1.0] {
          var candidate = start
          candidate[keyPath: keys[k]] = max(
            0, min(bounds[k], start[keyPath: keys[k]] + sign * steps[k]))
          let value = try loss(candidate)
          if value < best - 1e-15 {
            best = value
            parameters = candidate
            improved = true
          }
        }
      }
      if !improved {
        steps = steps.map { $0 * 0.5 }
        if steps[0] < 0.01 { break }
      }
    }
    // A drive-mounted thermometer can identify an effective housing time
    // response. Winding temperature remains a model prediction.
    let heated = train.filter { trial in
      let y = trial.samples.compactMap(\.housing)
      return y.count == trial.samples.count && (y.max() ?? 0) - (y.min() ?? 0) >= 1
    }
    if !heated.isEmpty {
      func thermalLoss(_ p: LiftParameters) throws -> Double {
        var e = 0.0
        for t in heated {
          let yy = try Self.simulate(p, t)
          for (s, y) in zip(t.samples, yy) {
            let d = y.housing - s.housing!
            e += d * d
          }
        }
        return e
      }
      let base = parameters
      var error = try thermalLoss(base)
      for cap in [0.125, 0.25, 0.5, 1, 2, 4] {
        for conduct in [0.25, 0.5, 1, 2, 4] {
          var candidate = base
          candidate.caseCapacity *= cap
          candidate.windingToCase *= conduct
          let e = try thermalLoss(candidate)
          if e < error {
            parameters = candidate
            error = e
          }
        }
      }
    }
    fitLog = "Fit on " + train.map(\.name).joined(separator: ", ")
    try run()
  }
  func score(_ index: Int, _ channel: Int) -> (rms: Double, peak: Double, count: Int, worstSample: Int)? {
    guard predictions.indices.contains(index) else { return nil }
    var squares = 0.0, peak = 0.0
    var n = 0, worst = 0
    for (i,pair) in zip(trials[index].samples, predictions[index]).enumerated() {
      if let m = Self.measured(pair.0, channel), let y = Self.prediction(pair.1, channel) {
        let error = abs(y-m)
        squares += error*error
        if n == 0 || error > peak { peak = error; worst = i }
        n += 1
      }
    }
    return n > 0 ? (sqrt(squares / Double(n)), peak, n, worst) : nil
  }

  var hasCompletePredictions: Bool {
    predictions.count == trials.count && zip(trials, predictions).allSatisfy { $0.samples.count == $1.count }
  }
  func validateTrials() throws {
    guard (1...64).contains(trials.count), trials.reduce(0, { $0 + $1.samples.count }) <= 60000 else {
      throw NetworkError("Use at most 64 runs and 60,000 total samples.")
    }
    for trial in trials { try trial.validate() }
  }
  func csv() throws -> String {
    try validateTrials()
    guard hasCompletePredictions else { throw NetworkError("Run the lift before exporting results.") }
    var text = "run,role,time_s,voltage_V,signal,predicted,measured,residual\n"
    for i in trials.indices {
      let trial = trials[i]
      let encoder = try currentResponse?.trace(trial, motion:predictions[i], parameters:parameters, encoder:true)
      let names = signalNames + (encoder == nil ? [] : ["encoder_speed_current_estimate_A"])
      let name = "\"" + trial.name.replacingOccurrences(of: "\"", with: "\"\"") + "\""
      for (j,pair) in zip(trial.samples, predictions[i]).enumerated() {
        let (sample,reading) = pair
        for (k,label) in names.enumerated() {
          let value = k == 6 ? encoder?[j] ?? nil : Self.prediction(reading,k)
          let measured = Self.measured(sample,min(k,5))
          let residual = value.flatMap { v in measured.map { v-$0 } }
          let fields = [name, trial.calibration ? "calibration" : "evaluation",
                        String(sample.t),String(sample.volts),label,
                        value.map { String($0) } ?? "", measured.map { String($0) } ?? "",
                        residual.map { String($0) } ?? ""]
          text += fields.joined(separator:",") + "\n"
        }
      }
    }
    return text
  }
}
