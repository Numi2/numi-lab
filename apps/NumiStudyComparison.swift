import Foundation

struct StudyDifferenceSample {
    let observationIndex: Int
    let lowerFrame: Int
    let upperFrame: Int
    let time: Double
    let prediction: Double
    let observation: Double
    var error: Double { prediction - observation }
}

struct StudyErrorSummary {
    let count: Int
    let rms: Double
    let maximum: Double
}

private struct ErrorAccumulator {
    var count = 0
    var scale = 0.0
    var sumSquares = 0.0

    mutating func add(_ magnitude: Double) {
        if magnitude > scale {
            let ratio = scale / magnitude
            sumSquares = 1 + sumSquares * ratio * ratio
            scale = magnitude
        } else if scale > 0 {
            let ratio = magnitude / scale
            sumSquares += ratio * ratio
        }
        count += 1
    }
    var rms: Double { count == 0 ? 0 : scale * sqrt(min(1, sumSquares / Double(count))) }
}

enum StudySamplingPolicy: String {
    case linear = "Linear interpolation"
    case control = "Command held through control interval"
    case exact = "Matching output times only"
}

extension StudyCurve {
    /// Compare at observation times, retaining the bracketing frames and never extrapolating.
    func aligned(to other: Self, using policy: StudySamplingPolicy = .linear, requireOverlap: Bool = true, visit: (StudyDifferenceSample) throws -> Void) throws -> StudyErrorSummary {
        try validate()
        try other.validate(minimumSamples: requireOverlap ? 2 : 0)
        var left = 0, errors = ErrorAccumulator()
        for i in other.time.indices {
            let t = other.time[i]
            if t < time[0] { continue }
            if t > time[time.count - 1] { break }
            while left + 1 < time.count && time[left + 1] <= t { left += 1 }
            let right = time[left] == t ? left : left + 1
            let lo = value[left], hi = value[right]
            let prediction: Double
            if left == right {
                prediction = lo
            } else if policy == .exact {
                continue
            } else if policy == .control {
                prediction = hi
            } else {
                let weight = (t - time[left]) / (time[right] - time[left])
                prediction = lo.sign == hi.sign ? lo + (hi - lo) * weight : lo * (1 - weight) + hi * weight
            }
            let sample = StudyDifferenceSample(observationIndex: i, lowerFrame: left, upperFrame: right,
                                               time: t, prediction: prediction, observation: other.value[i])
            let magnitude = abs(sample.error)
            guard magnitude.isFinite else { throw NetworkError("Trace difference exceeds the numerical range.") }
            errors.add(magnitude)
            try visit(sample)
        }
        guard !requireOverlap || errors.count >= 2 else {
            throw NetworkError(policy == .exact ? "At least two readings must match recorded output times for this signal." :
                               "At least two reference samples must overlap the simulated interval.")
        }
        return StudyErrorSummary(count: errors.count, rms: errors.rms, maximum: errors.scale)
    }
}

struct StudyComparison: Identifiable {
    enum Source: String {
        case measured = "Measured baseline"
        case observed = "Recorded channel"
        case external = "Imported reference"
        case training = "Calibration readings"
        case holdout = "Held-out readings"
        case reference = "Model reference"
        case refined = "Half-step solution"
    }
    let run: Int
    let setting: Double
    let signal: SignalSpec
    let source: Source
    let sourceName: String
    let prediction: StudyCurve
    let other: StudyCurve
    let policy: StudySamplingPolicy
    let origin: StudyTraceSource?
    let loggerOrigin: Double?
    let loggerOffset: Int?
    var id: String { "\(run)/\(source.rawValue)/\(signal.id)" }
    func loggerReading(at index: Int) -> Int? {
        origin?.loggerReading(at: index) ?? loggerOffset.map { $0 + index + 1 }
    }
    var designName: String { run == 0 ? "Baseline" : "Alternative \(run)" }

    struct Detail {
        let rows: [StudyDifferenceSample]
        let worst: Int
        let summary: StudyErrorSummary
        let excluded: Int

        func nearest(_ time: Double) -> Int {
            var lo = 0, hi = rows.count
            while lo < hi {
                let mid = lo + (hi - lo) / 2
                if rows[mid].time < time { lo = mid + 1 } else { hi = mid }
            }
            if lo == 0 { return 0 }
            if lo == rows.count { return lo - 1 }
            return time - rows[lo-1].time <= rows[lo].time - time ? lo-1 : lo
        }
    }
    func detail() throws -> Detail {
        var rows = [StudyDifferenceSample](), worst = 0
        rows.reserveCapacity(other.time.count)
        let summary = try prediction.aligned(to: other, using: policy) { sample in
            if !rows.isEmpty && abs(sample.error) > abs(rows[worst].error) { worst = rows.count }
            rows.append(sample)
        }
        return Detail(rows: rows, worst: worst, summary: summary, excluded: (origin?.sweepRecordingReadings ?? other.time.count) - rows.count)
    }
}

extension NetworkProject {
    func samplingPolicy(for id: String) -> StudySamplingPolicy {
        nodes.contains { $0.id == id && $0.capacity == nil && $0.input != nil } ? .exact : .linear
    }
}

extension DesignStudy {
    var primarySignalID: String { network == nil ? "q:" + channel : channel }

    func samplingPolicy(for id: String) -> StudySamplingPolicy {
        if let network {
            return network.samplingPolicy(for: id)
        } else {
            if id.hasPrefix("u:") { return .control }
            if id == "contact:peak" { return .exact }
        }
        return .linear
    }
    func comparisons() -> [StudyComparison] {
        let primaryID = primarySignalID
        let primary = availableSignals().first(where: { $0.id == primaryID })
            ?? SignalSpec(id: primaryID, label: channel, unit: unit)
        var choices = [StudyComparison]()
        for (i, run) in runs.enumerated() {
            func add(_ source: StudyComparison.Source, _ other: StudyCurve?, _ name: String? = nil,
                     signal: SignalSpec = primary, predicted: StudyCurve? = nil, loggerOffset: Int? = nil, origin: StudyTraceSource? = nil) {
                if let other {
                    choices.append(StudyComparison(run: i, setting: run.setting, signal: signal, source: source,
                                                   sourceName: origin.map { $0.file + " · " + $0.signalColumn } ?? name ?? source.rawValue,
                                                   prediction: predicted ?? run.curve, other: other, policy: samplingPolicy(for: signal.id),
                                                   origin: origin, loggerOrigin: origin?.timeOffset ?? (loggerOffset == nil ? nil : thermalFit?.timeOrigin),
                                                   loggerOffset: origin?.skippedReadings ?? loggerOffset))
                }
            }
            if i == 0 {
                add(.measured, measurement, measurementName, origin: measurementSource)
                add(.external, externalReference, referenceName, origin: referenceSource)
                add(.holdout, thermalFit?.holdout, thermalFit?.source, loggerOffset: thermalFit?.training.time.count, origin: thermalFit?.holdoutSource)
                add(.training, thermalFit?.training, thermalFit?.source, loggerOffset: 0, origin: thermalFit?.trainingSource)
            }
            if i == 0 || observationSources?[primary.id]?.sweepRecordingReadings != nil {
                add(.observed, observations?[primary.id], origin: observationSources?[primary.id])
            }
            add(.reference, run.reference)
            add(.refined, run.refined)
            for channel in run.signals ?? [] where channel.signal.id != primary.id {
                let predicted = StudyCurve(time: run.curve.time, value: channel.values)
                if i == 0 || observationSources?[channel.signal.id]?.sweepRecordingReadings != nil {
                    add(.observed, observations?[channel.signal.id], signal: channel.signal, predicted: predicted, origin: observationSources?[channel.signal.id])
                }
                if let refined = run.refined, let values = channel.refined {
                    add(.refined, StudyCurve(time: refined.time, value: values), signal: channel.signal, predicted: predicted)
                }
            }
        }
        return choices
    }
}

struct StudyTolerance: Codable, Equatable {
    let maximum: Double
    let unit: String

    func exceeds(_ error: Double) -> Bool { abs(error) > maximum }
}

struct StudyToleranceResult: Encodable {
    struct Reading: Encodable {
        let time: Double, prediction: Double, observation: Double, signedError: Double
        let lowerFrame: Int, upperFrame: Int, referenceReading: Int, loggerReading: Int?
        let loggerTimeSeconds: Double?

        init(_ row: StudyDifferenceSample, loggerReading: Int?, loggerTimeSeconds: Double?) {
            time = row.time; prediction = row.prediction; observation = row.observation
            signedError = row.error; lowerFrame = row.lowerFrame; upperFrame = row.upperFrame
            referenceReading = row.observationIndex + 1
            self.loggerReading = loggerReading
            self.loggerTimeSeconds = loggerTimeSeconds
        }
    }

    let run: Int, setting: Double?, signal: SignalSpec, limit: Double
    let source: String?, sourceName: String?, sourceSHA256: String?, sampling: String?
    var compared = 0, excluded = 0, outside = 0
    var firstOutside: Reading?, worstOutside: Reading?
    var status = "insufficient"

    mutating func observe(_ sample: StudyDifferenceSample, loggerReading: @autoclosure () -> Int?,
                          loggerTimeSeconds: @autoclosure () -> Double?) {
        guard abs(sample.error) > limit else { return }
        outside += 1
        let newWorst = worstOutside.map { abs(sample.error) > abs($0.signedError) } ?? true
        if firstOutside == nil || newWorst {
            let reading = Reading(sample, loggerReading: loggerReading(), loggerTimeSeconds: loggerTimeSeconds())
            if firstOutside == nil { firstOutside = reading }
            if newWorst { worstOutside = reading }
        }
    }

    mutating func finish(compared: Int, inputCount: Int) {
        self.compared = compared
        excluded = inputCount - compared
        if outside > 0 { status = "outside" }
        else if compared >= 2 { status = "within" }
    }
}

extension StudyComparison {
    func check(_ rule: StudyTolerance, setting: Double?) throws -> StudyToleranceResult {
        var row = StudyToleranceResult(run: run, setting: setting, signal: signal, limit: rule.maximum,
                                       source: source.rawValue, sourceName: sourceName,
                                       sourceSHA256: origin?.sha256, sampling: policy.rawValue)
        let summary = try prediction.aligned(to: other, using: policy, requireOverlap: false) { sample in
            row.observe(sample, loggerReading: loggerReading(at: sample.observationIndex),
                        loggerTimeSeconds: loggerOrigin.map { $0 + sample.time })
        }
        row.finish(compared: summary.count, inputCount: origin?.sweepRecordingReadings ?? other.time.count)
        return row
    }
}

extension DesignStudy {
    func toleranceResults(recordingsOnly: Bool = false) throws -> [StudyToleranceResult] {
        guard let limits = errorTolerances, !limits.isEmpty else {
            throw NetworkError("Set an absolute error limit for at least one signal.")
        }
        guard !runs.isEmpty else { throw NetworkError("Run the study before checking error limits.") }
        let comparisons = comparisons().filter { comparison in
            if !recordingsOnly { return true }
            switch comparison.source {
            case .observed, .measured, .training, .holdout: return true
            case .external, .reference, .refined: return false
            }
        }
        let signals = availableSignals().filter { limits[$0.id] != nil }
        var results = [StudyToleranceResult]()
        for (i, run) in runs.enumerated() {
            for signal in signals {
                guard let rule = limits[signal.id] else { continue }
                let sources = comparisons.filter { $0.run == i && $0.signal.id == signal.id }
                if sources.isEmpty {
                    results.append(StudyToleranceResult(run: i, setting: run.setting, signal: signal, limit: rule.maximum,
                                                        source: nil, sourceName: nil, sourceSHA256: nil, sampling: nil))
                }
                for comparison in sources {
                    results.append(try comparison.check(rule, setting: run.setting))
                }
            }
        }
        return results
    }
}

struct RecordingScore: Encodable, Identifiable {
    let id: String
    let run: Int
    let setting: Double
    let signalID: String
    let unit: String
    let count: Int
    let excluded: Int
    let rms: Double
    let maximum: Double
    let worstTime: Double
    let loggerReading: Int

    struct Window: Encodable {
        let count: Int
        let rms: Double?
        fileprivate init(_ errors: ErrorAccumulator) {
            count = errors.count
            rms = errors.count >= 2 ? errors.rms : nil
        }
    }
    let fitThrough: Double?
    let fit: Window?
    let holdout: Window?

    init(_ comparison: StudyComparison, fitThrough: Double?) throws {
        guard let origin = comparison.origin, let total = origin.sweepRecordingReadings else {
            throw NetworkError("Choose a recording for comparison across settings.")
        }
        var worst: StudyDifferenceSample?
        var early = ErrorAccumulator(), later = ErrorAccumulator()
        let summary = try comparison.prediction.aligned(to: comparison.other, using: comparison.policy) { sample in
            if worst.map({ abs(sample.error) > abs($0.error) }) ?? true { worst = sample }
            if let fitThrough {
                if sample.time <= fitThrough { early.add(abs(sample.error)) } else { later.add(abs(sample.error)) }
            }
        }
        guard let worst else { throw NetworkError("No overlapping readings.") }
        self.fitThrough = fitThrough
        fit = fitThrough.map { _ in Window(early) }
        holdout = fitThrough.map { _ in Window(later) }
        id = comparison.id
        run = comparison.run
        setting = comparison.setting
        signalID = comparison.signal.id
        unit = comparison.signal.unit
        count = summary.count
        excluded = total - summary.count
        rms = summary.rms
        maximum = summary.maximum
        worstTime = worst.time
        loggerReading = origin.loggerReading(at: worst.observationIndex)
    }
}

extension DesignStudy {
    var hasRecordingSweep: Bool {
        observationSources?.values.contains { $0.sweepRecordingReadings != nil } == true
    }

    func recordingTargets() -> [StudyComparison] {
        comparisons().filter { $0.source == .observed && $0.origin?.sweepRecordingReadings != nil }
    }
}

extension Array where Element == StudyComparison {
    /// Rank within each signal so physical units and independent sensor channels stay separate.
    func recordingScores(fitThrough: Double? = nil) throws -> [RecordingScore] {
        if let t = fitThrough {
            guard t.isFinite, t >= 0, let end = first?.prediction.time.last, t < end else {
                throw NetworkError("Choose a fit end time inside the simulated interval.")
            }
        }
        return try map { try RecordingScore($0, fitThrough: fitThrough) }.sorted {
            if $0.signalID != $1.signalID { return $0.signalID < $1.signalID }
            let a = fitThrough == nil ? $0.rms : $0.fit?.rms ?? .infinity
            let b = fitThrough == nil ? $1.rms : $1.fit?.rms ?? .infinity
            if a != b { return a < b }
            return $0.run < $1.run
        }
    }
}
