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

enum StudySamplingPolicy: String {
    case linear = "Linear interpolation"
    case control = "Command held through control interval"
    case exact = "Matching output times only"
}

extension StudyCurve {
    /// Compare at observation times, retaining the bracketing frames and never extrapolating.
    func aligned(to other: Self, using policy: StudySamplingPolicy = .linear, visit: (StudyDifferenceSample) throws -> Void) throws -> StudyErrorSummary {
        try validate()
        try other.validate()
        var left = 0, count = 0
        var scale = 0.0, sumSquares = 0.0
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
            if magnitude > scale {
                let ratio = scale / magnitude
                sumSquares = 1 + sumSquares * ratio * ratio
                scale = magnitude
            } else if scale > 0 {
                let ratio = magnitude / scale
                sumSquares += ratio * ratio
            }
            count += 1
            try visit(sample)
        }
        guard count >= 2 else {
            throw NetworkError(policy == .exact ? "At least two readings must match recorded output times for this signal." :
                               "At least two reference samples must overlap the simulated interval.")
        }
        return StudyErrorSummary(count: count, rms: scale * sqrt(min(1, sumSquares / Double(count))), maximum: scale)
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
        return Detail(rows: rows, worst: worst, summary: summary, excluded: other.time.count - rows.count)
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
                add(.observed, observations?[primary.id], origin: observationSources?[primary.id])
                add(.holdout, thermalFit?.holdout, thermalFit?.source, loggerOffset: thermalFit?.training.time.count)
                add(.training, thermalFit?.training, thermalFit?.source, loggerOffset: 0)
            }
            add(.reference, run.reference)
            add(.refined, run.refined)
            for channel in run.signals ?? [] where channel.signal.id != primary.id {
                let predicted = StudyCurve(time: run.curve.time, value: channel.values)
                if i == 0 {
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
