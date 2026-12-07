import Foundation
import CryptoKit

/// A network measurement is scored on its acquisition clock. Each node keeps its own physical unit.
struct NetworkMeasurement {
    struct Channel: Encodable, Identifiable {
        let nodeID: String, name: String, unit: String, sourceColumn: String, sampling: String
        let readings: Int, excluded: Int, lowerFrame: Int, upperFrame: Int, nearestFrame: Int
        let rms: Double, time: Double, prediction: Double, measurement: Double, signedError: Double
        var id: String { nodeID }
    }
    struct Report: Encodable {
        let file: String, sha256: String, timeColumn: String
        let model: NetworkProject, modelSHA256: String
        let ignoredColumns: [String], channels: [Channel]
        func json() throws -> Data {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            return try encoder.encode(self)
        }
    }
    let report: Report
    let inputReadings: Int
    let firstCoveredReading: Int
    let observations: [String:StudyCurve]
    let summaries: [String:StudyErrorSummary]

    func makeStudy(primary: String) throws -> DesignStudy {
        let measured = report.channels
        guard measured.contains(where: { $0.nodeID == primary }) else {
            throw NetworkError("Choose a measured node for the comparison.")
        }
        var study = try DesignStudy.make(report.model, channel: primary).upgrading()
        study.selectedSignals = measured.map(\.nodeID).filter { $0 != primary }
        study.question = "Which " + study.parameter + " best reproduces " + report.file + "?"
        study.evaluateLimit = false
        study.observations = observations
        study.observationSources = Dictionary(uniqueKeysWithValues: measured.map { channel in
            (channel.nodeID, StudyTraceSource(file: report.file, sha256: report.sha256, timeColumn: report.timeColumn,
                                               signalColumn: channel.sourceColumn, timeOffset: 0,
                                               skippedReadings: firstCoveredReading, sweepRecordingReadings: inputReadings))
        })
        try study.validate()
        return study
    }

    private static func fields(_ header: String) -> (name: String, unit: String?) {
        let opening: Character
        switch header.last {
        case ")": opening = "("
        case "]": opening = "["
        default: return (header, nil)
        }
        guard let i = header.lastIndex(of: opening) else { return (header, nil) }
        return (header[..<i].trimmingCharacters(in: .whitespaces),
                String(header[header.index(after: i)..<header.index(before: header.endIndex)]))
    }

    struct Input {
        let file: String
        let data: Data
        init(_ url: URL) throws {
            guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 8 << 20 else {
                throw NetworkError("Choose a CSV file below 8 MiB.")
            }
            file = url.lastPathComponent
            data = try Data(contentsOf: url)
        }
    }

    init(trace: NetworkTrace, url: URL) throws {
        try self.init(trace: trace, input: Input(url))
    }

    init(trace: NetworkTrace, input: Input) throws {
        let csv = try StudyCSV(data: input.data)
        let fields = csv.headers.map(Self.fields)
        let clocks = fields.indices.filter {
            ["time", "t"].contains(fields[$0].name.lowercased()) && ["s", "ms"].contains(fields[$0].unit)
        }
        guard clocks.count == 1, let clock = clocks.first else {
            throw NetworkError("Include one time column labelled time (s) or time (ms).")
        }
        let model = trace.project
        let grid = trace.rows.indices.map(trace.time)
        let times = try csv.numericColumn(csv.headers[clock]).map { sample -> Double in
            let t = fields[clock].unit == "ms" ? sample / 1000 : sample
            // Changing time units may move an output time by a few floating-point spacings.
            if t >= 0 && t <= model.duration {
                let nearest = Int((t / model.duration * Double(model.steps)).rounded())
                let outputTime = grid[nearest]
                if abs(t - outputTime) <= 4 * max(t.ulp, outputTime.ulp) { return outputTime }
            }
            return t
        }
        guard times.count >= 2 && zip(times,times.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw NetworkError("Measurement timestamps must increase strictly.")
        }
        let covered = times.indices.filter { times[$0] >= 0 && times[$0] <= model.duration }
        guard covered.count >= 2 else { throw NetworkError("At least two readings must fall inside the simulation.") }
        inputReadings = times.count
        firstCoveredReading = covered[0]
        let observedTime = covered.map { times[$0] }
        var channels = [Channel](), curves = [String: StudyCurve](), ignored = [String]()
        for column in fields.indices where column != clock {
            let field = fields[column]
            let matches = model.nodes.indices.filter { model.nodes[$0].id == field.name || model.nodes[$0].name == field.name }
            guard let i = matches.first else { ignored.append(csv.headers[column]); continue }
            let node = model.nodes[i], domain = node.domain ?? model.domain
            guard matches.count == 1, curves[node.id] == nil else {
                throw NetworkError("Ambiguous measurement column for " + field.name + ". Use one distinct node name or ID per signal.")
            }
            let values = try csv.numericColumn(csv.headers[column])
            let observed: [Double]
            switch (domain, field.unit) {
            case (.thermal, "°C"), (.electrical, "V"): observed = covered.map { values[$0] }
            case (.thermal, "K"): observed = covered.map { values[$0] - 273.15 }
            case (.electrical, "mV"): observed = covered.map { values[$0] / 1000 }
            default: throw NetworkError("Label " + field.name + (domain == .thermal ? " in °C or K." : " in V or mV."))
            }
            let curve = StudyCurve(time: observedTime, value: observed)
            let predicted = StudyCurve(time: grid, value: trace.rows.map { $0[i] })
            var worst: StudyDifferenceSample?
            let summary = try predicted.aligned(to: curve, using: model.samplingPolicy(for: node.id)) { reading in
                if worst == nil || abs(reading.error) > abs(worst!.error) { worst = reading }
            }
            guard let peak = worst else { throw NetworkError("No matching readings for " + node.name) }
            let nearest = peak.time - grid[peak.lowerFrame] <= grid[peak.upperFrame] - peak.time ? peak.lowerFrame : peak.upperFrame
            channels.append(Channel(nodeID: node.id, name: node.name, unit: domain.unit, sourceColumn: csv.headers[column],
                                    sampling: model.samplingPolicy(for: node.id).rawValue,
                                    readings: summary.count, excluded: times.count - summary.count, lowerFrame: peak.lowerFrame,
                                    upperFrame: peak.upperFrame, nearestFrame: nearest, rms: summary.rms, time: peak.time,
                                    prediction: peak.prediction, measurement: peak.observation, signedError: peak.error))
            curves[node.id] = curve
        }
        guard !channels.isEmpty else {
            throw NetworkError("Use a node name or ID with its unit, such as " + model.nodes[0].name +
                               " (" + (model.nodes[0].domain ?? model.domain).unit + ").")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let modelDigest = SHA256.hash(data: try encoder.encode(model)).map { String(format:"%02x",$0) }.joined()
        report = Report(file: input.file, sha256: csv.sha256, timeColumn: csv.headers[clock],
                        model: model, modelSHA256: modelDigest,
                        ignoredColumns: ignored, channels: channels)
        observations = curves
        summaries = Dictionary(uniqueKeysWithValues: channels.map {
            ($0.nodeID, StudyErrorSummary(count:$0.readings, rms:$0.rms, maximum:abs($0.signedError)))
        })
    }
}
