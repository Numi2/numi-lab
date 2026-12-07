import Foundation
import CryptoKit

/// A saved measurement keeps the original CSV and its mapping outside the physics model.
struct NetworkDocument {
    let model: NetworkProject
    let recording: NetworkMeasurement.Attachment?

    private struct Measured: Encodable {
        let format: String
        let model: NetworkProject
        let recording: NetworkMeasurement.Attachment
    }
    private static let format = "numi.measured-network.v1"

    static func read(_ url: URL) throws -> Self {
        if NumiSPICE.extensions.contains(url.pathExtension.lowercased()) {
            return try Self(model: NumiSPICE.read(url), recording: nil)
        }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url, options: .mappedIfSafe))
    }

    func save(_ url: URL) throws {
        guard let recording else { return try model.save(url) }
        try model.validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(Measured(format: Self.format, model: model, recording: recording))
        try data.write(to: url, options: .atomic)
    }
}

extension NetworkDocument: Decodable {
    private enum CodingKeys: String, CodingKey { case format, model, recording }

    init(from decoder: Decoder) throws {
        let keys = try decoder.container(keyedBy: CodingKeys.self)
        if keys.contains(.format) {
            let format = try keys.decode(String.self, forKey: .format)
            guard format == Self.format else { throw NetworkError("Unknown network document format: " + format) }
            model = try keys.decode(NetworkProject.self, forKey: .model)
            recording = try keys.decode(NetworkMeasurement.Attachment.self, forKey: .recording)
            try recording?.validateIdentity()
        } else {
            model = try NetworkProject(from: decoder)
            recording = nil
        }
        try model.validate()
    }
}

/// A network measurement is scored on its acquisition clock. Each node keeps its own physical unit.
struct NetworkMeasurement {
    struct Channel: Encodable, Identifiable {
        let nodeID: String, name: String, unit: String, sourceColumn: String, sampling: String
        let missingInInterval: Int, outsideInterval: Int
        let readings: Int, excluded: Int, lowerFrame: Int, upperFrame: Int, nearestFrame: Int
        let loggerReading: Int, loggerTime: Double, loggerValue: Double
        let rms: Double, time: Double, prediction: Double, measurement: Double, signedError: Double
        var id: String { nodeID }
    }
    struct Report: Encodable {
        let file: String, sha256: String, timeColumn: String
        let mapping: Mapping, timeOffsetSeconds: Double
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
    private let loggerRows: [String:[Int]]
    let observations: [String:StudyCurve]
    let summaries: [String:StudyErrorSummary]
    let limitResults: [StudyToleranceResult]

    private var sources: [String:StudyTraceSource] {
        Dictionary(uniqueKeysWithValues: report.channels.map { channel in
            var source = StudyTraceSource(file: report.file, sha256: report.sha256, timeColumn: report.timeColumn,
                                          signalColumn: channel.sourceColumn, timeOffset: report.timeOffsetSeconds,
                                          skippedReadings: 0, sweepRecordingReadings: inputReadings,
                                          timeUnit: report.mapping.timeUnit, signalUnit: report.mapping.signals[channel.nodeID]?.unit,
                                          timeZero: report.mapping.zero)
            source.setLoggerReadings(loggerRows[channel.nodeID]!)
            return (channel.nodeID, source)
        })
    }

    func comparisons(trace: NetworkTrace) -> [StudyComparison] {
        let grid = trace.rows.indices.map(trace.time)
        let origins = sources
        return report.channels.compactMap { channel in
            guard let index = trace.project.nodes.firstIndex(where: { $0.id == channel.nodeID }),
                  let curve = observations[channel.nodeID], let origin = origins[channel.nodeID] else { return nil }
            return StudyComparison(run: 0, setting: 0, signal: SignalSpec(id: channel.nodeID, label: channel.name, unit: channel.unit),
                                   source: .observed, sourceName: origin.file + " · " + origin.signalColumn,
                                   prediction: StudyCurve(time: grid, value: trace.rows.map { $0[index] }), other: curve,
                                   policy: trace.project.samplingPolicy(for: channel.nodeID), origin: origin,
                                   loggerOrigin: origin.timeOffset, loggerOffset: origin.skippedReadings)
        }
    }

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
        study.observationSources = sources
        try study.validate()
        return study
    }

    static func fields(_ header: String) -> (name: String, unit: String?) {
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

    struct Mapping: Codable, Equatable {
        struct Signal: Codable, Equatable { var column: String, unit: String }
        var timeColumn: String, timeUnit: String
        var zero: StudyTimeZero
        var signals: [String:Signal]

        static func units(for node: NetworkProject.Node, in model: NetworkProject) -> [String] {
            (node.domain ?? model.domain) == .thermal ? ["°C", "K"] : ["V", "mV"]
        }

        static func automatic(_ csv: StudyCSV, model: NetworkProject) throws -> Self {
            let fields = csv.headers.map(NetworkMeasurement.fields)
            let clocks = fields.indices.filter {
                ["time", "t"].contains(fields[$0].name.lowercased()) && ["s", "ms"].contains(fields[$0].unit)
            }
            guard clocks.count == 1, let clock = clocks.first else {
                throw NetworkError("Include one time column labelled time (s) or time (ms), or choose a column setup.")
            }
            var result = Self(timeColumn: csv.headers[clock], timeUnit: fields[clock].unit!,
                              zero: .recorded, signals: [:])
            for i in fields.indices where i != clock {
                let matches = model.nodes.filter { $0.id == fields[i].name || $0.name == fields[i].name }
                guard let node = matches.first else { continue }
                guard matches.count == 1, result.signals[node.id] == nil else {
                    throw NetworkError("Ambiguous measurement column for " + fields[i].name + ".")
                }
                result.signals[node.id] = Signal(column: csv.headers[i], unit: fields[i].unit ?? "")
            }
            try result.validate(headers: csv.headers, model: model)
            return result
        }

        func validate(headers: [String], model: NetworkProject) throws {
            guard headers.contains(timeColumn), ["ms", "s"].contains(timeUnit) else {
                throw NetworkError("Choose a time column and its unit in seconds or milliseconds.")
            }
            guard !signals.isEmpty else { throw NetworkError("Choose a recorded signal for at least one model node.") }
            var used: Set<String> = [timeColumn]
            // Explicit unit labels on an instrument must agree even when the unit is unsupported.
            let known = ["s", "ms", "µs", "us", "ns", "min", "minutes", "h", "V", "mV", "µV", "kV",
                         "A", "mA", "W", "mW", "°C", "°F", "K", "N", "Pa", "m", "mm", "%"]
            func checkHeader(_ title: String, unit: String) throws {
                if let label = NetworkMeasurement.fields(title).unit, known.contains(label), label != unit {
                    throw NetworkError(title + " is labelled in " + label + ". Check the selected unit.")
                }
            }
            try checkHeader(timeColumn, unit: timeUnit)
            for (id, signal) in signals {
                guard let node = model.nodes.first(where: { $0.id == id }), headers.contains(signal.column) else {
                    throw NetworkError("Column setup refers to a missing model node or recording column: " + id + " / " + signal.column)
                }
                guard used.insert(signal.column).inserted else { throw NetworkError("Use each recording column once: " + signal.column) }
                let units = Self.units(for: node, in: model)
                guard units.contains(signal.unit) else {
                    throw NetworkError("Choose the unit of " + signal.column + " for " + node.name + ": " + units.joined(separator: " or ") + ".")
                }
                try checkHeader(signal.column, unit: signal.unit)
            }
        }

        static func read(_ url: URL) throws -> Self {
            guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 8 << 20 else {
                throw NetworkError("Choose a column setup or comparison report below 8 MiB.")
            }
            struct SavedReport: Decodable { let mapping: Mapping }
            let data = try Data(contentsOf: url), decoder = JSONDecoder()
            if let saved = try? decoder.decode(SavedReport.self, from: data) { return saved.mapping }
            return try decoder.decode(Self.self, from: data)
        }

        static func takingOption(from args: inout [String]) throws -> Self? {
            guard let index = args.firstIndex(of: "--mapping") else { return nil }
            guard index == args.count - 2 else { throw NetworkError("Place --mapping and the column setup file last.") }
            let file = URL(fileURLWithPath: args[index + 1])
            args.removeLast(2)
            return try read(file)
        }
    }

    struct Attachment: Codable, Equatable {
        let file: String
        let sha256: String
        let data: Data
        let mapping: Mapping
        var errorTolerances: [String:StudyTolerance]?

        init(_ input: Input, mapping: Mapping) {
            file = input.file
            sha256 = input.csv.sha256
            data = input.csv.data
            self.mapping = mapping
        }

        func validateIdentity() throws {
            for (id, rule) in errorTolerances ?? [:] {
                let sourceUnit = mapping.signals[id]?.unit
                let matches = (rule.unit == "V" && (sourceUnit == "V" || sourceUnit == "mV"))
                           || (rule.unit == "°C" && (sourceUnit == "°C" || sourceUnit == "K"))
                guard rule.maximum.isFinite, rule.maximum >= 0, matches else {
                    throw NetworkError("Invalid recording error limit or unit for " + id + ".")
                }
            }
            guard !file.isEmpty, !file.contains("/"), data.count <= 8 << 20 else {
                throw NetworkError("Invalid embedded sensor recording.")
            }
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            guard digest == sha256 else { throw NetworkError("The embedded sensor CSV failed its checksum.") }
        }

        func export(to url: URL) throws {
            try validateIdentity()
            try data.write(to: url, options: .atomic)
        }

        func input() throws -> Input {
            let csv = try StudyCSV(data: data)
            guard csv.sha256 == sha256 else { throw NetworkError("The embedded sensor CSV failed its checksum.") }
            return Input(file: file, csv: csv, mapping: mapping)
        }
    }

    struct Input {
        let file: String, csv: StudyCSV
        var mapping: Mapping?
        init(file: String, csv: StudyCSV, mapping: Mapping) {
            self.file = file
            self.csv = csv
            self.mapping = mapping
        }
        init(_ url: URL, mapping: Mapping? = nil) throws {
            file = url.lastPathComponent
            csv = try StudyCSV(url)
            self.mapping = mapping
        }
    }

    init(trace: NetworkTrace, url: URL, mapping: Mapping? = nil) throws {
        try self.init(trace: trace, input: Input(url, mapping: mapping))
    }

    init(trace: NetworkTrace, input: Input, errorLimits: [String:StudyTolerance] = [:]) throws {
        let csv = input.csv, model = trace.project
        let mapping = try input.mapping ?? Mapping.automatic(csv, model: model)
        try mapping.validate(headers: csv.headers, model: model)
        let rawTimes = try csv.numericColumn(mapping.timeColumn)
        let origin = mapping.zero == .firstReading ? rawTimes.first ?? 0 : 0
        let scale = mapping.timeUnit == "ms" ? 1000.0 : 1.0
        let grid = trace.rows.indices.map(trace.time)
        let times = rawTimes.map { sample -> Double in
            let t = (sample - origin) / scale
            // Changing time units may move an output time by a few floating-point spacings.
            if t >= 0 && t <= model.duration {
                let nearest = Int((t / model.duration * Double(model.steps)).rounded())
                let outputTime = grid[nearest]
                if abs(t - outputTime) <= 4 * max(t.ulp, outputTime.ulp) { return outputTime }
            }
            return t
        }
        guard times.count >= 2 && times.allSatisfy(\.isFinite) && zip(times,times.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw NetworkError("Measurement timestamps must increase strictly.")
        }
        let covered = times.indices.filter { times[$0] >= 0 && times[$0] <= model.duration }
        let requireOverlap = errorLimits.isEmpty
        guard !requireOverlap || covered.count >= 2 else { throw NetworkError("At least two readings must fall inside the simulation.") }
        inputReadings = times.count
        var rowsByNode = [String:[Int]]()
        var checked = [StudyToleranceResult]()
        var channels = [Channel](), curves = [String: StudyCurve](), ignored = [String]()
        let byColumn = Dictionary(uniqueKeysWithValues: mapping.signals.map { ($0.value.column, $0.key) })
        for column in csv.headers where column != mapping.timeColumn {
            guard let id = byColumn[column], let signal = mapping.signals[id],
                  let i = model.nodes.firstIndex(where: { $0.id == id }) else { ignored.append(column); continue }
            let node = model.nodes[i], domain = node.domain ?? model.domain
            let samples = try csv.readings(in: column, allowBlank: true)
            let indices = covered.filter { samples[$0] != nil }
            guard !requireOverlap || indices.count >= 2 else {
                throw NetworkError("Column " + column + " needs at least two sensor readings inside the simulation.")
            }
            let values = indices.map { samples[$0]! }
            let observed: [Double]
            switch (domain, signal.unit) {
            case (.thermal, "°C"), (.electrical, "V"): observed = values
            case (.thermal, "K"): observed = values.map { $0 - 273.15 }
            case (.electrical, "mV"): observed = values.map { $0 / 1000 }
            default: throw NetworkError("Label " + column + (domain == .thermal ? " in °C or K." : " in V or mV."))
            }
            let curve = StudyCurve(time: indices.map { times[$0] }, value: observed)
            let predicted = StudyCurve(time: grid, value: trace.rows.map { $0[i] })
            let policy = model.samplingPolicy(for: node.id)
            var limit = errorLimits[node.id].map { rule in
                StudyToleranceResult(run: 0, setting: nil, signal: SignalSpec(id: node.id, label: node.name, unit: domain.unit),
                                     limit: rule.maximum, source: StudyComparison.Source.observed.rawValue,
                                     sourceName: input.file + " · " + column, sourceSHA256: csv.sha256, sampling: policy.rawValue)
            }
            var worst: StudyDifferenceSample?
            let summary = try predicted.aligned(to: curve, using: policy, requireOverlap: requireOverlap) { reading in
                limit?.observe(reading, loggerReading: indices[reading.observationIndex] + 1,
                               loggerTimeSeconds: origin / scale + reading.time)
                if worst == nil || abs(reading.error) > abs(worst!.error) { worst = reading }
            }
            if var limit {
                limit.finish(compared: summary.count, inputCount: times.count)
                checked.append(limit)
            }
            guard let peak = worst else {
                if !requireOverlap { continue }
                throw NetworkError("No matching readings for " + node.name)
            }
            let nearest = peak.time - grid[peak.lowerFrame] <= grid[peak.upperFrame] - peak.time ? peak.lowerFrame : peak.upperFrame
            channels.append(Channel(nodeID: node.id, name: node.name, unit: domain.unit, sourceColumn: column,
                                    sampling: model.samplingPolicy(for: node.id).rawValue,
                                    missingInInterval: covered.count - indices.count, outsideInterval: times.count - covered.count,
                                    readings: summary.count, excluded: times.count - summary.count, lowerFrame: peak.lowerFrame,
                                    upperFrame: peak.upperFrame, nearestFrame: nearest,
                                    loggerReading: indices[peak.observationIndex] + 1, loggerTime: rawTimes[indices[peak.observationIndex]],
                                    loggerValue: values[peak.observationIndex], rms: summary.rms, time: peak.time,
                                    prediction: peak.prediction, measurement: peak.observation, signedError: peak.error))
            curves[node.id] = curve
            rowsByNode[node.id] = indices.map { $0 + 1 }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let modelDigest = SHA256.hash(data: try encoder.encode(model)).map { String(format:"%02x",$0) }.joined()
        report = Report(file: input.file, sha256: csv.sha256, timeColumn: mapping.timeColumn,
                        mapping: mapping, timeOffsetSeconds: origin / scale,
                        model: model, modelSHA256: modelDigest,
                        ignoredColumns: ignored, channels: channels)
        limitResults = checked
        loggerRows = rowsByNode
        observations = curves
        summaries = Dictionary(uniqueKeysWithValues: channels.map {
            ($0.nodeID, StudyErrorSummary(count:$0.readings, rms:$0.rms, maximum:abs($0.signedError)))
        })
    }
}
