import AppKit
import Foundation
import UniformTypeIdentifiers

/// Long-form output keeps measured, refined and simulated traces on their original clocks.
private struct ResultTrace {
    let run: String
    let setting: Double?
    let source: String
    let signal: String
    let unit: String
    let curve: StudyCurve
}

enum NumiResultsCSV {
    @MainActor static func choose(_ name: String) -> URL? {
        let panel = NSSavePanel()
        panel.title = "Export results"
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = name + ".csv"
        return panel.runModal() == .OK ? panel.url : nil
    }

    private static func field(_ text: String) -> String {
        "\"" + text.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }

    private static func write(to url: URL, header: String,
                              rows: (_ append: (String) throws -> Void) throws -> Void) throws {
        guard url.pathExtension.lowercased() == "csv" else { throw NetworkError("Choose a .csv output file.") }
        let files = FileManager.default
        let temp = url.deletingLastPathComponent().appending(path: "." + UUID().uuidString)
        defer { try? files.removeItem(at: temp) }
        try Data((header + "\n").utf8).write(to: temp)
        let handle = try FileHandle(forWritingTo: temp)
        do {
            try handle.seekToEnd()
            var buffer = Data()
            try rows { line in
                buffer.append(contentsOf: line.utf8)
                if buffer.count >= 65536 {
                    try handle.write(contentsOf: buffer)
                    buffer.removeAll(keepingCapacity: true)
                }
            }
            try handle.write(contentsOf: buffer)
            try handle.close()
        } catch {
            try? handle.close()
            throw error
        }
        if files.fileExists(atPath: url.path) {
            let info = try url.resourceValues(forKeys: [.isRegularFileKey])
            guard info.isRegularFile == true else { throw NetworkError("Choose a regular CSV file.") }
            _ = try files.replaceItemAt(url, withItemAt: temp)
        } else {
            try files.moveItem(at: temp, to: url)
        }
    }

    private static func write(_ traces: [ResultTrace], to url: URL) throws {
        guard !traces.isEmpty else { throw NetworkError("Run the comparison before exporting.") }
        try write(to: url, header: "run,parameter_value,source,signal,unit,time_s,value") { append in
            for trace in traces {
                try trace.curve.validate()
                let prefix = [field(trace.run), trace.setting.map { String($0) } ?? "", field(trace.source),
                              field(trace.signal), field(trace.unit)].joined(separator: ",") + ","
                for (time, value) in zip(trace.curve.time, trace.curve.value) {
                    try append("\(prefix)\(time),\(value)\n")
                }
            }
        }
    }

    static func exportComparisons(_ comparisons: [StudyComparison], to url: URL) throws {
        guard !comparisons.isEmpty else { throw NetworkError("Run the study and add a measurement or reference trace.") }
        let header = "run,parameter_value,signal,unit,comparison,source_name,sampling,trace_reading,logger_reading,logger_time_s,time_s,prediction,comparison_value,prediction_minus_comparison,lower_frame,upper_frame"
        try write(to: url, header: header) { append in
            for comparison in comparisons {
                let prefix = [field(comparison.designName), String(comparison.setting), field(comparison.signal.id),
                              field(comparison.signal.unit), field(comparison.source.rawValue),
                              field(comparison.sourceName), field(comparison.policy.rawValue)].joined(separator: ",") + ","
                _ = try comparison.prediction.aligned(to: comparison.other, using: comparison.policy) { sample in
                    let loggerReading = comparison.loggerReading(at: sample.observationIndex).map { String($0) } ?? ""
                    let loggerTime = comparison.loggerOrigin.map { String($0 + sample.time) } ?? ""
                    let row = [String(sample.observationIndex + 1), loggerReading, loggerTime, String(sample.time), String(sample.prediction),
                               String(sample.observation), String(sample.error), String(sample.lowerFrame),
                               String(sample.upperFrame)].joined(separator: ",")
                    try append(prefix + row + "\n")
                }
            }
        }
    }

    static func export(_ study: DesignStudy, to url: URL) throws {
        guard !study.runs.isEmpty else { throw NetworkError("Run the comparison before exporting.") }
        var traces = [ResultTrace]()
        for (index, run) in study.runs.enumerated() {
            let name = index == 0 ? "baseline" : "alternative \(index)"
            func add(_ source: String, _ signal: String, _ unit: String, _ curve: StudyCurve?) {
                if let curve { traces.append(.init(run: name, setting: run.setting, source: source,
                                                   signal: signal, unit: unit, curve: curve)) }
            }
            add("prediction", study.channel, study.unit, run.curve)
            add("refined", study.channel, study.unit, run.refined)
            add("reference", study.channel, study.unit, run.reference)
            for series in run.signals ?? [] where series.signal.id != study.channel {
                add("prediction", series.signal.id, series.signal.unit,
                    StudyCurve(time: run.curve.time, value: series.values))
                if let refined = series.refined, let time = run.refined?.time {
                    add("refined", series.signal.id, series.signal.unit, StudyCurve(time: time, value: refined))
                }
            }
            if index == 0 {
                add("measurement", study.channel, study.unit, study.measurement)
                add("external reference", study.channel, study.unit, study.externalReference)
                for spec in study.availableSignals() {
                    if let curve = study.observations?[spec.id] {
                        add("observed channel", spec.id, spec.unit, curve)
                    }
                }
            }
        }
        try write(traces, to: url)
    }

    static func export(_ record: JointEffortRecord, to url: URL) throws {
        let plot = try record.plot()
        var traces = [ResultTrace]()
        func add(_ source: String, _ signal: String, _ unit: String, _ curve: StudyCurve) {
            traces.append(.init(run: "recording", setting: nil, source: source,
                                signal: signal, unit: unit, curve: curve))
        }
        for series in plot.signals {
            let spec = series.signal
            add("prediction", spec.id, spec.unit, StudyCurve(time: plot.time, value: series.values))
            if let curve = plot.observed[spec.id] { add("measurement", spec.id, spec.unit, curve) }
        }
        if let attachment = plot.attachment {
            add("input", "payload_attached", "1", StudyCurve(time: plot.time, value: attachment))
        }
        if let support = plot.support {
            add("input", "payload_support_z_N", "N", StudyCurve(time: plot.time, value: support))
        }
        try write(traces, to: url)
    }
}
