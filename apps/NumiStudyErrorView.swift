import AppKit
import Charts
import SwiftUI

@MainActor
struct StudyErrorView: View {
    let comparisons: [StudyComparison]
    let designs: [StudyComparison]
    @State private var run: Int
    @State private var choice: String
    @State private var cursor = 0
    @State private var detail: StudyComparison.Detail?
    @State private var chartPoints: [Int] = []
    @State private var loadedID: String?
    @State private var message = ""
    @Environment(\.dismiss) private var dismiss

    init(comparisons: [StudyComparison]) {
        self.comparisons = comparisons
        var seen = Set<Int>()
        self.designs = comparisons.filter { seen.insert($0.run).inserted }
        _run = State(initialValue: comparisons.first?.run ?? 0)
        _choice = State(initialValue: comparisons.first?.id ?? "")
    }
    private var options: [StudyComparison] { comparisons.filter { $0.run == run } }
    private var current: StudyComparison? { options.first(where: { $0.id == choice }) ?? options.first }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Compare traces").font(.title2.bold())
                Spacer()
                Button("Export these errors…") {
                    guard let current, let url = NumiResultsCSV.choose(current.signal.label + " errors") else { return }
                    do {
                        try NumiResultsCSV.exportComparisons([current], to: url)
                        message = "Exported " + url.lastPathComponent
                    } catch { message = error.localizedDescription }
                }.disabled(detail == nil || loadedID != current?.id)
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let selected = current {
                Picker("Design", selection: $run) {
                    ForEach(designs) { c in
                        Text("\(c.designName) · \(c.setting.formatted())").tag(c.run)
                    }
                }
                Picker("Trace", selection: Binding(get: { selected.id }, set: { choice = $0 })) {
                    ForEach(options) { c in Text("\(c.signal.label) · \(c.source.rawValue)").tag(c.id) }
                }
                Text("\(selected.sourceName) · \(selected.policy.rawValue)").font(.caption).textSelection(.enabled)
                    .help(selected.origin.map { "\($0.file) · \($0.timeColumn) and \($0.signalColumn)\nSHA-256 \($0.sha256)" } ?? selected.sourceName)
                if let detail, loadedID == selected.id {
                    let index = min(cursor, detail.rows.count - 1)
                    let reading = detail.rows[index]
                    HStack {
                        Text("RMS \(format(detail.summary.rms)) \(selected.signal.unit)")
                        Spacer()
                        InspectPeakButton(identifier: "study.worstError",
                                          explanation: "Show the largest absolute error (⇧⌘E)",
                                          title: "Largest error · \(format(detail.summary.maximum)) \(selected.signal.unit)") {
                            cursor = detail.worst
                        }.fixedSize().disabled(index == detail.worst)
                    }
                    Chart {
                        RuleMark(y: .value("Zero error", 0)).foregroundStyle(.secondary)
                        ForEach(chartPoints, id: \.self) { i in
                            let p = detail.rows[i]
                            PointMark(x: .value("Time", p.time), y: .value("Signed error", p.error))
                                .foregroundStyle(.blue).symbolSize(11)
                        }
                        RuleMark(x: .value("Selected time", reading.time)).foregroundStyle(.secondary)
                        PointMark(x: .value("Selected time", reading.time), y: .value("Selected error", reading.error))
                            .foregroundStyle(.orange).symbolSize(56)
                    }
                    .chartXScale(domain: detail.rows[0].time...detail.rows[detail.rows.count-1].time)
                    .chartXAxisLabel("Time (s)").chartYAxisLabel("Error (\(selected.signal.unit))")
                    .chartXSelection(value: Binding<Double?>(get: { reading.time }, set: {
                        if let t = $0 { cursor = detail.nearest(t) }
                    })).frame(minHeight: 140)
                    Slider(value: Binding(get: { Double(index) }, set: { cursor = Int($0.rounded()) }),
                           in: 0...Double(detail.rows.count - 1), step: 1).accessibilityLabel("Comparison reading")
                    Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 5) {
                        GridRow { Text("Time"); Text("\(format(reading.time)) s"); Text(selected.loggerOffset == nil ? "Trace reading" : "Logger reading"); Text("\((selected.loggerOffset ?? 0) + reading.observationIndex + 1)") }
                        GridRow { Text("Prediction"); Text("\(format(reading.prediction)) \(selected.signal.unit)")
                            Text(selected.source.rawValue); Text("\(format(reading.observation)) \(selected.signal.unit)") }
                        GridRow { Text("Signed error"); Text("\(format(reading.error)) \(selected.signal.unit)")
                            Text(reading.lowerFrame == reading.upperFrame ? "Solver frame" : "Solver frames")
                            Text(reading.lowerFrame == reading.upperFrame ? String(reading.lowerFrame) : "\(reading.lowerFrame) – \(reading.upperFrame)") }
                    }.monospacedDigit().textSelection(.enabled)
                    if let origin = selected.loggerOrigin, origin != 0 {
                        Text("Logger time \(format(origin + reading.time)) s").font(.caption)
                    }
                    Text("\(detail.rows.count) readings compared · \(detail.excluded) excluded · Error = prediction − comparison")
                        .font(.caption).foregroundStyle(.secondary)
                } else if message.isEmpty { ProgressView() }
            } else {
                Text("Run a design study and add a measurement or reference.")
            }
            if !message.isEmpty { Text(message).font(.callout).textSelection(.enabled) }
        }
        .padding(20).frame(minWidth: 620, idealWidth: 700, minHeight: 475)
        .background(Color(nsColor: .windowBackgroundColor))
        .task(id: current?.id) {
            guard let selected = current else { return }
            message = ""; detail = nil; loadedID = nil
            do {
                let (result, points) = try await Task.detached(priority: .userInitiated) {
                    let d = try selected.detail()
                    return (d, chartSampleIndices(d.rows.map(\.error)))
                }.value
                guard !Task.isCancelled else { return }
                chartPoints = points; cursor = 0; detail = result; loadedID = selected.id
            } catch { if !Task.isCancelled { message = error.localizedDescription } }
        }
    }
    private func format(_ value: Double) -> String { String(format: "%.8g", value) }
}
