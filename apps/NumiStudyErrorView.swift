import AppKit
import Charts
import SwiftUI

@MainActor
struct StudyErrorView: View {
    let comparisons: [StudyComparison]
    @Binding var errorLimits: [String:StudyTolerance]
    let designs: [StudyComparison]
    @State private var run: Int
    @State private var choice: String
    @State private var cursor = 0
    @State private var includeLimit = false
    @State private var detail: StudyComparison.Detail?
    @State private var chartPoints: [Int] = []
    @State private var loadedID: String?
    @State private var message = ""
    @Environment(\.dismiss) private var dismiss

    private let initialPeak: String?
    init(comparisons: [StudyComparison], errorLimits: Binding<[String:StudyTolerance]>, peak: String? = nil, selectedID: String? = nil) {
        _errorLimits = errorLimits
        initialPeak = peak
        let initial = comparisons.first(where: { $0.id == (peak ?? selectedID) }) ?? comparisons.first
        self.comparisons = comparisons
        var seen = Set<Int>()
        self.designs = comparisons.filter { seen.insert($0.run).inserted }
        _run = State(initialValue: initial?.run ?? 0)
        _choice = State(initialValue: initial?.id ?? "")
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
                if designs.count > 1 {
                    Picker("Design", selection: $run) {
                        ForEach(designs) { c in
                            Text("\(c.designName) · \(c.setting.formatted())").tag(c.run)
                        }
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
                    let peak = detail.summary.maximum
                    let limit = errorLimits[selected.signal.id]?.maximum ?? 0
                    let showLimit = limit > 0 && (includeLimit || limit <= peak || peak == 0)
                    let scale = max(peak, showLimit ? limit : 0)
                    let extent = scale > 0 ? min(scale * 1.08, Double.greatestFiniteMagnitude) : 1
                    HStack {
                        Text("RMS \(format(detail.summary.rms)) \(selected.signal.unit)")
                        Spacer()
                        if limit > peak, peak > 0 {
                            InspectPeakButton(identifier: "study.errorScale", usePeakShortcut: false,
                                              explanation: "Change the vertical scale without changing the saved limit.",
                                              title: includeLimit ? "Fit errors" : "Show ±\(format(limit)) \(selected.signal.unit)") {
                                includeLimit.toggle()
                            }.fixedSize()
                        }
                        InspectPeakButton(identifier: "study.worstError",
                                          explanation: "Show the largest absolute error (⇧⌘E) · " + selected.designName + " · " + selected.signal.label,
                                          title: "Largest error · \(format(detail.summary.maximum)) \(selected.signal.unit)") {
                            cursor = detail.worst
                        }.fixedSize().disabled(index == detail.worst)
                    }
                    StudyToleranceControls(comparison: selected, detail: detail, limits: $errorLimits, cursor: $cursor)
                        .id(selected.id)
                    Chart {
                        if showLimit {
                            RuleMark(y: .value("Upper error limit", limit)).foregroundStyle(.red).lineStyle(.init(dash:[4, 4]))
                            RuleMark(y: .value("Lower error limit", -limit)).foregroundStyle(.red).lineStyle(.init(dash:[4, 4]))
                        }
                        RuleMark(y: .value("Zero error", 0.0)).foregroundStyle(.secondary)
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
                    .chartYScale(domain: -extent...extent)
                    .chartYAxis {
                        AxisMarks(position: .trailing, values: .automatic(desiredCount: 5)) { tick in
                            AxisGridLine()
                            AxisTick()
                            AxisValueLabel {
                                if let value = tick.as(Double.self) { Text(String(format: "%.3g", value)) }
                            }
                        }
                    }
                    .chartXAxisLabel("Time (s)").chartYAxisLabel("Error (\(selected.signal.unit))")
                    .chartXSelection(value: Binding<Double?>(get: { reading.time }, set: {
                        if let t = $0 { cursor = detail.nearest(t) }
                    })).frame(minHeight: 140)
                    Slider(value: Binding(get: { Double(index) }, set: { cursor = Int($0.rounded()) }),
                           in: 0...Double(detail.rows.count - 1), step: 1).accessibilityLabel("Comparison reading")
                    Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 5) {
                        GridRow { Text("Time"); Text("\(format(reading.time)) s"); Text(selected.loggerOffset == nil ? "Trace reading" : "Logger reading"); Text("\(selected.loggerReading(at: reading.observationIndex) ?? (reading.observationIndex + 1))") }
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
            includeLimit = false
            guard let selected = current else { return }
            message = ""; detail = nil; loadedID = nil
            do {
                let (result, points) = try await Task.detached(priority: .userInitiated) {
                    let d = try selected.detail()
                    return (d, chartSampleIndices(d.rows.map(\.error)))
                }.value
                guard !Task.isCancelled else { return }
                chartPoints = points; cursor = initialPeak == selected.id ? result.worst : 0; detail = result; loadedID = selected.id
            } catch { if !Task.isCancelled { message = error.localizedDescription } }
        }
    }
    private func format(_ value: Double) -> String { String(format: "%.8g", value) }
}

@MainActor
private struct StudyToleranceControls: View {
    let comparison: StudyComparison
    let detail: StudyComparison.Detail
    @Binding var limits: [String:StudyTolerance]
    @Binding var cursor: Int
    @State private var text = ""
    @State private var message = ""
    @State private var outside = [Int]()
    private var rule: StudyTolerance? { limits[comparison.signal.id] }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Absolute error limit")
                TextField("Optional", text: $text)
                    .frame(width: 96).onSubmit { apply() }
                    .accessibilityIdentifier("study.errorLimit")
                    .accessibilityLabel("Absolute error limit in " + comparison.signal.unit)
                Text(comparison.signal.unit)
                InspectPeakButton(identifier: "study.applyTolerance", usePeakShortcut: false,
                                  explanation: "Save the absolute error limit for " + comparison.signal.label,
                                  title: "Apply") { apply() }.fixedSize()
                if rule != nil {
                    Button("Clear") { limits.removeValue(forKey: comparison.signal.id) }
                }
            }
            if let rule {
                HStack {
                    Text("\(outside.count) of \(detail.rows.count) readings exceed \(rule.maximum.formatted()) \(rule.unit)")
                        .font(.caption.monospacedDigit())
                    if let first = outside.first {
                        Spacer()
                        InspectPeakButton(identifier: "study.firstOutside", usePeakShortcut: false,
                                          explanation: "Inspect the first reading outside the limit at \(detail.rows[first].time) s",
                                          title: "First outside") { cursor = first }
                            .fixedSize().disabled(cursor == first)
                        Button {
                            if let row = outside.last(where: { $0 < cursor }) { cursor = row }
                        } label: { Image(systemName: "chevron.left") }
                            .disabled(cursor <= first).accessibilityLabel("Previous reading outside limit")
                            .help("Previous reading outside limit")
                        Button {
                            if let row = outside.first(where: { $0 > cursor }) { cursor = row }
                        } label: { Image(systemName: "chevron.right") }
                            .disabled(cursor >= (outside.last ?? first)).accessibilityLabel("Next reading outside limit")
                            .help("Next reading outside limit")
                    }
                }
            }
            if !message.isEmpty { Text(message).font(.caption).foregroundStyle(.secondary) }
        }
        .onChange(of: rule, initial: true) { _, newRule in
            text = newRule.map { String($0.maximum) } ?? ""
            outside = newRule.map { bound in detail.rows.indices.filter { bound.exceeds(detail.rows[$0].error) } } ?? []
            message = ""
        }
    }

    private func apply() {
        let raw = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = Double(raw) ?? (try? Double(raw, format: .number, lenient: false)),
              value.isFinite, value >= 0 else {
            message = "Enter a finite, nonnegative limit in " + comparison.signal.unit + "."
            return
        }
        limits[comparison.signal.id] = StudyTolerance(maximum: value, unit: comparison.signal.unit)
        message = ""
    }
}

@MainActor
struct RecordingScoresView: View {
    @Binding var errorLimits: [String:StudyTolerance]
    let targets: [StudyComparison]
    let parameter: String
    private let channels: [SignalSpec]
    @State private var signal: String
    @State private var scores = [RecordingScore]()
    @State private var selected: RecordingScore?
    @State private var message = ""
    @Environment(\.dismiss) private var dismiss

    let saveFitEnd: (Double?) -> Void
    @State private var fitText: String
    @State private var applied: Double?

    init(targets: [StudyComparison], parameter: String, fitEnd: Double?, errorLimits: Binding<[String:StudyTolerance]>, saveFitEnd: @escaping (Double?) -> Void) {
        _errorLimits = errorLimits
        self.parameter = parameter
        self.saveFitEnd = saveFitEnd
        _fitText = State(initialValue: fitEnd.map { String($0) } ?? "")
        _applied = State(initialValue: fitEnd)
        self.targets = targets
        channels = targets.filter { $0.run == 0 }.map(\.signal)
        _signal = State(initialValue: channels.first?.id ?? "")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Recording errors by setting").font(.title2.bold())
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let target = targets.first(where: { $0.signal.id == signal }) {
                Text(parameter).font(.headline)
                Picker("Measured signal", selection: $signal) {
                    ForEach(channels) { spec in Text(spec.label + " (" + spec.unit + ")").tag(spec.id) }
                }
                HStack {
                    Text("Rank using readings through")
                    TextField("All readings", text: $fitText).frame(width: 110)
                        .accessibilityLabel("Last fitting time in seconds")
                        .onSubmit { applyCutoff() }
                    Text("s")
                    Button("Apply") { applyCutoff() }
                }
                Text(target.sourceName + " · " + target.policy.rawValue)
                    .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                if !scores.isEmpty {
                    ScrollView {
                        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                            GridRow {
                                Text("Setting")
                                if applied == nil { Text("RMS") } else { Text("Fit RMS"); Text("Later RMS") }
                                Text("Peak error")
                                Text("Readings"); Text("Worst sample")
                            }.font(.caption.bold())
                            ForEach(scores.filter { $0.signalID == signal }) { score in
                                GridRow {
                                    Text((score.run == 0 ? "Baseline · " : "") + number(score.setting))
                                    if let fit = score.fit, let holdout = score.holdout {
                                        Text(window(fit)); Text(window(holdout))
                                    } else { Text(number(score.rms)) }
                                    Text(number(score.maximum))
                                    Text(String(score.count) + " of " + String(score.count + score.excluded))
                                    InspectPeakButton(identifier: "ranking." + score.id, usePeakShortcut: false,
                                                      explanation: "Inspect logger reading " + String(score.loggerReading),
                                                      title: number(score.worstTime) + " s") { selected = score }
                                        .fixedSize()
                                }
                            }
                        }.monospacedDigit()
                    }
                } else if message.isEmpty { ProgressView() }
            } else { Text("Select a measured output when configuring the study.") }
            if !message.isEmpty { Text(message).foregroundStyle(.secondary) }
        }
        .padding(20).frame(minWidth: 640, minHeight: 330)
        .background(Color(nsColor: .windowBackgroundColor))
        .task(id: applied) {
            scores = []; message = ""
            do {
                let source = targets, cutoff = applied
                let result = try await Task.detached(priority: .userInitiated) { try source.recordingScores(fitThrough: cutoff) }.value
                if !Task.isCancelled { scores = result; saveFitEnd(cutoff) }
            } catch { if !Task.isCancelled { message = error.localizedDescription } }
        }
        .sheet(item: $selected) { score in
            StudyErrorView(comparisons: targets, errorLimits: $errorLimits, peak: score.id)
        }
    }

    private func applyCutoff() {
        let text = fitText.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { message = ""; applied = nil; return }
        guard let t = Double(text), t.isFinite, t >= 0,
              let last = targets.first?.prediction.time.last, t < last else {
            message = "Enter a time inside the simulation or clear the field for all readings."
            return
        }
        message = ""
        applied = t
    }
    private func window(_ sample: RecordingScore.Window) -> String {
        (sample.rms.map(number) ?? "—") + " (n=" + String(sample.count) + ")"
    }
    private func number(_ value: Double) -> String { String(format: "%.6g", value) }
}
