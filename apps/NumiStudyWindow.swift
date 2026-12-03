import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

extension UTType { static let numiStudy = UTType(exportedAs: "com.numilab.study", conformingTo: .json) }

@MainActor
private final class StudySession: ObservableObject {
    @Published var study: DesignStudy
    @Published var alternatives: String
    @Published var limit: String
    @Published var busy = false
    @Published var message = ""
    @Published var dirty = false
    var url: URL?
    init(_ s: DesignStudy, url: URL?) {
        study = s; self.url = url
        alternatives = s.variants.map { String($0) }.joined(separator: ", ")
        limit = s.evaluateLimit == false ? "" : String(s.ceiling)
        dirty = url == nil
    }
    func inputs() throws -> DesignStudy {
        var copy = study
        if copy.thermalFit != nil && limit.trimmingCharacters(in: .whitespaces).isEmpty { copy.evaluateLimit = false }
        else {
            guard let ceiling = Double(limit), ceiling.isFinite else { throw NetworkError("Enter a finite upper limit in \(copy.unit).") }
            copy.ceiling = ceiling
            if copy.thermalFit != nil { copy.evaluateLimit = true }
        }
        let alternatives = try alternatives.split(separator: ",", omittingEmptySubsequences: false).map {
            guard let d = Double($0.trimmingCharacters(in: .whitespaces)), d.isFinite else {
                throw NetworkError("Separate numeric variant settings with commas.")
            }
            return d
        }
        if copy.variants != alternatives { copy.variants = alternatives; copy.runs = [] }
        try copy.validate()
        return copy
    }
    func run(verify: Bool = false) async {
        guard !busy else { return }
        busy = true; message = verify ? "Reproducing saved curves…" : "Running the baseline and alternatives…"
        defer { busy = false }
        do {
            let input = try inputs()
            if verify {
                try await Task.detached(priority: .userInitiated) { try input.verify() }.value
                message = "Reproduced all \(input.runs.count) designs from the embedded model."
            } else {
                study = try await Task.detached(priority: .userInitiated) { try input.execute() }.value
                dirty = true; message = "Compared \(study.runs.count) designs."
            }
        } catch { message = error.localizedDescription }
    }
    func measure(reference: Bool = false) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.message = "Choose a CSV with time in seconds and a signal in \(study.unit)."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            var updated = try inputs()
            let csv = try StudyCSV(url)
            let curve: StudyCurve
            if csv.headers == ["time (s)","value (\(study.unit))"] {
                curve = try csv.curve(time:csv.headers[0],signal:csv.headers[1])
            } else {
                guard let fields = try StudyCSVSelection.choose(csv,unit:study.unit,fit:false) else { return }
                curve = try csv.curve(time:fields.time,signal:fields.signal)
            }
            if reference { updated.externalReference = curve; updated.referenceName = url.lastPathComponent }
            else { updated.measurement = curve; updated.measurementName = url.lastPathComponent }
            try updated.validate()
            study = updated; dirty = true; message = "Added \(url.lastPathComponent)."
        } catch { message = error.localizedDescription }
    }
    @discardableResult func save() -> Bool {
        do {
            let s = try inputs()
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.numiStudy]; panel.nameFieldStringValue = url?.lastPathComponent ?? "Design comparison.numistudy"
            panel.directoryURL = url?.deletingLastPathComponent()
            guard panel.runModal() == .OK, let dest = panel.url else { return false }
            try s.save(dest)
            study = s; url = dest; dirty = false; message = "Saved \(dest.lastPathComponent)."
            UserDefaults.standard.set(dest.path, forKey: "NumiLastStudy")
            return true
        } catch { message = error.localizedDescription; return false }
    }
}

private struct StudySeries: Identifiable {
    let id: String
    let curve: StudyCurve
    var points: [Int] {
        let step = max(1, (curve.time.count + 199) / 200)
        if step == 1 { return Array(curve.time.indices) }
        var result = Set([0,curve.time.count-1])
        for start in stride(from:0,to:curve.time.count,by:step) {
            let range = start..<min(curve.time.count,start+step)
            if let low = range.min(by:{curve.value[$0] < curve.value[$1]}),
               let high = range.max(by:{curve.value[$0] < curve.value[$1]}) {
                result.insert(low); result.insert(high)
            }
        }
        return result.sorted()
    }
}

private struct StudyWorkbench: View {
    @ObservedObject var session: StudySession
    @State private var showFine = false
    @State private var showFitVariants = false
    private var s: DesignStudy { session.study }
    private func number(_ v: Double) -> String { String(format: "%.6g", v) }
    private var series: [StudySeries] {
        let designs = s.thermalFit == nil || showFitVariants ? s.runs[...] : s.runs.prefix(1)
        var output = designs.enumerated().map { i,r in
            StudySeries(id: i == 0 ? "Baseline · \(number(r.setting))" : "Variant · \(number(r.setting))", curve: r.curve)
        }
        if let r = s.runs.first?.reference { output.append(StudySeries(id: "Exact baseline", curve: r)) }
        if let r = s.runs.first?.refined, showFine { output.append(StudySeries(id: "Half-step baseline", curve: r)) }
        if let r = s.externalReference { output.append(StudySeries(id: "Imported reference", curve: r)) }
        if let fit = s.thermalFit {
            output.append(StudySeries(id:"Single-node model",curve:fit.controlCurve))
            output.append(StudySeries(id:"Calibration readings",curve:fit.training))
            output.append(StudySeries(id:"Later readings",curve:fit.holdout))
        }
        if let r = s.measurement { output.append(StudySeries(id: "Measured baseline", curve: r)) }
        return output
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Design comparison").font(.title2.bold())
                Spacer()
                Menu("Add baseline data") {
                    Button("Measured CSV…") { session.measure() }
                    Button("Reference CSV…") { session.measure(reference:true) }
                }
                Button("Save Study…") { session.save() }.keyboardShortcut("s")
            }
            TextField("Engineering question", text: $session.study.question).textFieldStyle(.roundedBorder)
                .accessibilityLabel("Engineering question").onChange(of: s.question) { session.dirty = true }
            HStack {
                VStack(alignment: .leading) {
                    Text(s.parameter).font(.headline)
                    Text("Pinned baseline  \(number(s.baseline))")
                }
                Spacer()
                VStack(alignment: .leading) {
                    Text("Alternative settings").font(.caption)
                    TextField("Comma-separated values", text: $session.alternatives).frame(width: 160)
                        .onChange(of: session.alternatives) { session.dirty = true; session.study.runs = [] }
                }
                VStack(alignment: .leading) {
                    Text("Upper limit (\(s.unit))").font(.caption)
                    TextField(s.thermalFit == nil ? "Limit" : "Optional", text: $session.limit).frame(width: 90)
                        .onChange(of: session.limit) { session.dirty = true }
                }
                Picker("Evaluate", selection: $session.study.usePeak) { Text("Final value").tag(false); Text("Peak value").tag(true) }
                    .fixedSize().onChange(of: s.usePeak) { session.dirty = true }
                Button("Run comparison") { Task { await session.run() } }.buttonStyle(.borderedProminent)
            }
            Divider()
            if !s.runs.isEmpty {
                Text("\(s.channel) (\(s.unit))").font(.headline)
                Chart {
                    ForEach(series) { line in
                        ForEach(line.points, id: \.self) { i in
                            LineMark(x: .value("Time (s)", line.curve.time[i]), y: .value(s.unit, line.curve.value[i]),
                                     series: .value("Design",line.id)).foregroundStyle(by: .value("Design", line.id))
                        }
                    }
                    if let fit = s.thermalFit {
                        RuleMark(x:.value("Fit cutoff (s)",fit.trainingEnd)).lineStyle(StrokeStyle(dash:[3])).foregroundStyle(.secondary)
                    }
                    if let ceiling = Double(session.limit), ceiling.isFinite {
                        RuleMark(y: .value("Upper limit", ceiling)).lineStyle(StrokeStyle(dash: [4])).foregroundStyle(.secondary)
                    }
                }.chartXAxisLabel("Time (s)").frame(minHeight: 155)
                HStack {
                    if s.thermalFit != nil { Toggle("Show design variants",isOn:$showFitVariants) }
                    Toggle("Overlay half-step baseline", isOn: $showFine).disabled(s.runs.first?.refined == nil)
                    Spacer()
                    Button("Reproduce from model") { Task { await session.run(verify: true) } }
                }
                Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 5) {
                    GridRow { Text("Design"); Text(s.usePeak ? "Peak (\(s.unit))" : "Final (\(s.unit))"); Text("Upper limit"); Text("Max Δ, half step"); Text("Max Δ, exact") }.font(.caption.bold())
                    ForEach(Array(s.runs.enumerated()), id: \.offset) { index,r in
                        let v = s.usePeak ? r.curve.value.max()! : r.curve.value.last!
                        GridRow {
                            Text("\(index == 0 ? "Baseline" : "Variant") · \(number(r.setting))")
                            Text(number(v))
                            Text(Double(session.limit).flatMap { $0.isFinite ? (v <= $0 ? "Within limit" : "Exceeds limit") : nil } ?? (s.thermalFit == nil ? "Set limit" : "—"))
                            Text(delta(r.curve, r.refined)); Text(delta(r.curve, r.reference))
                        }
                    }
                }.font(.callout).monospacedDigit()
                if let fit = s.thermalFit, let run = s.runs.first,
                   let first = try? fit.controlCurve.difference(from:fit.holdout),
                   let second = try? run.curve.difference(from:fit.holdout) {
                    VStack(alignment:.leading,spacing:3) {
                        Text("\(fit.source) · \(fit.power.formatted()) W · \(fit.training.time.count) calibration samples through \(fit.trainingEnd.formatted()) s")
                        Text("\(second.count) later readings · single-node RMS \(number(first.rms)) °C · two-node RMS \(number(second.rms)) °C · two-node max \(number(second.maximum)) °C")
                    }.font(.callout).textSelection(.enabled)
                }
                if let reference = s.externalReference, let run = s.runs.first, let diff = try? run.curve.difference(from: reference) {
                    Text("\(s.referenceName ?? "Imported reference") · \(diff.count) reference samples · RMS \(number(diff.rms)) \(s.unit) · max \(number(diff.maximum)) \(s.unit)")
                }
                if let measured = s.measurement, let run = s.runs.first, let diff = try? run.curve.difference(from: measured) {
                    Text("\(s.measurementName ?? "Measured baseline") · \(diff.count) overlapping samples · RMS \(number(diff.rms)) \(s.unit) · max \(number(diff.maximum)) \(s.unit)")
                }
            } else {
                Spacer()
                Text("Run the comparison to see which designs meet the limit.").foregroundStyle(.secondary)
                Spacer()
            }
            if !session.message.isEmpty { Text(session.message).textSelection(.enabled).font(.callout) }
        }.padding(18).frame(minWidth: 800,minHeight: 510).disabled(session.busy)
    }
    private func delta(_ coarse: StudyCurve, _ other: StudyCurve?) -> String {
        guard let other, let d = try? other.difference(from: coarse) else { return "Unavailable" }
        return number(d.maximum) + " " + s.unit
    }
}

@MainActor
final class NumiStudyWindow: NSObject, NSWindowDelegate {
    private let window: NSWindow
    private let session: StudySession
    var onClose: (() -> Void)?
    init(_ s: DesignStudy, url: URL?) {
        session = StudySession(s, url: url)
        window = NSWindow(contentRect: NSRect(x:0,y:0,width:980,height:665), styleMask:[.titled,.closable,.resizable,.miniaturizable], backing:.buffered,defer:false)
        super.init()
        window.title = url?.lastPathComponent ?? "Design comparison"
        window.isReleasedWhenClosed = false; window.delegate = self
        window.contentView = NSHostingView(rootView: StudyWorkbench(session:session))
        window.center()
    }
    func present() { window.makeKeyAndOrderFront(nil) }
    var documentURL: URL? { session.url }
    var isKey: Bool { window.isKeyWindow }
    func close() { window.performClose(nil) }
    func check(_ completion: @escaping (Bool) -> Void) {
        Task { @MainActor in
            window.displayIfNeeded()
            let visible = window.isVisible && (window.contentView?.bounds.width ?? 0) >= 800
            if session.study.runs.isEmpty { await session.run() }
            await session.run(verify: true)
            let passed = visible && session.study.runs.count >= 3 && session.message.hasPrefix("Reproduced all")
            session.dirty = false
            window.close()
            completion(passed)
        }
    }
    func mayClose() -> Bool {
        guard !session.busy else { return false }
        guard session.dirty else { return true }
        let a = NSAlert()
        a.messageText = "Save this design comparison?"
        a.addButton(withTitle:"Save…"); a.addButton(withTitle:"Cancel"); a.addButton(withTitle:"Discard")
        let answer = a.runModal()
        return answer == .alertThirdButtonReturn || (answer == .alertFirstButtonReturn && session.save())
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool { mayClose() }
    func windowWillClose(_ notification: Notification) { onClose?() }
}

@MainActor
private final class StudyStartButton: NSButton {
    let handler: () -> Void
    init(_ title: String, _ handler: @escaping () -> Void) {
        self.handler = handler
        super.init(frame: .zero)
        self.title = title; bezelStyle = .rounded
        target = self; action = #selector(activateButton)
    }
    required init?(coder: NSCoder) { fatalError("This button is created in code.") }
    @objc private func activateButton() { handler() }
}

@MainActor
final class NumiStartWindow {
    private let window: NSWindow
    private let heaterButton: NSButton
    init(open: @escaping () -> Void, pendulum: @escaping () -> Void, heater: @escaping () -> Void, fit: @escaping () -> Void, resume: (() -> Void)?) {
        let panel = NSWindow(contentRect: NSRect(x:0,y:0,width:500,height:310), styleMask:[.titled,.closable],backing:.buffered,defer:false)
        window = panel
        panel.title = "Start Here"; panel.isReleasedWhenClosed = false
        func button(_ title: String, _ action: @escaping () -> Void) -> NSButton {
            StudyStartButton(title) { [weak panel] in panel?.orderOut(nil); action() }
        }
        let stack = NSStackView()
        stack.orientation = .vertical; stack.alignment = .leading; stack.spacing = 10
        let title = NSTextField(labelWithString: "What would you like to investigate?")
        title.font = .systemFont(ofSize: 21,weight:.semibold)
        stack.addArrangedSubview(title)
        stack.addArrangedSubview(button("Open my model or study…",open))
        let label = NSTextField(labelWithString:"Start with a design question")
        label.font = .boldSystemFont(ofSize: 13); stack.addArrangedSubview(label)
        stack.addArrangedSubview(button("How much drive keeps a pendulum within its travel limit?",pendulum))
        heaterButton = button("Which resistance keeps a heater below 35 °C?",heater)
        stack.addArrangedSubview(heaterButton)
        stack.addArrangedSubview(button("Fit a heater step from CSV…",fit))
        if let resume { stack.addArrangedSubview(button("Resume last study",resume)) }
        if let area = panel.contentView {
            area.addSubview(stack); stack.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([stack.leadingAnchor.constraint(equalTo:area.leadingAnchor,constant:24),
                                         stack.centerYAnchor.constraint(equalTo:area.centerYAnchor)])
        }
        panel.center()
    }
    func present() { window.makeKeyAndOrderFront(nil) }
    var isKey: Bool { window.isKeyWindow }
    func close() { window.close() }
    func checkHeaterButton() -> Bool {
        guard window.isVisible, heaterButton.isEnabled else { return false }
        heaterButton.performClick(nil); return true
    }
}

@MainActor
struct StudyCSVSelection {
    let time: String
    let signal: String
    let power: Double?
    let cutoff: Double?

    static func choose(_ csv: StudyCSV, unit: String, fit: Bool) throws -> Self? {
        let alert = NSAlert()
        alert.messageText = fit ? "Fit a heater step" : "Choose trace columns"
        alert.informativeText = fit ?
            "Use a heater initially at ambient temperature, with a constant positive power step at the first reading. Choose the time at which fitting stops. All later readings test the prediction." :
            "Confirm that the selected columns contain seconds and \(unit)."
        let time = NSPopUpButton(), signal = NSPopUpButton()
        for picker in [time,signal] { picker.addItems(withTitles:csv.headers) }
        let timeIndex = csv.headers.firstIndex { ["time","time (s)","time_s","t","seconds"].contains($0.lowercased()) } ?? 0
        time.selectItem(at:timeIndex)
        let outputIndex = csv.headers.firstIndex(of:"value (\(unit))") ?? (timeIndex == 0 ? 1 : 0)
        signal.selectItem(at:outputIndex)
        let power = NSTextField(string:""), cutoff = NSTextField(string:"")
        power.placeholderString = "Applied power"; cutoff.placeholderString = "Elapsed seconds"
        func row(_ name: String, _ field: NSView) -> [NSView] { [NSTextField(labelWithString:name),field] }
        var rows = [row("Time (s)",time), row("Signal (\(unit))",signal)]
        if fit { rows.append(row("Power step (W)",power)); rows.append(row("Fit through (s)",cutoff)) }
        let grid = NSGridView(views:rows)
        grid.column(at:1).width = 175
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        alert.accessoryView = grid
        alert.addButton(withTitle:fit ? "Fit and compare" : "Import"); alert.addButton(withTitle:"Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return nil }
        guard let t = time.titleOfSelectedItem, let y = signal.titleOfSelectedItem, t != y else {
            throw NetworkError("Select a separate column for each quantity.")
        }
        let watts = Double(power.stringValue), end = Double(cutoff.stringValue)
        if fit, !(watts.map { $0.isFinite && $0 > 0 } == true && end.map { $0.isFinite && $0 > 0 } == true) {
            throw NetworkError("Enter a positive heater power and calibration cutoff in seconds.")
        }
        return Self(time:t,signal:y,power:watts,cutoff:end)
    }

    static func openThermalFit(present: @escaping (DesignStudy) -> Void, failure: @escaping (String) -> Void) {
        let picker = NSOpenPanel()
        picker.allowedContentTypes = [.commaSeparatedText]; picker.title = "Choose a heater step recording"
        guard picker.runModal() == .OK, let url = picker.url else { return }
        Task { @MainActor in
            do {
                let csv = try await Task.detached(priority:.userInitiated) { try StudyCSV(url) }.value
                guard let fields = try choose(csv,unit:"°C",fit:true), let power = fields.power, let end = fields.cutoff else { return }
                let study = try await Task.detached(priority:.userInitiated) {
                    let data = try csv.curve(time:fields.time,signal:fields.signal)
                    return try ThermalStepFit.make(raw:data,file:url.lastPathComponent,signal:fields.signal,power:power,cutoff:end)
                }.value
                present(study)
            } catch { failure(error.localizedDescription) }
        }
    }
}
