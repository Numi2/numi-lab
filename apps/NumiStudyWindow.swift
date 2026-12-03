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
        limit = String(s.ceiling)
        dirty = url == nil
    }
    func inputs() throws -> DesignStudy {
        var copy = study
        guard let ceiling = Double(limit), ceiling.isFinite else { throw NetworkError("Enter a finite upper limit in \(copy.unit).") }
        copy.ceiling = ceiling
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
        panel.message = "Two columns: time (s),value (\(study.unit))."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            var updated = try inputs()
            let curve = try StudyCurve.measured(url, unit: study.unit)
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
    private var s: DesignStudy { session.study }
    private func number(_ v: Double) -> String { String(format: "%.6g", v) }
    private var series: [StudySeries] {
        var output = s.runs.enumerated().map { i,r in
            StudySeries(id: i == 0 ? "Baseline · \(number(r.setting))" : "Variant · \(number(r.setting))", curve: r.curve)
        }
        if let r = s.runs.first?.reference { output.append(StudySeries(id: "Exact baseline", curve: r)) }
        if let r = s.runs.first?.refined, showFine { output.append(StudySeries(id: "Half-step baseline", curve: r)) }
        if let r = s.externalReference { output.append(StudySeries(id: "Imported reference", curve: r)) }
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
                    TextField("Limit", text: $session.limit).frame(width: 90)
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
                    if let ceiling = Double(session.limit), ceiling.isFinite {
                        RuleMark(y: .value("Upper limit", ceiling)).lineStyle(StrokeStyle(dash: [4])).foregroundStyle(.secondary)
                    }
                }.chartXAxisLabel("Time (s)").frame(minHeight: 155)
                HStack {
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
                            Text(Double(session.limit).flatMap { $0.isFinite ? (v <= $0 ? "Within limit" : "Exceeds limit") : nil } ?? "Set limit")
                            Text(delta(r.curve, r.refined)); Text(delta(r.curve, r.reference))
                        }
                    }
                }.font(.callout).monospacedDigit()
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
    init(open: @escaping () -> Void, pendulum: @escaping () -> Void, heater: @escaping () -> Void, resume: (() -> Void)?) {
        let panel = NSWindow(contentRect: NSRect(x:0,y:0,width:480,height:260), styleMask:[.titled,.closable],backing:.buffered,defer:false)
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
