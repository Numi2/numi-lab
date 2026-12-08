import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

extension UTType { static let numiStudy = UTType(exportedAs: "com.numilab.study", conformingTo: .json) }

@MainActor
private final class StudySession: ObservableObject {
    struct Snapshot:Codable {
        let study:DesignStudy
        let alternatives:String
        let limit:String
        let url:URL?
        var sourceDocument: URL?
    }
    private var restoring=false
    let history=EditorHistory<Snapshot>()
    var slot:RecoverySlot?
    var snapshot:Snapshot {
        Snapshot(study:study,alternatives:alternatives,limit:limit,url:url,sourceDocument:study.robot?.workingDocument)
    }
    @Published var study: DesignStudy { didSet {
        if !restoring { changed(Snapshot(study:oldValue,alternatives:alternatives,limit:limit,url:url)) }
    } }
    @Published var alternatives: String { didSet {
        if !restoring && oldValue != alternatives {
            let old=Snapshot(study:study,alternatives:oldValue,limit:limit,url:url)
            restoring=true;study.runs=[];restoring=false;changed(old)
        }
    } }
    @Published var limit: String { didSet {
        if !restoring && oldValue != limit { changed(Snapshot(study:study,alternatives:alternatives,limit:oldValue,url:url)) }
    } }
    var setupDraft:DesignStudy?
    @Published var setup = false
    @Published var inspector = false
    @Published var comparing = false
    @Published var ranking = false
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
    var toleranceBinding: Binding<[String:StudyTolerance]> {
        Binding(get: { self.study.errorTolerances ?? [:] }, set: { values in
            if values != self.study.errorTolerances ?? [:] {
                self.study.errorTolerances = values.isEmpty ? nil : values
            }
        })
    }
    func checkpoint() {
        do {
            if slot==nil { slot=try RecoverySlot(kind:.study) }
            slot?.save(snapshot) { [weak self] error in self?.message="Recovery save failed · "+error.localizedDescription }
        } catch { message="Recovery save failed · "+error.localizedDescription }
    }
    private func changed(_ old:Snapshot) { history.record(old);dirty=true;checkpoint() }
    func restore(_ record:Snapshot, keepURL:Bool=false) {
        restoring=true
        study=record.study;alternatives=record.alternatives;limit=record.limit
        if let source = record.sourceDocument { study.robot?.workingDocument = source }
        if !keepURL { url=record.url }
        restoring=false;dirty=true
    }
    func moveHistory(redo:Bool) {
        guard let next=(redo ? history.redo(snapshot):history.undo(snapshot)) else { return }
        restore(next,keepURL:true);checkpoint()
    }
    func openSetup() async {
        guard !busy else { return }
        busy=true
        defer { busy=false }
        do {
            let current=try inputs()
            setupDraft=try await Task.detached { try current.preparedForConfiguration() }.value
            setup=true
        } catch { message=error.localizedDescription }
    }
    func configure(_ next:DesignStudy) {
        let old=snapshot
        restore(Snapshot(study:next,alternatives:next.variants.map{String($0)}.joined(separator:", "),
                         limit:next.evaluateLimit == false ? "":String(next.ceiling),url:url))
        changed(old)
    }
    func finish() { do { try slot?.retire();slot=nil } catch { message=error.localizedDescription } }
    func inputs() throws -> DesignStudy {
        var copy = study
        if let url { copy.robot?.workingDocument = url }
        if (copy.thermalFit != nil || copy.hasRecordingSweep || copy.evaluateLimit == false) && limit.trimmingCharacters(in: .whitespaces).isEmpty { copy.evaluateLimit = false }
        else {
            guard let ceiling = Double(limit), ceiling.isFinite else { throw NetworkError("Enter a finite upper limit in \(copy.unit).") }
            copy.ceiling = ceiling
            if copy.thermalFit != nil || copy.evaluateLimit != nil { copy.evaluateLimit = true }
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
            let mapped: (curve: StudyCurve, source: StudyTraceSource)
            if csv.headers == ["time (s)","value (\(study.unit))"],
               (try csv.numericColumn(csv.headers[0]).first ?? -1) >= 0 {
                mapped = try csv.mapped(time:csv.headers[0],signal:csv.headers[1],zero:.recorded,file:url.lastPathComponent,allowMissing:true)
            } else {
                guard let fields = try StudyCSVSelection.choose(csv,unit:study.unit,fit:false) else { return }
                mapped = try csv.mapped(time:fields.time,signal:fields.signal,zero:fields.zero,file:url.lastPathComponent,allowMissing:true)
            }
            if reference {
                updated.externalReference=mapped.curve; updated.referenceName=url.lastPathComponent; updated.referenceSource=mapped.source
            } else {
                updated.measurement=mapped.curve; updated.measurementName=url.lastPathComponent; updated.measurementSource=mapped.source
            }
            try updated.validate()
            study = updated; dirty = true; message = "Added \(url.lastPathComponent)."
        } catch { message = error.localizedDescription }
    }
    func persist(_ s:DesignStudy, at dest:URL) throws {
        try s.save(dest)
        restoring=true;study=s;url=dest;restoring=false;try slot?.clear();dirty=false
    }
    @discardableResult func save() -> Bool {
        do {
            let s = try inputs()
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.numiStudy]; panel.nameFieldStringValue = url?.lastPathComponent ?? "Design comparison.numistudy"
            panel.directoryURL = url?.deletingLastPathComponent()
            guard panel.runModal() == .OK, let dest = panel.url else { return false }
            try persist(s,at:dest); message = "Saved \(dest.lastPathComponent)."
            NumiRecentDocuments.remember(dest)
            return true
        } catch { message = error.localizedDescription; return false }
    }
}

private struct StudySeries: Identifiable {
    let id: String
    let curve: StudyCurve
    var points: [Int] { chartSampleIndices(curve.value) }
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
        if s.observationSources?[s.primarySignalID]?.sweepRecordingReadings != nil, let curve = s.observations?[s.primarySignalID] {
            output.append(StudySeries(id: "Recorded " + s.channel, curve: curve))
        }
        if let r = s.measurement { output.append(StudySeries(id: "Measured baseline", curve: r)) }
        return output
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Design comparison").font(.title2.bold())
                Spacer()
                Button("Configure…") { Task { await session.openSetup() } }
                Button("Inspect run…") { session.inspector=true }.disabled(s.runs.isEmpty)
                Menu("Compare traces") {
                    Button("Inspect errors…") { session.comparing = true }.disabled(s.runs.isEmpty)
                    Divider()
                    Button("Measured CSV…") { session.measure() }
                    Button("Reference CSV…") { session.measure(reference:true) }
                }
                Button("Export CSV…") {
                    guard let url = NumiResultsCSV.choose("Design results") else { return }
                    let snapshot = s
                    Task {
                        do {
                            try await Task.detached { try NumiResultsCSV.export(snapshot, to: url) }.value
                            session.message = "Exported " + url.lastPathComponent
                        } catch { session.message = error.localizedDescription }
                    }
                }.disabled(s.runs.isEmpty)
                Button("Save Study…") { session.save() }.keyboardShortcut("s")
            }
            if s.robot != nil, s.version<4, !s.runs.isEmpty {
                Text("This study uses historical episode timing. Run the comparison again to compute a continuous trajectory.").font(.caption)
            }
            TextField("Engineering question", text: $session.study.question).textFieldStyle(.roundedBorder)
                .accessibilityLabel("Engineering question")
            HStack {
                VStack(alignment: .leading) {
                    Text(s.parameter).font(.headline)
                    Text("Pinned baseline  \(number(s.baseline))")
                }
                Spacer()
                VStack(alignment: .leading) {
                    Text("Alternative settings").font(.caption)
                    TextField("Comma-separated values", text: $session.alternatives).frame(width: 160)

                }
                VStack(alignment: .leading) {
                    Text("Upper limit (\(s.unit))").font(.caption)
                    TextField(s.evaluateLimit == false ? "Optional" : "Limit", text: $session.limit).frame(width: 90)

                }
                Picker("Evaluate", selection: $session.study.usePeak) { Text("Final value").tag(false); Text("Peak value").tag(true) }
                    .fixedSize()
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
                    if s.hasRecordingSweep {
                        Button("Recording errors…") { session.ranking = true }
                    }
                    Button("Reproduce from model") { Task { await session.run(verify: true) } }
                }
                Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 5) {
                    GridRow { Text("Design"); Text(s.usePeak ? "Peak (\(s.unit))" : "Final (\(s.unit))"); Text("Upper limit"); Text("Max Δ, half step"); Text("Max Δ, exact") }.font(.caption.bold())
                    ForEach(Array(s.runs.enumerated()), id: \.offset) { index,r in
                        let v = s.usePeak ? r.curve.value.max()! : r.curve.value.last!
                        GridRow {
                            Text("\(index == 0 ? "Baseline" : "Variant") · \(number(r.setting))")
                            Text(number(v))
                            if let limit=Double(session.limit),limit.isFinite {
                                let refined=s.usePeak ? r.refined?.value.max():r.refined?.value.last
                                if let refined,(v<=limit) != (refined<=limit) { Text("Changes at half step").foregroundStyle(.orange) }
                                else { Text(v<=limit ? "Within limit":"Exceeds limit") }
                            } else { Text(s.evaluateLimit == false ? "—":"Set limit") }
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
                if let reference = s.externalReference, let run = s.runs.first, let diff = try? run.curve.aligned(to: reference, using:s.samplingPolicy(for: s.primarySignalID), visit:{ _ in }) {
                    Text("\(s.referenceName ?? "Imported reference") · \(diff.count) reference samples · RMS \(number(diff.rms)) \(s.unit) · max \(number(diff.maximum)) \(s.unit)")
                }
                if let measured = s.measurement, let run = s.runs.first, let diff = try? run.curve.aligned(to: measured, using:s.samplingPolicy(for: s.primarySignalID), visit:{ _ in }) {
                    Text("\(s.measurementName ?? "Measured baseline") · \(diff.count) overlapping samples · RMS \(number(diff.rms)) \(s.unit) · max \(number(diff.maximum)) \(s.unit)")
                }
            } else {
                Spacer()
                Text("Run the comparison to see which designs meet the limit.").foregroundStyle(.secondary)
                Spacer()
            }
            if !session.message.isEmpty { Text(session.message).textSelection(.enabled).font(.callout) }
        }.padding(18).frame(minWidth: 800,minHeight: 510).disabled(session.busy)
        .sheet(isPresented:$session.setup) { ExperimentSetupView(session.setupDraft ?? s) { session.configure($0) } }
        .sheet(isPresented:$session.inspector) { StudyRunInspector(study:s) }
        .sheet(isPresented:$session.ranking) {
            RecordingScoresView(targets: s.recordingTargets(), parameter: s.parameter, fitEnd: s.recordingFitEnd, errorLimits: session.toleranceBinding) { end in
                if session.study.recordingFitEnd != end { session.study.recordingFitEnd = end }
            }
        }
        .sheet(isPresented:$session.comparing) { StudyErrorView(comparisons: s.comparisons(), errorLimits: session.toleranceBinding) }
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
    static func recovered(_ slot:RecoverySlot) throws -> NumiStudyWindow {
        let record=try slot.read(StudySession.Snapshot.self)
        let editor=NumiStudyWindow(record.study,url:record.url)
        editor.session.restore(record);editor.session.slot=slot;editor.window.title="Recovered · "+(record.url?.lastPathComponent ?? record.study.question)
        return editor
    }
    var canUndo:Bool { session.history.canUndo && !session.busy }
    var canRedo:Bool { session.history.canRedo && !session.busy }
    func editHistory(redo:Bool) { session.moveHistory(redo:redo) }
    func finish() { session.finish() }
    func present() { window.makeKeyAndOrderFront(nil);if session.dirty { session.checkpoint() } }
    var documentURL: URL? { session.url }
    var isKey: Bool {
        if let key=NSApp.keyWindow { return key === window }
        return NSApp.orderedWindows.first(where:{ $0.isVisible && $0.canBecomeKey }) === window
    }
    func close() { window.performClose(nil) }
    func checkRecordingRank(snapshot: URL) async throws -> [String:Any] {
        // Drive the same results sheet and row button that the workbench presents to a user.
        present()
        defer { session.ranking = false; finish(); window.close() }
        await session.run()
        let study = session.study
        guard !study.runs.isEmpty else { throw NetworkError(session.message) }
        await session.run(verify: true)
        guard session.message.hasPrefix("Reproduced all") else { throw NetworkError(session.message) }
        let targets = study.recordingTargets()
        let scores = try targets.recordingScores(fitThrough: study.recordingFitEnd)
        guard let score = scores.first(where: { $0.signalID == study.primarySignalID && $0.run != 0 }),
              let comparison = targets.first(where: { $0.id == score.id }) else {
            throw NetworkError("Missing a scored alternative.")
        }
        func button(_ parent: NSWindow?, _ id: String) -> NSButton? {
            var pending = [parent?.contentView].compactMap { $0 }
            while let view = pending.popLast() {
                if view.identifier?.rawValue == id { return view as? NSButton }
                pending.append(contentsOf: view.subviews)
            }
            return nil
        }
        session.ranking = true
        let rowID = "ranking." + score.id
        for _ in 0..<100 where button(window.attachedSheet, rowID) == nil { try await Task.sleep(for: .milliseconds(60)) }
        guard let sheet = window.attachedSheet, let row = button(sheet, rowID), let view = sheet.contentView,
              let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
            throw NetworkError(NSScreen.screens.isEmpty ? "A logged-in Mac display is required to verify the results sheet." :
                                "The measured setting was missing from the results sheet.")
        }
        view.layoutSubtreeIfNeeded(); view.displayIfNeeded()
        view.cacheDisplay(in: view.bounds, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else { throw NetworkError("Cannot capture the ranking.") }
        try png.write(to: snapshot, options: .atomic)
        row.performClick(nil)
        let peakID = "study.worstError"
        for _ in 0..<100 where button(sheet.attachedSheet, peakID) == nil { try await Task.sleep(for: .milliseconds(60)) }
        guard let peak = button(sheet.attachedSheet, peakID), !peak.isEnabled,
              peak.toolTip?.hasSuffix(comparison.designName + " · " + comparison.signal.label) == true,
              let source = comparison.origin else { throw NetworkError("The selected setting did not open at its worst sample.") }
        return ["source": source.sha256, "designs": study.runs.count, "comparisons": scores.count,
                "setting": score.setting, "signal": score.signalID, "loggerReading": score.loggerReading, "worstTime": score.worstTime]
    }
    private func checkTolerance(in sheet: NSWindow, comparison: StudyComparison, detail: StudyComparison.Detail,
                                output: URL) async throws {
        var views = [sheet.contentView].compactMap { $0 }
        var controls = [String:NSButton]()
        var input: NSTextField?
        while let view = views.popLast() {
            if let button = view as? NSButton, let id = button.identifier?.rawValue { controls[id] = button }
            if let field = view as? NSTextField, field.isEditable { input = field }
            views.append(contentsOf: view.subviews)
        }
        guard let input, let apply = controls["study.applyTolerance"], let largest = controls["study.worstError"],
              let raw = ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_TOLERANCE_VALUE"],
              let value = Double(raw), sheet.makeFirstResponder(input) else {
            throw NetworkError("Could not edit the error limit in the comparison sheet.")
        }
        let previous = session.study.errorTolerances
        input.selectText(nil)
        guard let editor = input.currentEditor() as? NSTextView else { throw NetworkError("Missing field editor.") }
        editor.insertText(raw, replacementRange: editor.selectedRange())
        try await Task.sleep(for: .milliseconds(100))
        sheet.makeFirstResponder(nil)
        try await Task.sleep(for: .milliseconds(100))
        apply.performClick(nil)
        let signal = comparison.signal
        let rule = StudyTolerance(maximum: value, unit: signal.unit)
        for _ in 0..<40 where session.study.errorTolerances?[signal.id] != rule { try await Task.sleep(for: .milliseconds(40)) }
        guard previous?[signal.id] != rule, session.study.errorTolerances?[signal.id] == rule,
              let first = detail.rows.firstIndex(where: { rule.exceeds($0.error) }), first != detail.worst else {
            throw NetworkError("Error-limit check for \(signal.id) read field '\(input.stringValue)', saved \(String(describing: session.study.errorTolerances?[signal.id]?.maximum)), and maximum error \(detail.summary.maximum).")
        }
        func firstButton() -> NSButton? {
            var views = [sheet.contentView].compactMap { $0 }
            while let view = views.popLast() {
                if view.identifier?.rawValue == "study.firstOutside" { return view as? NSButton }
                views.append(contentsOf: view.subviews)
            }
            return nil
        }
        for _ in 0..<40 where firstButton() == nil { try await Task.sleep(for: .milliseconds(40)) }
        guard let firstButton = firstButton(), firstButton.isEnabled else { throw NetworkError("First outside was unavailable.") }
        firstButton.performClick(nil)
        for _ in 0..<40 where firstButton.isEnabled { try await Task.sleep(for: .milliseconds(40)) }
        guard !firstButton.isEnabled, largest.isEnabled,
              firstButton.toolTip?.contains(String(detail.rows[first].time) + " s") == true else {
            throw NetworkError("The inspector did not select the first violating sample.")
        }
        session.moveHistory(redo: false)
        guard session.study.errorTolerances == previous else { throw NetworkError("Undo did not restore the prior error limits.") }
        session.moveHistory(redo: true)
        guard session.study.errorTolerances?[signal.id] == rule else { throw NetworkError("Redo did not restore the error limit.") }
        try session.inputs().save(output)
        guard try DesignStudy.read(output).errorTolerances?[signal.id] == rule else { throw NetworkError("The saved limit changed.") }
        FileHandle.standardError.write(Data("Edited, inspected, undid, redid and reopened the limit at \(detail.rows[first].time) s.\n".utf8))
    }
    private func captureStudySheet(_ sheet: NSWindow, to path: String) throws {
        guard let view = sheet.contentView else { throw NetworkError("Missing comparison sheet.") }
        view.layoutSubtreeIfNeeded()
        guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { throw NetworkError("Cannot capture the comparison sheet.") }
        view.cacheDisplay(in: view.bounds, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else { throw NetworkError("Cannot encode the comparison sheet.") }
        try png.write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    private func checkErrorScale(in sheet: NSWindow, image: String) async throws {
        var views = [sheet.contentView].compactMap { $0 }
        while let node = views.popLast() {
            guard node.identifier?.rawValue == "study.errorScale", let button = node as? NSButton else {
                views.append(contentsOf: node.subviews)
                continue
            }
            let initial = button.title
            guard initial.hasPrefix("Show ±") else { throw NetworkError("Expected a limit outside the error range.") }
            button.performClick(nil)
            for _ in 0..<50 where button.title != "Fit errors" { try await Task.sleep(for: .milliseconds(50)) }
            guard button.title == "Fit errors" else { throw NetworkError("The chart did not include the limit.") }
            try captureStudySheet(sheet, to: image)
            button.performClick(nil)
            for _ in 0..<50 where button.title != initial { try await Task.sleep(for: .milliseconds(50)) }
            guard button.title == initial else { throw NetworkError("The chart did not return to the measured error range.") }
            return
        }
        throw NetworkError("Missing chart scale button.")
    }

    func check(_ completion: @escaping (Bool) -> Void) {
        Task { @MainActor in
            window.displayIfNeeded()
            let visible = window.isVisible && (window.contentView?.bounds.width ?? 0) >= 800
            if session.study.runs.isEmpty { await session.run() }
            await session.run(verify: true)
            var sheetsVisible=true
            if session.study.version>=3 {
                for key in [\StudySession.setup,\StudySession.inspector] {
                    if key == \StudySession.setup { await session.openSetup() }
                    else { session[keyPath:key]=true }
                    for _ in 0..<50 where window.attachedSheet?.isVisible != true { try? await Task.sleep(for:.milliseconds(100)) }
                    sheetsVisible = sheetsVisible && window.attachedSheet?.isVisible==true
                    session[keyPath:key]=false
                    for _ in 0..<50 where window.attachedSheet != nil { try? await Task.sleep(for:.milliseconds(100)) }
                    sheetsVisible = sheetsVisible && window.attachedSheet==nil
                }
                if sheetsVisible { FileHandle.standardError.write(Data("Experiment setup and synchronized signal inspector displayed and dismissed\n".utf8)) }
            }
            if let comparison = session.study.comparisons().first {
                session.comparing = true
                var button: NSButton?
                for _ in 0..<60 {
                    var views = [window.attachedSheet?.contentView].compactMap { $0 }
                    while let node = views.popLast() {
                        if node.identifier?.rawValue == "study.worstError" { button = node as? NSButton; break }
                        views.append(contentsOf: node.subviews)
                    }
                    if button != nil { break }
                    try? await Task.sleep(for: .milliseconds(80))
                }
                if let button, let detail = try? comparison.detail(), let sheet = window.attachedSheet {
                    let couldJump = button.isEnabled
                    if couldJump { button.performClick(nil) }
                    for _ in 0..<30 where button.isEnabled { try? await Task.sleep(for:.milliseconds(40)) }
                    sheetsVisible = sheetsVisible && sheet.isVisible && !button.isEnabled && (couldJump || detail.worst == 0)
                    let expected = ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_PROJECT"].map { URL(fileURLWithPath:$0).standardizedFileURL }
                    if let expected, documentURL?.standardizedFileURL == expected {
                        do {
                            if let output = ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_TOLERANCE_OUTPUT"] {
                                try await checkTolerance(in: sheet, comparison: comparison, detail: detail, output: URL(fileURLWithPath: output))
                            }
                            if let path = ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_STUDY_IMAGE"] {
                                try captureStudySheet(sheet, to: path)
                            }
                            if let path = ProcessInfo.processInfo.environment["NUMI_WINDOW_CHECK_LIMIT_IMAGE"] {
                                try await checkErrorScale(in: sheet, image: path)
                            }
                        } catch {
                            sheetsVisible = false
                            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
                        }
                    }
                    if sheetsVisible {
                        let t = detail.rows[detail.worst].time
                        FileHandle.standardError.write(Data("Inspected \(comparison.source.rawValue) at \(t) s in the comparison sheet.\n".utf8))
                    }
                } else { sheetsVisible = false }
                session.comparing = false
                for _ in 0..<50 where window.attachedSheet != nil { try? await Task.sleep(for:.milliseconds(80)) }
                sheetsVisible = sheetsVisible && window.attachedSheet == nil
            }
            let passed = sheetsVisible && visible && session.study.runs.count == session.study.settings.count && session.message.hasPrefix("Reproduced all")
            session.dirty = false
            window.close()
            completion(passed)
        }
    }
    func prepareJournalCheck(undo:()->Void,redo:()->Void) throws {
        let initial=session.study.question
        session.study.question="Recovery verification question"
        undo();guard session.study.question==initial else { throw NetworkError("Study undo failed.") }
        redo();guard session.study.question=="Recovery verification question" else { throw NetworkError("Study redo failed.") }
        session.alternatives="0.5, incomplete";session.slot?.flush()
    }
    func verifyRecoveredCheck(at output:URL) throws {
        guard session.study.question=="Recovery verification question",session.alternatives=="0.5, incomplete",
              session.dirty else { throw NetworkError("Recovered study differs from its last edit.") }
        session.alternatives=session.study.variants.map{ String($0) }.joined(separator:", ")
        let complete=try session.inputs().execute()
        try session.persist(complete,at:output)
        try DesignStudy.read(output).verify()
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
    func windowWillClose(_ notification: Notification) { finish();onClose?() }
}

@MainActor
struct StudyCSVSelection {
    let time: String
    let signal: String
    let power: Double?
    let cutoff: Double?
    let zero: StudyTimeZero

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
        let outputIndex = csv.headers.firstIndex(of:"value (\(unit))") ?? csv.suggestedSignal(excluding: timeIndex, unit: unit, allowMissing: true)
        signal.selectItem(at:outputIndex)
        let power = NSTextField(string:""), cutoff = NSTextField(string:"")
        power.placeholderString = "Applied power"; cutoff.placeholderString = "Elapsed seconds"
        func row(_ name: String, _ field: NSView) -> [NSView] { [NSTextField(labelWithString:name),field] }
        var rows = [row("Time (s)",time), row("Signal (\(unit))",signal)]
        let origin = NSPopUpButton()
        origin.addItems(withTitles:["Use recorded seconds", "Start at the first reading"])
        if !fit {
            if (try? csv.numericColumn(csv.headers[timeIndex]).first).map({ $0 < 0 }) == true { origin.selectItem(at:1) }
            rows.append(row("Time origin",origin))
        }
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
        return Self(time:t,signal:y,power:watts,cutoff:end,zero:origin.indexOfSelectedItem == 1 ? .firstReading : .recorded)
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
                    let data = try csv.mapped(time:fields.time,signal:fields.signal,zero:.firstReading,file:url.lastPathComponent,allowMissing:true)
                    return try ThermalStepFit.make(raw:data.curve,file:url.lastPathComponent,signal:fields.signal,power:power,cutoff:end,originSource:data.source)
                }.value
                present(study)
            } catch { failure(error.localizedDescription) }
        }
    }
}
