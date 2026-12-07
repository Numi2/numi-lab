import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

private let networkType = UTType(exportedAs: "com.numilab.network", conformingTo: .json)

private struct NetworkDraft: Equatable, Codable {
    struct Node: Identifiable, Equatable, Codable {
        var id = UUID().uuidString
        var name: String
        var domain: NetworkDomain
        var initial: String
        var fixed: Bool
        var capacity: String
        var source: String
        var input: TimedInput?
    }
    struct Link: Identifiable, Equatable, Codable {
        var id = UUID()
        var from: String
        var to: String
        var resistance: String
        var heatNode = ""
    }
    var domain: NetworkDomain
    var duration: String
    var steps: String
    var nodes: [Node]
    var links: [Link]
    var recording: NetworkMeasurement.Attachment?

    init(_ model: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) {
        self.recording = recording
        domain = model.domain
        duration = String(model.duration)
        steps = String(model.steps)
        nodes = model.nodes.map { Node(id: $0.id, name: $0.name, domain: $0.domain ?? model.domain, initial: String($0.initial),
                                       fixed: $0.capacity == nil, capacity: String($0.capacity ?? 1), source: String($0.source), input:$0.input) }
        links = model.links.map { Link(from: $0.from, to: $0.to, resistance: String($0.resistance), heatNode: $0.heatNode ?? "") }
    }
    func project() throws -> NetworkProject {
        func number(_ value: String, _ label: String) throws -> Double {
            let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
            let separator = Locale.current.decimalSeparator ?? "."
            let normalized = trimmed.replacingOccurrences(of: separator, with: ".")
            guard let parsed = Double(normalized), parsed.isFinite else { throw NetworkError("Enter a finite number for \(label).") }
            return parsed
        }
        guard let count = Int(steps) else { throw NetworkError("Enter a whole number of steps.") }
        let model = try NetworkProject(version:nodes.contains(where:{ $0.input != nil }) ? 2:1, domain: domain, duration: number(duration,"duration"), steps: count,
            nodes: nodes.map { node in
                try .init(id: node.id, name: node.name, initial: number(node.initial,"initial value"),
                          capacity: node.fixed ? nil : number(node.capacity, "capacity"),
                          source: node.fixed ? 0 : number(node.source,"source"), domain: domain == .electrothermal ? node.domain : nil,input:node.input)
            }, links: links.map { try .init(from: $0.from, to: $0.to, resistance: number($0.resistance,"resistance"), heatNode: $0.heatNode.isEmpty ? nil : $0.heatNode) })
        try model.validate()
        return model
    }
}

@MainActor
private final class NetworkSession: ObservableObject {
    @Published var draft: NetworkDraft {
        didSet {
            guard draft != oldValue else { return }
            var previous = oldValue
            previous.recording?.errorTolerances = draft.recording?.errorTolerances
            if previous == draft {
                if !restoring { history.record(oldValue); checkpoint() }
                return
            }
            if draft.recording != oldValue.recording { measurementInput = nil }
            trace=nil;measurement=nil;status="";revision+=1
            guard !restoring else { return }
            history.record(oldValue);checkpoint()
        }
    }
    private var saved: NetworkDraft
    let history=EditorHistory<NetworkDraft>()
    var slot:RecoverySlot?
    private var restoring=false
    struct Snapshot:Codable { let draft:NetworkDraft;let saved:NetworkDraft }
    func checkpoint() {
        do {
            if slot==nil { slot=try RecoverySlot(kind:.network) }
            if dirty { slot?.save(Snapshot(draft:draft,saved:saved)) { [weak self] error in self?.status="Recovery save failed · "+error.localizedDescription } }
            else { try slot?.clear() }
        } catch { status="Recovery save failed · "+error.localizedDescription }
    }
    func restore(_ recovery:RecoverySlot) throws {
        let snapshot=try recovery.read(Snapshot.self)
        restoring=true;draft=snapshot.draft;saved=snapshot.saved;restoring=false
        slot=recovery;history.reset();status="Recovered unsaved experiment"
    }
    func moveHistory(redo:Bool) {
        guard let next=(redo ? history.redo(draft):history.undo(draft)) else { return }
        restoring=true;draft=next;restoring=false;checkpoint()
    }
    func finish() { do { try slot?.retire();slot=nil } catch { status=error.localizedDescription } }
    func importInput(_ id:String) {
        do {
            guard let i=draft.nodes.firstIndex(where:{ $0.id==id }) else { return }
            let node=draft.nodes[i],unit=node.fixed ? node.domain.unit:node.domain.sourceUnit
            if let input=try InputPanel.pick(unit:unit,target:node.name) { draft.nodes[i].input=input }
        } catch { status=error.localizedDescription }
    }
    var toleranceBinding: Binding<[String:StudyTolerance]> {
        Binding(get: { self.draft.recording?.errorTolerances ?? [:] }, set: { rules in
            if rules != self.draft.recording?.errorTolerances ?? [:] {
                self.draft.recording?.errorTolerances = rules.isEmpty ? nil : rules
            }
        })
    }
    private(set) var measuredTraces = [StudyComparison]()
    private(set) var inspectedComparisonID: String?
    @Published var inspectingTraces = false
    func inspectTraces() {
        guard let trace, let measurement else { return }
        measuredTraces = measurement.comparisons(trace: trace)
        inspectedComparisonID = measuredTraces.first { $0.signal.id == trace.project.nodes[channel].id }?.id
        inspectingTraces = true
    }
    func finishTraceInspection() { measuredTraces = [] }
    private var measurementInput: NetworkMeasurement.Input?
    var attachedRecordingName: String? { draft.recording?.file }
    @Published private(set) var measurement: NetworkMeasurement?
    @Published private(set) var inspectionRequest = 0
    func inspect(_ reading: NetworkMeasurement.Channel) {
        guard let trace, let index = trace.project.nodes.firstIndex(where: { $0.id == reading.nodeID }) else { return }
        channel = index
        sample = reading.nearestFrame
        inspectionRequest += 1
    }
    func loadMeasurement(_ input: NetworkMeasurement.Input) async throws {
        guard let trace else { throw NetworkError("Run the network before comparing measurements.") }
        let started = revision
        let result = try await Task.detached(priority: .userInitiated) {
            try NetworkMeasurement(trace: trace, input: input)
        }.value
        guard revision == started else { return }
        var attached = input
        attached.mapping = result.report.mapping
        var recording = NetworkMeasurement.Attachment(attached, mapping: result.report.mapping)
        let retained = draft.recording?.errorTolerances?.filter { id, rule in
            result.report.channels.contains { $0.nodeID == id && $0.unit == rule.unit }
        }
        recording.errorTolerances = retained?.isEmpty == false ? retained : nil
        draft.recording = recording
        self.trace = trace
        measurementInput = attached
        showMeasurement(result, trace: trace)
    }
    func clearMeasurement() {
        let current = trace
        draft.recording = nil
        trace = current
        measurementInput = nil
        measurement = nil
        status = ""
    }
    private func showMeasurement(_ result: NetworkMeasurement, trace: NetworkTrace) {
        measurement = result
        let selected = result.report.channels.first { $0.nodeID == trace.project.nodes[channel].id }
        if let initial = selected ?? result.report.channels.first { inspect(initial) }
        status = "Compared " + result.report.file
    }
    func studyMeasurement() throws {
        guard let measurement, let trace, let first = measurement.report.channels.first else {
            throw NetworkError("Open a recording before comparing settings.")
        }
        let id = trace.project.nodes[channel].id
        let primary = measurement.observations[id] == nil ? first.nodeID : id
        var study = try measurement.makeStudy(primary: primary)
        study.errorTolerances = draft.recording?.errorTolerances
        onStudy?(study)
    }
    func exportOriginalRecording() {
        guard let recording = draft.recording else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = recording.file
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try recording.export(to: url); status = "Exported " + url.lastPathComponent }
        catch { status = error.localizedDescription }
    }
    func saveMeasurementReport() {
        guard let measurement else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = "Network measurement comparison.json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try measurement.report.json().write(to:url, options:.atomic)
            status = "Saved " + url.lastPathComponent
        } catch { status = error.localizedDescription }
    }
    func chooseMeasurement(editing: Bool = false) {
        guard let trace, !busy else { return }
        var url: URL?
        if !editing {
            let panel = NSOpenPanel()
            panel.allowedContentTypes = [.commaSeparatedText]
            panel.message = "Choose a sensor CSV. Saving the experiment includes all original CSV columns."
            guard panel.runModal() == .OK, let selected = panel.url else { return }
            url = selected
        }
        let previous = measurementInput, savedRecording = draft.recording
        busy = true
        let started = revision
        Task {
            defer { busy = false }
            do {
                var input: NetworkMeasurement.Input
                if let url { input = try await Task.detached { try NetworkMeasurement.Input(url) }.value }
                else if let previous { input = previous }
                else if let savedRecording { input = try await Task.detached { try savedRecording.input() }.value }
                else { return }
                guard revision == started else { return }
                let automatic = try? NetworkMeasurement.Mapping.automatic(input.csv, model: trace.project)
                if editing || automatic == nil {
                    let initial = input.mapping ?? automatic
                    let panel = NetworkColumnPanel(input: input, model: trace.project, initial: initial)
                    guard let selected = panel.choose() else { return }
                    input.mapping = selected
                }
                try await loadMeasurement(input)
            } catch { if revision == started { status = error.localizedDescription } }
        }
    }
    @Published var trace: NetworkTrace?
    @Published var status = ""
    @Published var busy = false
    @Published var sample = 0
    @Published var channel = 0
    private var revision = 0
    var onStudy: ((DesignStudy) -> Void)?
    private var currentRun = 0
    private var initialRun: Task<Void, Never>?
    var dirty: Bool { draft != saved }
    init(_ model: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) {
        let draft = NetworkDraft(model, recording: recording)
        self.draft = draft
        saved = draft
        channel = draft.nodes.firstIndex { !$0.fixed } ?? 0
    }
    func compare(link: Int? = nil, output: String? = nil) {
        do { onStudy?(try DesignStudy.make(draft.project(), link: link, channel: output)) }
        catch { status = error.localizedDescription }
    }
    func runInitialSettings() {
        initialRun?.cancel()
        initialRun = Task { await run() }
    }
    func finishInitialRun() async { await initialRun?.value }
    func run() async {
        guard !Task.isCancelled else { return }
        currentRun += 1
        let token = currentRun
        let started = revision
        busy = true
        defer { if token == currentRun { busy = false } }
        do {
            let model = try draft.project()
            let values = try await Task.detached(priority: .userInitiated) { try model.simulate() }.value
            guard !Task.isCancelled, token == currentRun, revision == started else { return }
            trace = values
            channel = min(channel,model.nodes.count-1)
            sample = model.steps
            status = "\(values.rows.count) samples"
            if let recording = draft.recording {
                do {
                    let cached = measurementInput
                    let (input, scored) = try await Task.detached(priority: .userInitiated) {
                        let input = try cached ?? recording.input()
                        return (input, try NetworkMeasurement(trace: values, input: input))
                    }.value
                    guard token == currentRun, revision == started, !Task.isCancelled else { return }
                    measurementInput = input
                    showMeasurement(scored, trace: values)
                } catch {
                    if token == currentRun && revision == started {
                        measurement = nil
                        status = "Simulated · " + recording.file + " · " + error.localizedDescription
                    }
                }
            }
        } catch { if revision == started { status = error.localizedDescription } }
    }
    func confirmDiscard() -> Bool {
        if !dirty { return true }
        let alert = NSAlert()
        alert.messageText = "Save changes to this experiment?"
        alert.addButton(withTitle: "Save…")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Discard Changes")
        switch alert.runModal() {
        case .alertFirstButtonReturn: return save()
        case .alertThirdButtonReturn: return true
        default: return false
        }
    }
    func replace(_ model: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) {
        let next = NetworkDraft(model, recording: recording)
        measurementInput=nil;measurement=nil;revision+=1;restoring=true;draft=next;saved=next;restoring=false;history.reset();finish()
        channel = next.nodes.firstIndex { !$0.fixed } ?? 0
        runInitialSettings()
    }
    func persist(to url: URL) throws {
        try NetworkDocument(model: draft.project(), recording: draft.recording).save(url)
        saved = draft
        try slot?.clear()
    }
    @discardableResult func save() -> Bool {
        do {
            let project = try draft.project()
            let panel = NSSavePanel()
            panel.allowedContentTypes = [networkType]
            panel.nameFieldStringValue = project.domain.title + ".numinet"
            if let recording = draft.recording { panel.message = "Includes all original CSV columns from " + recording.file + "." }
            guard panel.runModal() == .OK, let url = panel.url else { return false }
            try persist(to: url)
            NumiRecentDocuments.remember(url)
            status = "Saved \(url.lastPathComponent)"
            return true
        } catch { status = error.localizedDescription; return false }
    }
    func open() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [networkType] + NumiSPICE.extensions.compactMap { UTType(filenameExtension:$0) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let doc = try NetworkDocument.read(url)
            if confirmDiscard() { replace(doc.model, recording: doc.recording); NumiRecentDocuments.remember(url); status = "Opened \(url.lastPathComponent)" }
        } catch { status = error.localizedDescription }
    }
    func traceFile(verify: Bool) {
        do {
            if verify {
                let project = try draft.project()
                let panel = NSOpenPanel()
                panel.allowedContentTypes = [.commaSeparatedText]
                guard panel.runModal() == .OK, let url = panel.url else { return }
                let started = revision
                busy = true
                Task {
                    defer { busy = false }
                    do {
                        let count = try await Task.detached {
                            let trace = try project.simulate()
                            try trace.verify(url)
                            return trace.rows.count
                        }.value
                        if revision == started { status = "Verified \(count) samples against \(url.lastPathComponent)" }
                    } catch { if revision == started { status = error.localizedDescription } }
                }
            } else if let trace {
                let panel = NSSavePanel()
                panel.allowedContentTypes = [.commaSeparatedText]
                panel.nameFieldStringValue = "\(draft.domain.title).csv"
                guard panel.runModal() == .OK, let url = panel.url else { return }
                try trace.csv.write(to: url, atomically: true, encoding: .utf8)
                status = "Exported \(trace.rows.count) samples"
            }
        } catch { status = error.localizedDescription }
    }
    func removeNode(_ id: String) {
        var next=draft
        next.links.removeAll { $0.from==id || $0.to==id }
        for i in next.links.indices where next.links[i].heatNode==id { next.links[i].heatNode="" }
        next.nodes.removeAll { $0.id==id }
        draft=next
    }
}

@MainActor
private final class NetworkColumnPanel: NSObject {
    typealias Mapping = NetworkMeasurement.Mapping
    let input: NetworkMeasurement.Input, model: NetworkProject
    private let clock = NSPopUpButton(), clockUnit = NSPopUpButton(), zero = NSPopUpButton()
    private var columns = [NSPopUpButton](), units = [NSPopUpButton]()
    private let alert = NSAlert()

    init(input: NetworkMeasurement.Input, model: NetworkProject, initial: Mapping?) {
        self.input = input
        self.model = model
        super.init()
        let headers = input.csv.headers
        clock.addItems(withTitles: headers)
        clockUnit.addItems(withTitles: ["Choose unit", "s", "ms"])
        zero.addItems(withTitles: ["As recorded", "First reading is zero"])
        var rows: [[NSView]] = [[NSTextField(labelWithString: "Time column"), clock, clockUnit],
                                [NSTextField(labelWithString: "Time origin"), zero, NSView()]]
        for node in model.nodes {
            let column = NSPopUpButton(), unit = NSPopUpButton()
            column.addItem(withTitle: "Skip")
            for header in headers {
                column.menu?.addItem(NSMenuItem(title: header, action: nil, keyEquivalent: ""))
            }
            unit.addItems(withTitles: ["Choose unit"] + Mapping.units(for: node, in: model))
            column.tag = columns.count
            column.target = self
            column.action = #selector(columnChanged(_:))
            columns.append(column)
            units.append(unit)
            let label = NSTextField(labelWithString: node.name)
            label.toolTip = node.id
            label.lineBreakMode = .byTruncatingTail
            label.widthAnchor.constraint(lessThanOrEqualToConstant: 145).isActive = true
            rows.append([label, column, unit])
        }
        clock.tag = -1
        clock.target = self
        clock.action = #selector(columnChanged(_:))
        for picker in [clock] + columns {
            picker.widthAnchor.constraint(equalToConstant: 195).isActive = true
        }
        let grid = NSGridView(views: rows)
        grid.rowSpacing = 6
        grid.frame.size = grid.fittingSize
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: grid.frame.width + 18,
                                                height: min(grid.frame.height, 335)))
        scroll.documentView = grid
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        grid.scrollToVisible(clock.frame)
        alert.accessoryView = scroll
        alert.messageText = "Match logger columns to the model"
        alert.informativeText = input.file + " · Select the source units and the clock used for this run."
        alert.addButton(withTitle: "Compare")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Load saved setup…")
        if let initial { apply(initial) }
        else {
            if let t = headers.firstIndex(where: { ["time","t","timestamp","time_s"].contains(NetworkMeasurement.fields($0).name.lowercased()) }) {
                clock.selectItem(at: t)
            }
            columnChanged(clock)
            for (i,node) in model.nodes.enumerated() {
                let matches = headers.indices.filter { index in
                    let name = NetworkMeasurement.fields(headers[index]).name
                    return index != clock.indexOfSelectedItem && (name == node.id || name == node.name)
                }
                if matches.count == 1 { columns[i].selectItem(at: matches[0] + 1) }
                columnChanged(columns[i])
            }
        }
    }

    @objc private func columnChanged(_ picker: NSPopUpButton) {
        let time = picker.tag == -1, unit = time ? clockUnit : units[picker.tag]
        let selected = time || picker.indexOfSelectedItem > 0
        unit.isEnabled = selected
        unit.selectItem(at: 0)
        if selected, let title = picker.titleOfSelectedItem, let label = NetworkMeasurement.fields(title).unit,
           unit.indexOfItem(withTitle: label) > 0 { unit.selectItem(withTitle: label) }
    }

    private func apply(_ mapping: Mapping) {
        clock.selectItem(withTitle: mapping.timeColumn)
        clockUnit.selectItem(withTitle: mapping.timeUnit)
        zero.selectItem(at: mapping.zero == .firstReading ? 1 : 0)
        for (i,node) in model.nodes.enumerated() {
            let signal = mapping.signals[node.id]
            let index = signal.flatMap { input.csv.headers.firstIndex(of: $0.column) }
            columns[i].selectItem(at: index.map { $0 + 1 } ?? 0)
            columnChanged(columns[i])
            if let signal { units[i].selectItem(withTitle: signal.unit) }
        }
    }

    func selection() throws -> Mapping {
        let headers = input.csv.headers
        var signals = [String:Mapping.Signal]()
        for (i,node) in model.nodes.enumerated() where columns[i].indexOfSelectedItem > 0 {
            signals[node.id] = .init(column: headers[columns[i].indexOfSelectedItem - 1],
                                     unit: units[i].titleOfSelectedItem ?? "")
        }
        let mapping = Mapping(timeColumn: headers[clock.indexOfSelectedItem], timeUnit: clockUnit.titleOfSelectedItem ?? "",
                              zero: zero.indexOfSelectedItem == 1 ? .firstReading : .recorded, signals: signals)
        try mapping.validate(headers: headers, model: model)
        return mapping
    }

    func choose() -> Mapping? {
        while true {
            let action = alert.runModal()
            do {
                if action == .alertFirstButtonReturn { return try selection() }
                guard action == .alertThirdButtonReturn else { return nil }
                let picker = NSOpenPanel()
                picker.allowedContentTypes = [.json]
                picker.message = "Choose a previous network comparison report or column setup."
                guard picker.runModal() == .OK, let url = picker.url else { continue }
                let mapping = try Mapping.read(url)
                try mapping.validate(headers: input.csv.headers, model: model)
                apply(mapping)
            } catch { alert.informativeText = error.localizedDescription }
        }
    }
}

private struct NetworkWorkbench: View {
    @ObservedObject var session: NetworkSession
    var domain: NetworkDomain { session.draft.domain }

    private func addNode(_ kind: NetworkDomain) {
        let names = Set(session.draft.nodes.map(\.name))
        var i = 1
        while names.contains("Node \(i)") { i += 1 }
        session.draft.nodes.append(.init(name: "Node \(i)", domain: kind, initial: "0", fixed: false, capacity: "1", source: "0"))
    }
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Menu("New") {
                    ForEach(NetworkDomain.allCases, id: \.self) { item in
                        Button(item.title) { if session.confirmDiscard() { session.replace(.example(item)) } }
                    }
                }.fixedSize()
                Button("Open…") { session.open() }
                Button("Save As…") { session.save() }.keyboardShortcut("s")
                Spacer()
                Menu("Compare designs") {
                    Button("Use default connection and output") { session.compare() }
                    if let model = try? session.draft.project() {
                        ForEach(model.links.indices, id: \.self) { k in
                            let link = model.links[k]
                            Menu("\(link.from)–\(link.to) resistance") {
                                ForEach(model.nodes) { node in
                                    Button("Observe \(node.name)") { session.compare(link: k, output: node.id) }
                                }
                            }
                        }
                    }
                }
                Button("Verify CSV…") { session.traceFile(verify: true) }
                Button("Export CSV…") { session.traceFile(verify: false) }.disabled(session.trace == nil)
                Button { Task { await session.run() } } label: { Label("Run", systemImage: "play.fill") }
                    .buttonStyle(.borderedProminent).keyboardShortcut(.return)
            }.disabled(session.busy).padding(14)
            Divider()
            HSplitView {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        Text(domain.title).font(.title.bold())
                        Text(domain == .electrothermal ? "Route resistor losses into thermal nodes. Resistances stay constant during the run." : domain == .thermal ? "Lumped heat capacities coupled by thermal resistances." :
                                "Capacitors to ground coupled by resistors. Fixed nodes supply voltage.")
                            .foregroundStyle(.secondary)
                        HStack {
                            field("Duration (s)", $session.draft.duration)
                            field("Steps", $session.draft.steps)
                        }
                        ForEach($session.draft.nodes) { $node in
                            GroupBox {
                                VStack(alignment: .leading, spacing: 8) {
                                    HStack {
                                        Menu(node.input?.name ?? "Input…") {
                                            Button("Map recorded CSV…") { session.importInput(node.id) }
                                            if node.input != nil { Button("Use constant") { node.input=nil } }
                                        }.fixedSize()
                                        TextField("Node name", text: $node.name).font(.headline)
                                        Button { session.removeNode(node.id) } label: { Image(systemName: "minus.circle") }
                                            .help("Remove node and its connections").accessibilityLabel("Remove \(node.name)")
                                    }
                                    Toggle("Fixed \(node.domain.quantity.lowercased())", isOn: $node.fixed)
                                    HStack {
                                        if node.fixed || Double(node.capacity) != 0 { field("Initial (\(node.domain.unit))", $node.initial) }
                                        if !node.fixed {
                                            field("Capacity (\(node.domain.capacityUnit))", $node.capacity).help("Use zero for an algebraic junction.")
                                            field("Source (\(node.domain.sourceUnit))", $node.source)
                                        }
                                    }
                                }.padding(4)
                            }
                        }
                        if domain == .electrothermal {
                            Menu("Add Node") {
                                Button("Electrical Node") { addNode(.electrical) }
                                Button("Thermal Node") { addNode(.thermal) }
                            }.fixedSize().disabled(session.draft.nodes.count >= 64)
                        } else {
                            Button("Add Node") { addNode(domain) }.disabled(session.draft.nodes.count >= 64)
                        }
                        Divider()
                        Text("Connections").font(.headline)
                        ForEach($session.draft.links) { $link in
                            let linkID = link.id
                            let kind = session.draft.nodes.first { $0.id == link.from }?.domain ?? .electrical
                            VStack(alignment: .leading) {
                                HStack {
                                    nodePicker("From", $link.from, kind)
                                    nodePicker("To", $link.to, kind)
                                    field("R (\(kind.resistanceUnit))", $link.resistance)
                                    Button { session.draft.links.removeAll { $0.id == linkID } } label: { Image(systemName: "minus.circle") }
                                        .accessibilityLabel("Remove connection")
                                }
                                if domain == .electrothermal && kind == .electrical {
                                    Picker("Resistor heat to", selection: $link.heatNode) {
                                        Text("Outside model").tag("")
                                        ForEach(session.draft.nodes.filter { $0.domain == .thermal && !$0.fixed }) { node in
                                            Text(node.name).tag(node.id)
                                        }
                                    }
                                }
                            }
                        }
                        HStack {
                            ForEach(domain == .electrothermal ? [.electrical, .thermal] : [domain], id: \.self) { kind in
                                let nodes = session.draft.nodes.filter { $0.domain == kind }
                                Button(domain == .electrothermal ? (kind == .thermal ? "Add Thermal Link" : "Add Resistor") : "Add Connection") {
                                    guard nodes.count >= 2 else { return }
                                    session.draft.links.append(.init(from: nodes[0].id, to: nodes[1].id, resistance: "1"))
                                }.disabled(nodes.count < 2 || session.draft.links.count >= 512)
                            }
                        }
                    }.padding(16)
                }.frame(minWidth: 365, idealWidth: 400)
                VStack(alignment: .leading, spacing: 12) {
                    if let trace = session.trace {
                        let channel = min(session.channel,trace.project.nodes.count-1)
                        HStack {
                            Button(session.attachedRecordingName == nil ? "Compare measurements…" : "Replace CSV…") {
                                session.chooseMeasurement()
                            }.disabled(session.busy)
                            if let measurement = session.measurement {
                                Button("Compare settings…") {
                                    do { try session.studyMeasurement() } catch { session.status = error.localizedDescription }
                                }.disabled(session.busy)
                                Menu("Inspect errors") {
                                    Button("Compare traces and limits…") {
                                        session.inspectTraces()
                                    }
                                    Divider()
                                    ForEach(measurement.report.channels) { reading in
                                        Button("Largest error · \(reading.name) · \(abs(reading.signedError).formatted()) \(reading.unit)") { session.inspect(reading) }
                                    }
                                    Divider()
                                    Button("Edit column setup…") { session.chooseMeasurement(editing: true) }
                                        .disabled(session.busy)
                                    Button("Export original CSV…") { session.exportOriginalRecording() }
                                    Button("Save comparison report…") { session.saveMeasurementReport() }
                                    Button("Remove recording") { session.clearMeasurement() }
                                }
                            } else if session.attachedRecordingName != nil {
                                Button("Export original CSV…") { session.exportOriginalRecording() }
                                Button("Edit column setup…") { session.chooseMeasurement(editing: true) }.disabled(session.busy)
                                Button("Remove recording") { session.clearMeasurement() }
                            }
                        }
                        if let report = session.measurement?.report,
                           let reading = report.channels.first(where: { $0.nodeID == trace.project.nodes[channel].id }) {
                            let label = reading.sourceColumn == reading.name ? reading.name : reading.sourceColumn + " → " + reading.name
                            Text(report.file + " · " + label).font(.callout)
                            Text("Logger reading \(reading.loggerReading) · \(reading.loggerTime.formatted(.number.precision(.significantDigits(1...15)))) \(report.mapping.timeUnit)")
                                .font(.caption).textSelection(.enabled)
                            if !report.ignoredColumns.isEmpty {
                                Text("Unused columns · " + report.ignoredColumns.joined(separator:", "))
                                    .font(.caption).lineLimit(1).help(report.ignoredColumns.joined(separator:", "))
                            }
                            Text("Largest error at \(reading.time.formatted(.number.precision(.significantDigits(1...8)))) s · simulated \(reading.prediction.formatted(.number.precision(.significantDigits(1...5)))) \(reading.unit) · measured \(reading.measurement.formatted()) \(reading.unit)")
                                .font(.caption).textSelection(.enabled)
                            Text("Signed error \(reading.signedError.formatted(.number.precision(.significantDigits(1...5)))) \(reading.unit) · RMS \(reading.rms.formatted(.number.precision(.significantDigits(1...5)))) \(reading.unit) · \(reading.readings) readings · \(reading.excluded) excluded")
                            if reading.missingInInterval > 0 {
                                Text("\(reading.missingInInterval) blank sensor readings inside the selected time interval")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        NetworkSignalsView(trace:trace,primary:channel,sample:$session.sample,
                                           observations:session.measurement?.observations ?? [:], summaries:session.measurement?.summaries ?? [:],
                                           inspectionRequest:session.inspectionRequest)
                            .id(trace.project.nodes.map(\.id))
                        Text(trace.diagnostics.summary).font(.caption).textSelection(.enabled)
                    } else {
                        ContentUnavailableView("Run the experiment", systemImage: "chart.xyaxis.line",
                            description: Text("Plot a node over time and inspect individual samples."))
                    }
                }.padding(18).frame(minWidth: 270, maxWidth: .infinity, maxHeight: .infinity)
            }
            Divider()
            HStack {
                if session.busy { ProgressView().controlSize(.small) }
                Text(session.busy ? "Computing…" : session.status).textSelection(.enabled)
                Spacer()
            }.padding(10)
        }.frame(minWidth: 730, minHeight: 480).background(Color(nsColor: .windowBackgroundColor))
        .sheet(isPresented: $session.inspectingTraces, onDismiss: session.finishTraceInspection) {
            StudyErrorView(comparisons: session.measuredTraces, errorLimits: session.toleranceBinding, selectedID: session.inspectedComparisonID)
        }
    }

    private func field(_ title: String, _ value: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            TextField(title, text: value).labelsHidden().accessibilityLabel(title)
        }
    }
    private func nodePicker(_ title: String, _ selection: Binding<String>, _ kind: NetworkDomain) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Picker(title, selection: selection) {
                ForEach(session.draft.nodes.filter { $0.domain == kind }) { node in Text(node.name).tag(node.id) }
            }.labelsHidden()
        }
    }
}

@MainActor
final class NumiNetworkWindow: NSObject, NSWindowDelegate {
    private let session: NetworkSession
    private let window: NSWindow

    init(_ model: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) {
        session = NetworkSession(model, recording: recording)
        window = NSWindow(contentRect: NSRect(x: 0,y: 0,width: 900,height: 600),
                          styleMask: [.titled,.closable,.resizable], backing: .buffered, defer: false)
        super.init()
        window.title = "Network Experiment"
        window.contentView = NSHostingView(rootView: NetworkWorkbench(session: session))
        window.setContentSize(NSSize(width:980,height:680))
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()
    }
    var onStudy: ((DesignStudy) -> Void)? {
        get { session.onStudy }
        set { session.onStudy = newValue }
    }
    static func checkMeasurement(_ project: NetworkProject, csv: URL, snapshot: URL, settings: Bool = false, cutoff: Double? = nil, mapping: NetworkMeasurement.Mapping? = nil) throws {
        let application = NSApplication.shared
        application.setActivationPolicy(.accessory)
        application.finishLaunching()
        let editor = NumiNetworkWindow(project)
        editor.present()
        defer { editor.window.close() }
        var result: Result<[String:Any], Error>?
        Task {
            do {
                await editor.session.finishInitialRun()
                let temp = snapshot.deletingLastPathComponent().appendingPathComponent(UUID().uuidString, isDirectory: true)
                defer { try? FileManager.default.removeItem(at: temp) }
                try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
                let source = temp.appendingPathComponent(csv.lastPathComponent)
                try FileManager.default.copyItem(at: csv, to: source)
                var input = try NetworkMeasurement.Input(source)
                if let mapping {
                    let panel = NetworkColumnPanel(input: input, model: project, initial: mapping)
                    input.mapping = try panel.selection()
                    guard input.mapping == mapping else { throw NetworkError("The column picker changed the setup.") }
                }
                try await editor.session.loadMeasurement(input)
                guard let measurement = editor.session.measurement else { throw NetworkError("Measurement failed to open.") }
                try FileManager.default.removeItem(at: source)
                let original = measurement.report
                let documentURL = temp.appendingPathComponent("Measured experiment.numinet")
                guard editor.session.dirty else { throw NetworkError("Attaching measurements did not mark the experiment as edited.") }
                try editor.session.persist(to: documentURL)
                let doc = try NetworkDocument.read(documentURL)
                guard !editor.session.dirty, let attached = doc.recording,
                      try attached.input().csv.sha256 == original.sha256 else { throw NetworkError("Saved recording was lost.") }
                editor.session.replace(doc.model, recording: attached)
                await editor.session.finishInitialRun()
                guard try editor.session.measurement?.report.json() == original.json() else { throw NetworkError("Reopened comparison changed.") }
                guard let measured = editor.session.measurement, let trace = editor.session.trace,
                      let target = measured.report.channels.first(where: { abs($0.signedError) > 0 }) ?? measured.report.channels.first,
                      let comparison = measured.comparisons(trace: trace).first(where: { $0.signal.id == target.nodeID }) else { throw NetworkError("No recorded trace to inspect.") }
                let rule = StudyTolerance(maximum: 0, unit: comparison.signal.unit)
                editor.session.toleranceBinding.wrappedValue = [comparison.signal.id:rule]
                guard editor.session.dirty, editor.session.measurement != nil, editor.session.trace != nil else {
                    throw NetworkError("Setting an error limit interrupted the comparison.")
                }
                let limited = temp.appendingPathComponent("Limited network.numinet")
                try editor.session.persist(to: limited)
                guard try NetworkDocument.read(limited).recording?.errorTolerances?[comparison.signal.id] == rule else {
                    throw NetworkError("The measured network did not save its error limit.")
                }
                editor.session.moveHistory(redo: false)
                guard editor.session.draft.recording?.errorTolerances == nil, editor.session.measurement != nil else {
                    throw NetworkError("Undo lost the measured trace.")
                }
                editor.session.moveHistory(redo: true)
                guard editor.session.draft.recording?.errorTolerances?[comparison.signal.id] == rule, editor.session.trace != nil else {
                    throw NetworkError("Redo lost the saved limit.")
                }
                if settings && abs(target.signedError) > 0 {
                    editor.session.inspect(target)
                    editor.session.inspectTraces()
                    func firstOutsideButton() -> NSButton? {
                        var pending = [editor.window.attachedSheet?.contentView].compactMap { $0 }
                        while let view = pending.popLast() {
                            if view.identifier?.rawValue == "study.firstOutside" { return view as? NSButton }
                            pending.append(contentsOf: view.subviews)
                        }
                        return nil
                    }
                    for _ in 0..<90 where firstOutsideButton() == nil { try await Task.sleep(for: .milliseconds(50)) }
                    guard let button = firstOutsideButton() else { throw NetworkError("Could not inspect limits directly from the network.") }
                    if button.isEnabled { button.performClick(nil) }
                    for _ in 0..<40 where button.isEnabled { try await Task.sleep(for: .milliseconds(40)) }
                    guard !button.isEnabled else { throw NetworkError("The network did not select the first violating reading.") }
                    editor.session.inspectingTraces = false
                    for _ in 0..<80 where editor.window.attachedSheet != nil { try await Task.sleep(for: .milliseconds(50)) }
                }
                editor.session.clearMeasurement()
                guard editor.session.dirty && editor.session.attachedRecordingName == nil else { throw NetworkError("Removal was not recorded.") }
                editor.session.moveHistory(redo: false)
                await editor.session.run()
                guard !editor.session.dirty, try editor.session.measurement?.report.json() == original.json() else { throw NetworkError("Undo lost the embedded CSV.") }
                editor.session.moveHistory(redo: true)
                guard editor.session.attachedRecordingName == nil else { throw NetworkError("Redo did not remove the embedded CSV.") }
                editor.session.moveHistory(redo: false)
                await editor.session.run()
                if settings {
                    editor.session.draft.steps = String(project.steps == 10000 ? 9999 : project.steps+1)
                    guard editor.session.measurement == nil else { throw NetworkError("Stale comparison after editing.") }
                    await editor.session.run()
                    guard let edited = editor.session.measurement?.report, edited.sha256 == original.sha256,
                          edited.modelSHA256 != original.modelSHA256 else { throw NetworkError("Failed to rescore the edit.") }
                    editor.session.moveHistory(redo: false)
                    await editor.session.run()
                    guard let restored = editor.session.measurement,
                          try restored.report.json() == original.json() else { throw NetworkError("Undo did not recover the comparison.") }
                    var captured: DesignStudy?
                    editor.onStudy = { captured = $0 }
                    try editor.session.studyMeasurement()
                    guard var study = captured else { throw NetworkError("The workbench did not open the measured study.") }
                    guard let times = restored.observations[study.channel]?.time, let first = times.first, let last = times.last else {
                        throw NetworkError("Missing readings for the active signal.")
                    }
                    study.recordingFitEnd = cutoff ?? (first + (last-first) * 0.5)
                    let studyWindow = NumiStudyWindow(study, url: nil)
                    var receipt = try await studyWindow.checkRecordingRank(snapshot: snapshot)
                    receipt["restoredComparison"] = true
                    receipt["reopenedWithoutCSV"] = true
                    receipt["attachmentUndoRedo"] = true
                    result = .success(receipt)
                    return
                }
                var jumps = [[String:Any]]()
                for reading in measurement.report.channels {
                    editor.session.inspect(reading)
                    let node = project.nodes[editor.session.channel].id
                    guard node == reading.nodeID, editor.session.sample == reading.nearestFrame else {
                        throw NetworkError("Wrong inspected node or time.")
                    }
                    jumps.append(["nodeID":node, "frame":editor.session.sample, "time":reading.time])
                }
                guard let view = editor.window.contentView else { throw NetworkError("No network window.") }
                view.layoutSubtreeIfNeeded()
                view.displayIfNeeded()
                guard let image = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
                    throw NetworkError("Could not capture the network window.")
                }
                view.cacheDisplay(in: view.bounds, to: image)
                try image.representation(using: .png, properties: [:])?.write(to: snapshot)
                guard FileManager.default.fileExists(atPath:snapshot.path) else { throw NetworkError("Missing network window capture.") }
                result = .success(["jumps":jumps,"source":measurement.report.sha256,"reopenedWithoutCSV":true,"attachmentUndoRedo":true])
            } catch { result = .failure(error) }
        }
        let deadline = Date().addingTimeInterval(30)
        while result == nil && Date() < deadline { RunLoop.current.run(until:Date().addingTimeInterval(0.01)) }
        guard let result else { throw NetworkError("Measurement window timed out.") }
        print(String(decoding:try JSONSerialization.data(withJSONObject:result.get(),options:.sortedKeys),as:UTF8.self))
    }
    func prepareJournalCheck(undo:()->Void,redo:()->Void) throws {
        let raw = Data("time (s),supply (V)\n0,12\n2,12\n".utf8)
        let csv = try StudyCSV(data: raw)
        let mapping = try NetworkMeasurement.Mapping.automatic(csv, model: session.draft.project())
        let input = NetworkMeasurement.Input(file: "Recovery sensors.csv", csv: csv, mapping: mapping)
        session.draft.recording = .init(input, mapping: mapping)
        let before=session.draft
        session.removeNode("heater")
        let after=session.draft
        guard after.nodes.count==before.nodes.count-1,after.links.allSatisfy({ $0.heatNode != "heater" }) else { throw NetworkError("Incomplete topology edit.") }
        undo();guard session.draft==before else { throw NetworkError("Undo did not restore the deleted node and all connections.") }
        redo();guard session.draft==after else { throw NetworkError("Redo did not restore the edited topology.") }
        session.draft.duration="incomplete duration";session.slot?.flush()
    }
    func verifyRecoveredCheck() throws {
        guard session.dirty,session.draft.duration=="incomplete duration",!session.draft.nodes.contains(where:{ $0.id=="heater" }),
              session.draft.links.allSatisfy({ $0.heatNode != "heater" }) else { throw NetworkError("The network draft changed during recovery.") }
        session.draft.duration="200"
        let trace = try session.draft.project().simulate()
        guard let recording = session.draft.recording, recording.file == "Recovery sensors.csv",
              recording.data == Data("time (s),supply (V)\n0,12\n2,12\n".utf8) else { throw NetworkError("Recovery lost the original CSV.") }
        let result = try NetworkMeasurement(trace: trace, input: recording.input())
        guard result.report.channels.count == 1, result.report.channels[0].rms == 0 else { throw NetworkError("Recovered measurement mapping changed.") }
        session.replace(.example(.thermal))
    }
    func compare() { session.compare() }
    var canUndo:Bool { session.history.canUndo && !session.busy }
    var canRedo:Bool { session.history.canRedo && !session.busy }
    func editHistory(redo:Bool) { session.moveHistory(redo:redo) }
    func restore(_ slot:RecoverySlot) throws { try session.restore(slot) }
    func finish() { session.finish() }
    var onClose: (() -> Void)?
    var isKey: Bool {
        if let key=NSApp.keyWindow { return key === window }
        return NSApp.orderedWindows.first(where:{ $0.isVisible && $0.canBecomeKey }) === window
    }
    func present() {
        window.makeKeyAndOrderFront(nil)
        session.runInitialSettings()
    }
    func show(_ model: NetworkProject, recording: NetworkMeasurement.Attachment? = nil) -> Bool {
        window.makeKeyAndOrderFront(nil)
        guard session.confirmDiscard() else { return false }
        session.replace(model, recording: recording)
        return true
    }
    func close() { window.performClose(nil) }
    func mayQuit() -> Bool { session.confirmDiscard() }
    func check(_ expected: NetworkProject, recording: NetworkMeasurement.Attachment? = nil, _ completion: @escaping (Bool) -> Void) {
        Task {
            await session.finishInitialRun()
            window.contentView?.layoutSubtreeIfNeeded()
            window.contentView?.displayIfNeeded()
            guard let trace = session.trace, window.isVisible, trace.project.domain == expected.domain else { completion(false); return }
            do {
                let reference = try expected.simulate()
                guard trace.csv == reference.csv, trace.rows.count == expected.steps + 1 else { completion(false); return }
                if let recording {
                    let independent = try NetworkMeasurement(trace: reference, input: recording.input())
                    completion(try session.measurement?.report.json() == independent.report.json())
                } else { completion(session.attachedRecordingName == nil) }
            } catch { completion(false) }
        }
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool { session.confirmDiscard() }
    func windowWillClose(_ notification: Notification) { finish();onClose?() }
}
