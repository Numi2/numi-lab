import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

private let networkType = UTType(exportedAs: "com.numilab.network", conformingTo: .json)

private struct NetworkDraft: Equatable {
    struct Node: Identifiable, Equatable {
        var id = UUID().uuidString
        var name: String
        var domain: NetworkDomain
        var initial: String
        var fixed: Bool
        var capacity: String
        var source: String
    }
    struct Link: Identifiable, Equatable {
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

    init(_ model: NetworkProject) {
        domain = model.domain
        duration = String(model.duration)
        steps = String(model.steps)
        nodes = model.nodes.map { Node(id: $0.id, name: $0.name, domain: $0.domain ?? model.domain, initial: String($0.initial),
                                       fixed: $0.capacity == nil, capacity: String($0.capacity ?? 1), source: String($0.source)) }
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
        let model = try NetworkProject(domain: domain, duration: number(duration,"duration"), steps: count,
            nodes: nodes.map { node in
                try .init(id: node.id, name: node.name, initial: number(node.initial,"initial value"),
                          capacity: node.fixed ? nil : number(node.capacity, "capacity"),
                          source: node.fixed ? 0 : number(node.source,"source"), domain: domain == .electrothermal ? node.domain : nil)
            }, links: links.map { try .init(from: $0.from, to: $0.to, resistance: number($0.resistance,"resistance"), heatNode: $0.heatNode.isEmpty ? nil : $0.heatNode) })
        try model.validate()
        return model
    }
}

@MainActor
private final class NetworkSession: ObservableObject {
    @Published var draft: NetworkDraft {
        didSet { trace = nil; status = ""; revision += 1 }
    }
    private var saved: NetworkDraft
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
    init(_ model: NetworkProject) {
        let draft = NetworkDraft(model)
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
    func replace(_ model: NetworkProject) {
        let next = NetworkDraft(model)
        draft = next
        saved = next
        channel = next.nodes.firstIndex { !$0.fixed } ?? 0
        runInitialSettings()
    }
    @discardableResult func save() -> Bool {
        do {
            let project = try draft.project()
            let panel = NSSavePanel()
            panel.allowedContentTypes = [networkType]
            panel.nameFieldStringValue = project.domain.title + ".numinet"
            guard panel.runModal() == .OK, let url = panel.url else { return false }
            try project.save(url)
            saved = draft
            status = "Saved \(url.lastPathComponent)"
            return true
        } catch { status = error.localizedDescription; return false }
    }
    func open() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [networkType] + NumiSPICE.extensions.compactMap { UTType(filenameExtension:$0) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let model = try NetworkProject.read(url)
            if confirmDiscard() { replace(model); status = "Opened \(url.lastPathComponent)" }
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
        draft.links.removeAll { $0.from == id || $0.to == id }
        for i in draft.links.indices where draft.links[i].heatNode == id { draft.links[i].heatNode = "" }
        draft.nodes.removeAll { $0.id == id }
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
                        let sample = min(session.sample,trace.rows.count-1)
                        let quantity = trace.project.nodes[channel].domain ?? domain
                        Picker("Plot", selection: $session.channel) {
                            ForEach(trace.project.nodes.indices, id: \.self) { i in Text(trace.project.nodes[i].name).tag(i) }
                        }
                        let points = Array(stride(from: 0, to: trace.project.steps, by: max(1,trace.project.steps/600))) + [trace.project.steps]
                        Chart {
                            ForEach(points, id: \.self) { i in
                                LineMark(x: .value("Time", trace.time(i)), y: .value(quantity.quantity, trace.rows[i][channel]))
                            }
                            PointMark(x: .value("Time",trace.time(sample)), y: .value(quantity.quantity, trace.rows[sample][channel]))
                        }.chartXAxisLabel("Time (s)").chartYAxisLabel("\(quantity.quantity) (\(quantity.unit))")
                        Slider(value: Binding(get: { Double(sample) }, set: { session.sample = Int($0.rounded()) }),
                               in: 0...Double(trace.project.steps)).accessibilityLabel("Inspect sample")
                        Text("\(trace.time(sample).formatted()) s     \(trace.rows[sample][channel].formatted(.number.precision(.significantDigits(1...8)))) \(quantity.unit)")
                            .font(.body.monospacedDigit())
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
        }.frame(minWidth: 730, minHeight: 480)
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

    init(_ model: NetworkProject) {
        session = NetworkSession(model)
        window = NSWindow(contentRect: NSRect(x: 0,y: 0,width: 900,height: 600),
                          styleMask: [.titled,.closable,.resizable], backing: .buffered, defer: false)
        super.init()
        window.title = "Network Experiment"
        window.contentView = NSHostingView(rootView: NetworkWorkbench(session: session))
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()
    }
    var onStudy: ((DesignStudy) -> Void)? {
        get { session.onStudy }
        set { session.onStudy = newValue }
    }
    func compare() { session.compare() }
    var onClose: (() -> Void)?
    var isKey: Bool { window.isKeyWindow }
    func present() {
        window.makeKeyAndOrderFront(nil)
        session.runInitialSettings()
    }
    func show(_ model: NetworkProject) {
        window.makeKeyAndOrderFront(nil)
        if session.confirmDiscard() { session.replace(model) }
    }
    func close() { window.performClose(nil) }
    func mayQuit() -> Bool { session.confirmDiscard() }
    func check(_ expected: NetworkProject, _ completion: @escaping (Bool) -> Void) {
        Task {
            await session.finishInitialRun()
            window.contentView?.layoutSubtreeIfNeeded()
            window.contentView?.displayIfNeeded()
            guard let trace = session.trace, window.isVisible, trace.project.domain == expected.domain else { completion(false); return }
            do {
                let reference = try expected.simulate()
                completion(trace.csv == reference.csv && trace.rows.count == expected.steps + 1)
            } catch { completion(false) }
        }
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool { session.confirmDiscard() }
    func windowWillClose(_ notification: Notification) { onClose?() }
}
