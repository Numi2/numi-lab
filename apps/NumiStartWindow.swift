import AppKit

@MainActor
enum NumiRecentDocuments {
    static let supportedExtensions = Set(["numicloth", "numibench", "numieffort", "numistudy", "numinet", "numiproject", "urdf", "xml"] + NumiSPICE.extensions)

    static func opensInWorkbench(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        return supportedExtensions.contains(ext) && !["numiproject", "xml", "urdf"].contains(ext)
    }

    static func remember(_ url: URL) {
        guard supportedExtensions.contains(url.pathExtension.lowercased()), !CommandLine.arguments.contains("--check") else { return }
        let file = url.standardizedFileURL
        UserDefaults.standard.set(file.path, forKey: "NumiLastStudy")
        NSDocumentController.shared.noteNewRecentDocumentURL(file)
    }

    static func available(_ urls: [URL]) -> [URL] {
        var seen = Set<URL>()
        return urls.filter { $0.isFileURL }.map(\.standardizedFileURL).filter {
            supportedExtensions.contains($0.pathExtension.lowercased()) && seen.insert($0).inserted && FileManager.default.fileExists(atPath: $0.path)
        }
    }

    static var current: [URL] {
        let last = UserDefaults.standard.string(forKey: "NumiLastStudy").map { URL(fileURLWithPath: $0) }
        return available([last].compactMap { $0 } + NSDocumentController.shared.recentDocumentURLs)
    }
}

@MainActor
final class NumiStartWindow: NSObject, NSTableViewDataSource, NSTableViewDelegate, NSSearchFieldDelegate {
    enum Example: CaseIterable {
        case lift, measuredLift, pendulum, mechanism, viewer, panda, effort, cloth, circuit, cooling, heaterNetwork, coupledHeaters, heater, fit

        var description: (group: Category, title: String, keywords: String) {
            switch self {
            case .lift: return (.mechanics, "Design a motor-driven lift", "motor load mass speed pulley")
            case .measuredLift: return (.mechanics, "Compare a lift with measured sensors", "measurement hardware position current force")
            case .pendulum: return (.mechanics, "Study pendulum travel limits", "drive sweep angle design")
            case .mechanism: return (.mechanics, "Inspect an external mechanism…", "open import joints MJCF URDF robot model")
            case .viewer: return (.robotics, "Open the 3D scene viewer", "drone flight robot scene library")
            case .panda: return (.robotics, "Run the Panda tabletop grasp", "Franka gripper robot contact")
            case .effort: return (.robotics, "Compare Panda joint torque with measurements", "Franka robot sensor effort hardware")
            case .cloth: return (.robotics, "Fold a towel with Panda (experimental)", "deformable fabric fingertips force contact Franka")
            case .circuit: return (.electrical, "Explore an RC circuit", "electrical resistor capacitor voltage SPICE network")
            case .cooling: return (.thermal, "Simulate a cooling block", "heat temperature thermal network ambient")
            case .coupledHeaters: return (.thermal, "Explore heat transfer between two heaters", "TCLab two sensors measured temperature logger thermal coupling")
            case .heaterNetwork: return (.thermal, "Simulate a resistive heater", "electrothermal Joule heating circuit network")
            case .heater: return (.thermal, "Study heater resistance and temperature limits", "35 °C design sweep electrothermal")
            case .fit: return (.thermal, "Fit a heater step from CSV…", "measurement data log thermal identification")
            }
        }
    }

    enum Category: String, CaseIterable {
        case all = "All", mechanics = "Mechanics", robotics = "Robotics and cloth"
        case electrical = "Electrical circuits", thermal = "Thermal and electrothermal"

        var tabTitle: String {
            switch self {
            case .all, .mechanics: return rawValue
            case .robotics: return "Robotics"
            case .electrical: return "Circuits"
            case .thermal: return "Thermal"
            }
        }
    }

    private enum Row: Equatable {
        case heading(String), recent(URL), example(Example)
        var selectable: Bool {
            if case .heading = self { return false }
            return true
        }
    }

    private let window: NSWindow
    private let search = NSSearchField()
    private let categories = NSSegmentedControl()
    private let table = NSTableView()
    private let launch = NSButton()
    private let openFile: () -> Void
    private let reopen: (URL) -> Void
    private let actions: [Example: () -> Void]
    private let recent: [URL]
    private var rows: [Row] = []

    init(actions: [Example: () -> Void], recent: [URL], openFile: @escaping () -> Void,
         reopen: @escaping (URL) -> Void) {
        self.actions = actions
        self.recent = NumiRecentDocuments.available(recent)
        self.openFile = openFile
        self.reopen = reopen
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 570, height: 550),
                          styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
        super.init()
        window.title = "Numi Lab — Start Here"
        window.isReleasedWhenClosed = false
        window.contentMinSize = NSSize(width: 420, height: 320)
        search.placeholderString = "Search experiments and recent files"
        search.setAccessibilityLabel("Search experiments and recent files")
        search.delegate = self
        search.sendsSearchStringImmediately = true
        categories.segmentCount = Category.allCases.count
        categories.trackingMode = .selectOne
        categories.segmentStyle = .rounded
        categories.target = self
        categories.action = #selector(filterCategory)
        categories.setAccessibilityLabel("Experiment domain")
        for (index, category) in Category.allCases.enumerated() {
            categories.setLabel(category.tabTitle, forSegment: index)
        }
        categories.selectedSegment = 0
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .bezelBorder
        let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("experiment"))
        column.resizingMask = .autoresizingMask
        table.addTableColumn(column)
        table.headerView = nil
        table.columnAutoresizingStyle = .lastColumnOnlyAutoresizingStyle
        table.style = .fullWidth
        table.floatsGroupRows = false
        table.usesAlternatingRowBackgroundColors = false
        table.setAccessibilityLabel("Experiments and recent files")
        table.delegate = self
        table.dataSource = self
        table.target = self
        table.doubleAction = #selector(openDoubleClickedRow)
        scroll.documentView = table

        let browse = NSButton(title: "Open File…", target: self, action: #selector(browseFiles))
        launch.title = "Open"
        launch.bezelStyle = .rounded
        launch.target = self
        launch.action = #selector(openSelectedRow)
        launch.keyEquivalent = "\r"
        let area = window.contentView!
        for v in [search, categories, scroll, browse, launch] as [NSView] {
            v.translatesAutoresizingMaskIntoConstraints = false
            area.addSubview(v)
        }
        NSLayoutConstraint.activate([
            search.topAnchor.constraint(equalTo: area.topAnchor, constant: 16),
            search.leadingAnchor.constraint(equalTo: area.leadingAnchor, constant: 18),
            search.trailingAnchor.constraint(equalTo: area.trailingAnchor, constant: -18),
            scroll.leadingAnchor.constraint(equalTo: search.leadingAnchor), scroll.trailingAnchor.constraint(equalTo: search.trailingAnchor),
            categories.topAnchor.constraint(equalTo: search.bottomAnchor, constant: 8),
            categories.leadingAnchor.constraint(equalTo: search.leadingAnchor),
            scroll.topAnchor.constraint(equalTo: categories.bottomAnchor, constant: 8),
            scroll.bottomAnchor.constraint(equalTo: browse.topAnchor, constant: -12),
            browse.leadingAnchor.constraint(equalTo: search.leadingAnchor),
            browse.bottomAnchor.constraint(equalTo: area.bottomAnchor, constant: -14),
            launch.trailingAnchor.constraint(equalTo: search.trailingAnchor),
            launch.centerYAnchor.constraint(equalTo: browse.centerYAnchor), launch.widthAnchor.constraint(greaterThanOrEqualToConstant: 84)
        ])
        window.setContentSize(NSSize(width: 570, height: 550))
        window.initialFirstResponder = search
        window.center()
        reload()
    }

    private func reload() {
        let previous = rows.indices.contains(table.selectedRow) ? rows[table.selectedRow] : nil
        let words = search.stringValue.split(whereSeparator: \.isWhitespace).map(String.init)
        func matches(_ text: String) -> Bool { words.allSatisfy { text.localizedStandardContains($0) } }
        rows.removeAll()
        let category = Category.allCases[categories.selectedSegment]
        let files = category == .all ? recent.filter { matches($0.path) } : []
        if !files.isEmpty { rows.append(.heading("Recent files")); rows += files.map(Row.recent) }
        var previousGroup: Category?
        for example in Example.allCases where actions[example] != nil {
            let item = example.description
            guard category == .all || category == item.group else { continue }
            guard matches([item.group.rawValue, item.title, item.keywords].joined(separator: " ")) else { continue }
            if item.group != previousGroup { rows.append(.heading(item.group.rawValue)); previousGroup = item.group }
            rows.append(.example(example))
        }
        if rows.isEmpty { rows.append(.heading("No matching experiments or files")) }
        table.reloadData()
        let index = previous.flatMap { rows.firstIndex(of: $0) } ?? rows.firstIndex(where: \.selectable)
        if let index {
            select(index)
            if index == rows.firstIndex(where: \.selectable) { table.scrollRowToVisible(0) }
        } else { table.deselectAll(nil) }
        launch.isEnabled = index != nil
    }

    private func select(_ index: Int) {
        table.selectRowIndexes(IndexSet(integer: index), byExtendingSelection: false)
        table.scrollRowToVisible(index)
    }

    func numberOfRows(in tableView: NSTableView) -> Int { rows.count }
    func tableView(_ tableView: NSTableView, shouldSelectRow row: Int) -> Bool { rows[row].selectable }
    func tableView(_ tableView: NSTableView, isGroupRow row: Int) -> Bool { !rows[row].selectable }
    func tableView(_ tableView: NSTableView, heightOfRow row: Int) -> CGFloat { rows[row].selectable ? 28 : 24 }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        let label = NSTextField(labelWithString: "")
        label.lineBreakMode = .byTruncatingMiddle
        switch rows[row] {
        case .heading(let title):
            label.stringValue = title
            label.font = .systemFont(ofSize: NSFont.smallSystemFontSize, weight: .semibold)
            label.textColor = .secondaryLabelColor
        case .example(let example): label.stringValue = example.description.title
        case .recent(let url):
            let duplicate = recent.contains { $0 != url && $0.lastPathComponent == url.lastPathComponent }
            let parent = (url.deletingLastPathComponent().path as NSString).abbreviatingWithTildeInPath
            label.stringValue = duplicate ? "\(url.lastPathComponent)   ·   \(parent)" : url.lastPathComponent
            label.toolTip = url.path
        }
        let cell = NSTableCellView()
        label.translatesAutoresizingMaskIntoConstraints = false
        cell.addSubview(label)
        cell.textField = label
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: cell.leadingAnchor, constant: 8),
            label.trailingAnchor.constraint(equalTo: cell.trailingAnchor, constant: -8),
            label.centerYAnchor.constraint(equalTo: cell.centerYAnchor)
        ])
        return cell
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        launch.isEnabled = rows.indices.contains(table.selectedRow) && rows[table.selectedRow].selectable
    }

    @objc private func filterCategory() { reload() }
    func controlTextDidChange(_ notification: Notification) { reload() }
    func control(_ control: NSControl, textView: NSTextView, doCommandBy command: Selector) -> Bool {
        if command == #selector(NSResponder.insertNewline(_:)) { openSelectedRow(); return true }
        let direction: Int
        switch command {
        case #selector(NSResponder.moveUp(_:)): direction = -1
        case #selector(NSResponder.moveDown(_:)): direction = 1
        default: return false
        }
        var index = table.selectedRow + direction
        while rows.indices.contains(index) {
            if rows[index].selectable { select(index); break }
            index += direction
        }
        return true
    }

    @objc private func browseFiles() { openFile() }
    var filePanelParent: NSWindow? { window.isKeyWindow ? window : nil }
    @objc private func openDoubleClickedRow() {
        if rows.indices.contains(table.clickedRow), rows[table.clickedRow].selectable { activate(rows[table.clickedRow]) }
    }
    @objc private func openSelectedRow() {
        if rows.indices.contains(table.selectedRow) { activate(rows[table.selectedRow]) }
    }
    private func activate(_ row: Row) {
        switch row {
        case .heading: return
        case .example(let example): window.orderOut(nil); actions[example]?()
        case .recent(let url): window.orderOut(nil); reopen(url)
        }
    }
    func present() { window.makeKeyAndOrderFront(nil); window.makeFirstResponder(search) }
    var isKey: Bool { window.isKeyWindow }
    func close() { window.close() }
    func checkButton(_ example: Example) -> Bool {
        guard window.isVisible else { return false }
        search.stringValue = example.description.title
        reload()
        guard rows.indices.contains(table.selectedRow), rows[table.selectedRow] == .example(example) else { return false }
        launch.performClick(nil)
        return true
    }
}

// Exercise the native controls and capture their actual layout on the release Macs.
extension NumiStartWindow {
    static func checkLibrary(image: URL) throws {
        let application = NSApplication.shared
        application.setActivationPolicy(.accessory)
        application.finishLaunching()
        let files = FileManager.default
        let root = image.deletingLastPathComponent().appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? files.removeItem(at: root) }
        var documents: [URL] = []
        for (folder, domain) in [("Thermal", NetworkDomain.thermal), ("Electrical", .electrical)] {
            let dir = root.appendingPathComponent(folder, isDirectory: true)
            try files.createDirectory(at: dir, withIntermediateDirectories: true)
            let url = dir.appendingPathComponent("Bench.numinet")
            try NetworkProject.example(domain).save(url)
            documents.append(url)
        }
        let missing = root.appendingPathComponent("Deleted.numinet")
        let csv = root.appendingPathComponent("Trace.csv")
        try Data().write(to: csv)
        var selected: Example?
        var reopened: URL?
        var browseCount = 0
        var actions: [Example: () -> Void] = [:]
        for example in Example.allCases { actions[example] = { selected = example } }
        let picker = NumiStartWindow(actions: actions, recent: documents + [documents[0], missing, csv],
                                    openFile: { browseCount += 1 }, reopen: { reopened = $0 })
        defer { picker.close() }
        picker.present()
        func ensure(_ good: Bool, _ message: String) throws {
            if !good { throw NetworkError("Experiment library check failed · " + message) }
        }
        func type(_ text: String) throws -> NSTextView {
            picker.window.makeFirstResponder(picker.search)
            guard let editor = picker.search.currentEditor() as? NSTextView else { throw NetworkError("Missing search editor.") }
            editor.selectAll(nil)
            editor.insertText(text, replacementRange: editor.selectedRange())
            return editor
        }
        try ensure(picker.recent == documents.map(\.standardizedFileURL), "Recent file filtering")
        let labels = picker.rows.enumerated().compactMap { index, row -> String? in
            guard case .recent = row, let view = picker.tableView(picker.table, viewFor: picker.table.tableColumns[0], row: index) as? NSTableCellView else { return nil }
            return view.textField?.stringValue
        }
        try ensure(labels.count == 2 && labels[0] != labels[1], "Equal filenames have distinct labels")

        for (index, category) in Category.allCases.enumerated() where category != .all {
            picker.categories.selectedSegment = index
            _ = picker.categories.sendAction(picker.categories.action!, to: picker)
            let expected = Example.allCases.filter { $0.description.group == category }.map(Row.example)
            try ensure(picker.rows.filter(\.selectable) == expected && !expected.isEmpty, "Domain filter " + category.rawValue)
        }
        picker.categories.selectedSegment = 0
        picker.filterCategory()
        var editor = try type("no_such_experiment")
        try ensure(picker.rows.count == 1 && !picker.launch.isEnabled && picker.table.selectedRow == -1, "Empty search state")
        _ = picker.control(picker.search, textView: editor, doCommandBy: #selector(NSResponder.insertNewline(_:)))
        try ensure(picker.window.isVisible && selected == nil && reopened == nil, "Empty search activated a row")
        editor = try type("fInGeRtIpS cloth")
        try ensure(picker.rows.filter(\.selectable) == [.example(.cloth)], "Multiword cloth search")
        _ = picker.control(picker.search, textView: editor, doCommandBy: #selector(NSResponder.insertNewline(_:)))
        try ensure(selected == .cloth && !picker.window.isVisible, "Return did not open the selected experiment")

        picker.present()
        editor = try type("Bench.numinet")
        try ensure(picker.rows.filter(\.selectable).count == 2, "Duplicate filename search")
        _ = picker.control(picker.search, textView: editor, doCommandBy: #selector(NSResponder.moveDown(_:)))
        _ = picker.control(picker.search, textView: editor, doCommandBy: #selector(NSResponder.insertNewline(_:)))
        try ensure(reopened == documents[1].standardizedFileURL, "Keyboard opened the wrong recent file")
        let network = try NetworkProject.read(documents[1])
        let trace = try network.simulate()
        try ensure(network.domain == .electrical && trace.rows.count == network.steps + 1, "Reopened circuit failed")

        for example in Example.allCases {
            picker.present()
            selected = nil
            try ensure(picker.checkButton(example) && selected == example, "Missing action for " + example.description.title)
        }

        let gallery = NumiStartWindow(actions: actions, recent: [], openFile: {}, reopen: { _ in })
        gallery.present()
        defer { gallery.close() }
        guard let content = gallery.window.contentView else { throw NetworkError("Missing window content.") }
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.25))
        // Headless macOS can constrain a test window to the minimum height.
        // Snapshot the layout at the default desktop size.
        gallery.window.contentMinSize = NSSize(width: 570, height: 550)
        gallery.window.setContentSize(NSSize(width: 570, height: 550))
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.12))
        content.layoutSubtreeIfNeeded()
        gallery.table.scrollRowToVisible(0)
        gallery.window.display()
        CATransaction.flush()
        guard let rep = content.bitmapImageRepForCachingDisplay(in: content.bounds) else { throw NetworkError("Missing library image.") }
        content.cacheDisplay(in: content.bounds, to: rep)
        let preview = NSImage(size: content.bounds.size, flipped: false) { bounds in
            let dark = gallery.window.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            NSColor(white: dark ? 0.16 : 0.94, alpha: 1).setFill()
            bounds.fill()
            rep.draw(in: bounds, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
            return true
        }
        guard let bytes = preview.tiffRepresentation, let bitmap = NSBitmapImageRep(data: bytes),
              let png = bitmap.representation(using: .png, properties: [:]) else { throw NetworkError("Missing library image data.") }
        try png.write(to: image, options: .atomic)
        print("Library layout", content.bounds.size, "native displays", NSScreen.screens.count)
        actions[.cloth] = nil
        let standard = NumiStartWindow(actions: actions, recent: [], openFile: { browseCount += 1 }, reopen: { _ in })
        defer { standard.close() }
        standard.present()
        try ensure(!standard.checkButton(.cloth), "Unavailable cloth example")
        standard.browseFiles()
        try ensure(browseCount == 1 && standard.window.isVisible, "Cancelling file selection loses the library")
        print("Verified \(Example.allCases.count) experiment routes, multiword search, keyboard navigation, duplicate filenames, unavailable files and optional cloth.")
    }
}
