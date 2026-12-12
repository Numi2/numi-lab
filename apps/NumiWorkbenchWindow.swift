import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

extension UTType { static let numiBench = UTType(exportedAs: "com.numilab.workbench") }
@MainActor
final class BenchWindow: NSObject, NSWindowDelegate {
  let window: NSWindow
  var onClose: (() -> Void)?
  var check: (() -> Bool)?
  init(_ doc: BenchProject, name: String, probe: MechanismPresentationProbe? = nil) {
    window = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 960, height: 710),
      styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false
    )
    super.init()
    window.title = name
    window.isReleasedWhenClosed = false
    window.delegate = self
    window.contentView = NSHostingView(rootView: BenchView(doc: doc, probe: probe))
    window.center()
    check = { (try? doc.verify()) != nil }
  }
  private func identifiedView(_ id: String) -> NSView? {
    var pending = [window.contentView].compactMap { $0 }
    while let node = pending.popLast() {
      if node.identifier?.rawValue == id { return node }
      pending.append(contentsOf: node.subviews)
    }
    return nil
  }

  func clickMechanismRun() -> Bool {
    guard let button = identifiedView("mechanism.run") as? NSButton, button.isEnabled, !button.visibleRect.isEmpty else { return false }
    // Dispatch the same control action as mouse-up. performClick additionally
    // animates a synthetic button flash on the main thread.
    return button.sendAction(button.action, to: button.target)
  }
  func checkLiftReadings(_ lift: LiftRecord) async -> Bool {
    guard let trial = lift.trials.first, let peak = lift.score(0, 0)?.worstSample else { return false }
    let rows = trial.samples.indices.filter { trial.samples[$0].position != nil }
    guard let last = rows.last else { return false }
    let forward = last > peak
    guard let neighbor = forward ? rows.first(where: { $0 > peak }) : rows.last(where: { $0 < peak }) else { return false }
    let direction = forward ? "lift.nextReading" : "lift.previousReading"
    let reverse = forward ? "lift.previousReading" : "lift.nextReading"
    var state = 0
    for _ in 0..<80 {
      switch state {
      case 0:
        if let button = identifiedView("lift.inspectPeak") as? NSButton {
          button.performClick(nil); state = 1
        }
      case 1:
        if let button = identifiedView(direction) as? NSButton,
           button.toolTip == "Go to logger reading " + String(neighbor + 1) {
          button.performClick(nil); state = 2
        }
      default:
        if let button = identifiedView(reverse) as? NSButton,
           button.toolTip == "Go to logger reading " + String(peak + 1) { return true }
      }
      try? await Task.sleep(for: .milliseconds(75))
    }
    return false
  }
  func checkCurrentComparison(_ lift: LiftRecord) async throws -> Bool {
    var other = lift
    other.currentResponse?.stopForecastEnabled = !(lift.currentResponse?.usesStopForecast ?? false)
    try other.run()
    guard let first = lift.score(0, 5), let second = other.score(0, 5),
          first.rms != second.rms else { return false }
    let firstPeak = "Inspect logger reading " + String(first.worstSample + 1)
    let secondPeak = "Inspect logger reading " + String(second.worstSample + 1)
    let initialTitle = lift.currentResponse?.usesStopForecast == true ? "Use electrical response" : "Use end-stop response"
    var state = 0
    for _ in 0..<120 {
      if state == 0, let inspect = identifiedView("lift.inspectCurrent") as? NSButton {
        inspect.performClick(nil); state = 1
      } else if let mode = identifiedView("lift.chooseForecast") as? NSButton, mode.isEnabled,
                let peak = identifiedView("lift.inspectPeak") as? NSButton {
        if state == 1 && mode.title == initialTitle && peak.toolTip == firstPeak {
          mode.performClick(nil); state = 2
        } else if state == 2 && mode.title != initialTitle && peak.toolTip == secondPeak {
          peak.performClick(nil); mode.performClick(nil); state = 3
        } else if state == 3 && mode.title == initialTitle && peak.toolTip == firstPeak { return true }
      }
      try? await Task.sleep(for: .milliseconds(75))
    }
    return false
  }
  // Drive the visible native button, then wait for SceneKit to install the selected peak frame.
  func checkPeakButton() async -> Bool {
    var pressed = false
    for _ in 0..<40 {
      if !pressed, let button = identifiedView("recording.inspectPeak") as? NSButton {
        button.performClick(nil)
        pressed = true
      }
      if pressed, identifiedView("recording.focusedScene") != nil { return true }
      try? await Task.sleep(for: .milliseconds(100))
    }
    return false
  }
  func present() { window.makeKeyAndOrderFront(nil) }
  func windowWillClose(_ notification: Notification) { onClose?() }
}
private struct PlotPoint: Identifiable {
  var id: Int
  var time: Double
  var value: Double
  var series: String
}
@MainActor @Observable
private final class MechanismPlayback {
  var fraction = 0.0
  var playing = false
}

@MainActor
private func numiPlayTrajectory(from initial: Double, seconds: Double, update: (Double) -> Void) async {
  guard seconds > 0 else { return }
  let start = ProcessInfo.processInfo.systemUptime
  while !Task.isCancelled {
    let fraction = min(1, initial + (ProcessInfo.processInfo.systemUptime - start) / seconds)
    update(fraction)
    if fraction >= 1 { return }
    do { try await Task.sleep(for: .milliseconds(33)) } catch { return }
  }
}

private struct MechanismPlayer: View {
  let model: MechanismRecord
  let playback: MechanismPlayback
  let display: MechanismDisplay
  @Binding var focus: LogFocus?
  @Binding var focusedScore: ChannelScore?
  let ticket: Int
  let probe: MechanismPresentationProbe?

  var body: some View {
    VStack {
      MechanismPreview(model: model, fraction: playback.fraction, focus: focus, ticket: ticket, probe: probe, display: display).frame(
        minHeight: 150, maxHeight: 250
      )
      HStack {
        Button(playback.playing ? "Pause" : "Play") {
          if !playback.playing && playback.fraction >= 1 { playback.fraction = 0 }
          focus = nil
          focusedScore = nil
          playback.playing.toggle()
        }
        Slider(
          value: Binding(
            get: { playback.fraction },
            set: {
              playback.fraction = $0
              focus = nil
              focusedScore = nil
              playback.playing = false
            }), in: 0...1
        )
        .accessibilityLabel("Mechanism replay time")
        Text(playback.fraction.formatted(.percent.precision(.fractionLength(0))))
      }
    }
    .task(id: "\(playback.playing)-\(ticket)") {
      guard playback.playing, let header = model.inventory.prefix(while: { $0 != "\n" }).split(separator: "\t").last,
            let step = Double(header) else { return }
      await numiPlayTrajectory(from: playback.fraction, seconds: step * Double(model.steps)) {
        playback.fraction = $0
        if $0 >= 1 { playback.playing = false }
      }
    }
  }
}

private struct BenchView: View {
  @State var doc: BenchProject
  let probe: MechanismPresentationProbe?
  @State private var display = MechanismDisplay()
  @State private var displayedRun = 0
  @State private var forceSamples = [Double]()
  @State private var signalNames = [String]()
  @State private var bodyNames = [String]()
  @State private var sweepParameter = MechanismSweep.Parameter.drive
  @State private var sweepValues = "0.04, 0.08, 0.12"
  @State private var trial = 0
  @State private var channel = 0
  @State private var busy = false
  @State private var status = ""
  @State private var changed = false
  @State private var importURL: URL?
  @State private var headers: [String] = []
  @State private var mapping = LiftMapping()
  @State private var forFit = false
  @State private var mapOpen = false
  @State private var encoderCurrent = [Double?]()
  @State private var currentScore: (rms: Double, peak: Double, count: Int, worstSample: Int)?
  @State private var worstTrial: Int?
  @State private var signalPoints: [PlotPoint] = []
  @State private var sparseMeasurements = false
  @State private var measuredRows = [Int]()
  @State private var advanced = LiftParameters()
  @State private var massText = ""
  @State private var driveText = ""
  @State private var rangeEdits = ""
  @State private var bodyID = 0
  @State private var backend = "projected"
  @State private var selectedQ = 0
  @State private var mechanismPlayback = MechanismPlayback()
  @State private var fraction = 0.0
  @State private var playing = false
  @State private var heightBounds = 0.0...1.0
  @State private var durationSteps = 100
  @State private var draft: RecordingDraft?
  @State private var analysis: LogAnalysis?
  @State private var focus: LogFocus?
  @State private var focusedScore: ChannelScore?
  private func refreshRecording() {
    focus = nil
    focusedScore = nil
    mechanismPlayback.playing = false
    playing = false
    if let m = doc.mechanism, m.recording != nil {
      sweepParameter = .mass
      do { analysis = try LogAnalysis(m) } catch {
        analysis = nil
        status = error.localizedDescription
      }
    } else {
      analysis = nil
    }
    durationSteps = doc.mechanism?.steps ?? durationSteps
  }
  private func chooseRecording(remap: Bool = false) {
    guard let mechanism = doc.mechanism else { return }
    var file: URL?
    if !remap {
      let panel = NSOpenPanel()
      panel.allowedContentTypes = [.commaSeparatedText]
      guard panel.runModal() == .OK, let url = panel.url else { return }
      file = url
    }
    let source = file
    busy = true
    Task {
      do {
        draft = try await Task.detached(priority: .userInitiated) {
          try RecordingDraft(mechanism, source)
        }.value
      } catch { status = error.localizedDescription }
      busy = false
    }
  }
  private func attach(_ recording: ControlRecording?) {
    execute { input in
      var result = input
      result.mechanism!.recording = recording
      if recording == nil { result.mechanism!.steps = 100 }
      try result.run()
      return result
    }
  }
  private func inspect(_ j: Int) {
    guard let a = analysis, let f = a.focus(j) else { return }
    mechanismPlayback.playing = false
    let score = a.scores[j]
    mechanismPlayback.fraction = Double(score.step ?? 0) / Double(a.data.steps)
    focus = f
    focusedScore = score
  }
  private func refresh() {
    var pts = [PlotPoint]()
    if let lift = doc.lift, lift.trials.indices.contains(trial),
      lift.predictions.indices.contains(trial)
    {
      let run = lift.trials[trial]
      let ys = lift.predictions[trial]
      let heights = ys.map(\.position) + run.samples.compactMap(\.position)
      let low = min(lift.parameters.lowerStop ?? 0, heights.min() ?? 0)
      let high = max(lift.parameters.upperStop ?? low, heights.max() ?? low)
      heightBounds = low...max(high, low + 0.001)
      currentScore = lift.score(trial, channel)
      worstTrial = lift.trials.indices.compactMap { i in
        (i == trial ? currentScore : lift.score(i, channel)).map { (i, $0.rms) }
      }.max { $0.1 < $1.1 }?.0
      if channel == 5, let response = lift.currentResponse {
        encoderCurrent = (try? response.trace(run, motion: ys, parameters: lift.parameters, encoder: true)) ?? []
      } else {
        encoderCurrent = []
      }
      let values = ys.map { LiftRecord.prediction($0, channel) }
      let observations = run.samples.map { LiftRecord.measured($0, channel) }
      measuredRows = observations.indices.filter { observations[$0] != nil }
      sparseMeasurements = measuredRows.count < observations.count
      // Keep a sensor spike even when only one logger row in a display bucket has a reading.
      let width = max(1, (ys.count + 119) / 120)
      for (key, series) in [(0, values), (1, observations)] {
        let valid = key == 1 ? measuredRows : series.indices.filter { series[$0] != nil }
        guard let first = valid.first, let last = valid.last else { continue }
        var indices: Set<Int> = [first, last]
        if let peak = currentScore?.worstSample { indices.insert(peak) }
        for start in stride(from: 0, to: valid.count, by: width) {
          let bucket = valid[start..<min(start + width, valid.count)]
          let less: (Int, Int) -> Bool = { series[$0]! < series[$1]! }
          indices.insert(bucket.min(by: less)!)
          indices.insert(bucket.max(by: less)!)
        }
        for i in indices.sorted() {
          if let y = series[i] {
            pts.append(.init(id: 2*i+key, time: run.samples[i].t, value: y, series: key == 0 ? "Predicted" : "Measured"))
          }
        }
      }
    } else if let mech = doc.mechanism {
      sparseMeasurements = false
      // The CSV grammar is ASCII. Inspect just the plotted fields, once per
      // result or signal change, without walking Unicode characters at every frame.
      var normal = mech.normalSamples ?? []
      for (source, text, primary) in [(mech.solverName, mech.trace, true), ("MuJoCo reference", mech.referenceTrace ?? "", false)] {
        guard !text.isEmpty else { continue }
        let rows = text.utf8.split(separator: 10)
        if primary, let first = rows.first {
          signalNames = first.split(separator: 44).dropFirst().map { String(decoding: $0, as: UTF8.self) }
        }
        let samples = rows.dropFirst(), stride = max(1, samples.count / 500)
        for (i, row) in samples.enumerated() {
          if primary, mech.normalSamples == nil, let end = row.lastIndex(of: 44), let begin = row[..<end].lastIndex(of: 44),
             let force = Double(String(decoding: row[row.index(after: begin)..<end], as: UTF8.self)) { normal.append(force) }
          guard i % stride == 0 || i == samples.count - 1 else { continue }
          let columns = row.split(separator: 44, maxSplits: selectedQ + 2, omittingEmptySubsequences: false)
          if columns.count > selectedQ + 1,
             let t = Double(String(decoding: columns[0], as: UTF8.self)),
             let y = Double(String(decoding: columns[selectedQ + 1], as: UTF8.self)) {
            pts.append(.init(id: pts.count, time: t, value: y, series: source))
          }
        }
      }
      forceSamples = normal
    }
    signalPoints = pts
  }
  private func execute(
    _ proposed: BenchProject? = nil, selectingTrial: Int? = nil, playbackTicket: Int? = nil,
    _ action: @escaping @Sendable (BenchProject) throws -> BenchProject
  ) {
    guard !busy, !display.runPending else { return }
    let input = proposed ?? doc
    func finish(_ result: Result<BenchProject, Error>) {
      do {
        let completed = try result.get()
        if let playbackTicket, let model = completed.mechanism {
          probe?.completed(model.backend, ticket: playbackTicket, diagnostics: model.diagnostics)
          probe?.phase(playbackTicket, "result_ready_ms")
        }
        doc = completed
        if let selectingTrial { trial = selectingTrial }
        if let p = doc.lift?.parameters { advanced = p }
        changed = false
        status = "Run complete"
        let editedSteps = durationSteps
        refreshRecording()
        if playbackTicket != nil, editedSteps != input.mechanism?.steps { durationSteps = editedSteps }
        if let playbackTicket, let model = completed.mechanism {
          displayedRun = playbackTicket
          if let samples = model.normalSamples { forceSamples = samples }
          else { refresh() }
          probe?.phase(playbackTicket, "force_samples_ready_ms")
          let count = min(100, model.steps)
          let first = min(1, (1.0 / Double(max(1, count))).nextUp)
          display.present(model, samples: forceSamples, fraction: first, ticket: playbackTicket)
          mechanismPlayback.fraction = first
          mechanismPlayback.playing = first < 1
          if model.normalSamples != nil { refresh() }
          probe?.phase(playbackTicket, "plots_ready_ms")
          updateDirty()
        } else { refresh() }
      } catch { status = error.localizedDescription }
      busy = false
    }
    let work = Task.detached(priority: .userInitiated) { Result { try action(input) } }
    var progress: Task<Void, Never>?
    if playbackTicket != nil {
      display.runPending = true
      // Fast actions can publish straight into the two native views. Show
      // progress only when there is time for the user to see it.
      progress = Task {
        do { try await Task.sleep(for: .milliseconds(80)) } catch { return }
        busy = true
      }
    } else { busy = true }
    Task {
      let result = await work.value
      progress?.cancel()
      display.runPending = false
      finish(result)
    }
  }
  private func run(_ fitting: Bool = false, fitCurrent: Bool = false, fitStopCurrent: Bool = false, proposed: BenchProject? = nil, selectingTrial: Int? = nil) {
    guard !busy, !display.runPending else { return }
    let ticket = doc.mechanism == nil ? nil : (probe?.begin() ?? displayedRun + 1)
    var saved = proposed ?? doc
    if var lift = saved.lift {
      guard let mass = Double(massText), mass > 0 else {
        status = "Enter a positive load in kilograms."
        return
      }
      lift.parameters = advanced
      lift.parameters.mass = mass
      saved.lift = lift
    } else if var mech = saved.mechanism {
      guard let scale = Double(massText), let drive = Double(driveText) else {
        status = "Enter a numeric drive and mass scale."
        return
      }
      mech.rangeEdits = rangeEdits
      mech.massScale = scale
      mech.body = bodyID
      mech.drive = drive
      mech.backend = backend
      mech.steps = durationSteps
      saved.mechanism = mech
    }
    execute(saved, selectingTrial: selectingTrial, playbackTicket: ticket) { input in
      var d = input
      if fitCurrent { d.lift!.currentResponse = try LiftCurrentResponse.fit(d.lift!) }
      if fitStopCurrent { try d.lift!.fitStopCurrent() }
      if fitting { try d.lift!.fit() } else { try d.run() }
      return d
    }
  }
  private func save(csv: Bool) {
    do {
      let panel = NSSavePanel()
      panel.allowedContentTypes = csv ? [.commaSeparatedText] : [.numiBench]
      panel.nameFieldStringValue =
        (doc.mechanism?.name ?? "Motor-driven lift") + (csv ? ".csv" : ".numibench")
      guard panel.runModal() == (.OK), let url = panel.url else { return }
      if csv {
        try (analysis?.csv() ?? doc.lift?.csv() ?? doc.mechanism!.trace).write(
          to: url, atomically: true, encoding: .utf8)
      } else {
        try doc.write(url)
        doc.mechanism?.workingDocument = url
        NumiRecentDocuments.remember(url)
      }
      status = "Saved " + url.lastPathComponent
    } catch { status = error.localizedDescription }
  }
  private func chooseRun() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.commaSeparatedText]
    guard panel.runModal() == (.OK), let url = panel.url else { return }
    do {
      headers = try StudyCSV(url).headers
      mapping = LiftMapping()
      importURL = url
      mapOpen = true
    } catch { status = error.localizedDescription }
  }
  private func ingest() {
    do {
      guard let url = importURL, var lift = doc.lift else { return }
      let new = try mapping.read(url, calibration: forFit)
      if lift.onlyAuthoredSchedules { lift.trials = [] }
      lift.trials.append(new)
      var proposed = doc
      proposed.lift = lift
      mapOpen = false
      run(proposed: proposed, selectingTrial: lift.trials.count - 1)
    } catch {
      status = error.localizedDescription
      mapOpen = false
    }
  }
  private func mapField(
    _ title: String, _ key: WritableKeyPath<LiftMapping, String>, required: Bool = false
  ) -> some View {
    Picker(
      title,
      selection: Binding(
        get: { headers.contains(mapping[keyPath: key]) ? mapping[keyPath: key] : "" },
        set: { mapping[keyPath: key] = $0 })
    ) {
      Text(required ? "Choose column" : "Unavailable").tag("")
      ForEach(headers, id: \.self) { Text($0).tag($0) }
    }
  }
  private var mapSheet: some View {
    Form {
      Text("Map sensor columns").font(.title2)
      Text("Time and applied voltage are required on every row. Leave unmeasured sensor cells empty.").font(.caption)
      mapField("Time", \.time, required: true)
      mapField("Applied motor voltage (V)", \.voltage, required: true)
      mapField("Position", \.position)
      mapField("Speed", \.velocity)
      mapField("Motor current (A)", \.current)
      mapField("Winding temperature (°C)", \.winding)
      mapField("Case or drive temperature (°C)", \.housing)
      Picker("Time unit", selection: $mapping.timeScale) {
        Text("s").tag(1.0)
        Text("ms").tag(0.001)
      }
      Picker("Position unit", selection: $mapping.positionScale) {
        Text("m").tag(1.0)
        Text("mm").tag(0.001)
        Text("in").tag(0.0254)
      }
      Picker("Speed unit", selection: $mapping.velocityScale) {
        Text("m/s").tag(1.0)
        Text("mm/s").tag(0.001)
        Text("in/s").tag(0.0254)
      }
      Toggle("Use this run to fit parameters", isOn: $forFit)
      HStack {
        Button("Cancel") { mapOpen = false }
        Button("Import and run") { ingest() }
      }
    }.padding(20).frame(width: 460)
  }
  private func plot() -> some View {
    Chart {
      ForEach(signalPoints) { p in
        if sparseMeasurements && p.series == "Measured" {
          PointMark(x: .value("Time (s)", p.time), y: .value("Value", p.value))
            .symbolSize(16).foregroundStyle(by: .value("Source", p.series))
        } else {
          LineMark(x: .value("Time (s)", p.time), y: .value("Value", p.value))
            .foregroundStyle(by: .value("Source", p.series))
        }
      }
      if let lift = doc.lift, lift.trials.indices.contains(trial), !signalPoints.isEmpty {
        let samples = lift.trials[trial].samples
        RuleMark(x: .value("Recording time", samples[sampleIndex(samples)].t))
          .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3])).foregroundStyle(.secondary)
      }
    }
    .chartXAxisLabel("Time (s)").frame(minHeight: 150, maxHeight: 300)
  }
  private func sampleIndex(_ samples: [LiftSample]) -> Int {
    let t = fraction * (samples.last?.t ?? 0)
    var lo = 0
    var hi = samples.count
    while lo < hi {
      let mid = (lo + hi) / 2
      if samples[mid].t <= t { lo = mid + 1 } else { hi = mid }
    }
    return max(0, lo - 1)
  }
  private func select(_ row: Int, in samples: [LiftSample]) {
    guard let end = samples.last?.t, end > 0 else { return }
    playing = false
    fraction = min(1, (samples[row].t / end).nextUp)
  }

  private func readingButtons(at index: Int, samples: [LiftSample]) -> some View {
    var lo = 0, hi = measuredRows.count
    while lo < hi {
      let mid = (lo + hi) / 2
      if measuredRows[mid] < index { lo = mid + 1 } else { hi = mid }
    }
    let next = lo < measuredRows.count && measuredRows[lo] == index ? lo + 1 : lo
    return HStack {
      readingButton("Previous reading", id: "lift.previousReading", row: lo > 0 ? measuredRows[lo-1] : nil, samples: samples)
      readingButton("Next reading", id: "lift.nextReading", row: next < measuredRows.count ? measuredRows[next] : nil, samples: samples)
    }
  }

  private func readingButton(_ title: String, id: String, row: Int?, samples: [LiftSample]) -> some View {
    InspectPeakButton(identifier: id, usePeakShortcut: false,
                      explanation: row.map { "Go to logger reading " + String($0 + 1) } ?? "End of measured readings",
                      title: title) {
      if let row { select(row, in: samples) }
    }.fixedSize().disabled(row == nil)
  }
  private func carriage(_ lift: LiftRecord) -> some View {
    let samples = lift.trials[trial].samples
    let i = sampleIndex(samples)
    let position = lift.predictions[trial][i].position
    let bounds = heightBounds
    return VStack(alignment: .leading) {
      Canvas { context, size in
        let x = size.width / 2
        func y(_ height: Double) -> Double {
          12 + (size.height - 24) * (bounds.upperBound - height)
            / (bounds.upperBound - bounds.lowerBound)
        }
        for offset in [-25.0, 25.0] {
          context.fill(
            Path(CGRect(x: x + offset, y: 6, width: 2, height: size.height - 12)),
            with: .color(.secondary))
        }
        context.fill(
          Path(CGRect(x: x - 2, y: 6, width: 4, height: max(1, y(position) - 6))),
          with: .color(.secondary))
        context.fill(
          Path(
            roundedRect: CGRect(x: x - 30, y: y(position) - 5, width: 60, height: 10),
            cornerRadius: 3), with: .color(.accentColor))
        if let measured = samples[i].position {
          context.stroke(
            Path(CGRect(x: x - 35, y: y(measured) - 7, width: 70, height: 14)),
            with: .color(.primary), lineWidth: 1.5)
        }
      }.frame(width: 112, height: 105)
      Text("Lift height (m)").font(.caption)
      Text(position.formatted(.number.precision(.fractionLength(3)))).monospacedDigit()
    }.accessibilityElement(children: .combine)
  }
  var body: some View {
    ScrollViewReader { proxy in
      ScrollView {
        VStack(alignment: .leading, spacing: 12) {
          if let lift = doc.lift {
            HStack {
              Text("Motor-driven lift").font(.title)
              Spacer()
              Button("Import sensor CSV…") { chooseRun() }
            }
            HStack {
              Text("Moving load (kg)")
              TextField("kg", text: $massText).frame(width: 75)
              Button("Run") { run() }
              Menu("Fit logged current") {
                Button("Fit electrical response") { run(fitCurrent: true) }
                Button("Fit end-stop response") { run(fitStopCurrent: true) }
                  .disabled(lift.currentResponse == nil)
              }.disabled(!lift.trials.contains(where: \.calibration))
              Button("Fit calibration runs") { run(true) }.disabled(
                !lift.trials.contains(where: \.calibration))
            }
            DisclosureGroup("Motor, transmission and thermal parameters") {
              Grid(alignment: .leading) {
                GridRow {
                  Text("Gear reduction")
                  TextField("ratio", value: $advanced.ratio, format: .number)
                  Text("Drum radius (m)")
                  TextField("radius", value: $advanced.radius, format: .number)
                }
                GridRow {
                  Text("Motor count")
                  TextField("count", value: $advanced.motors, format: .number)
                  Text("Current limit per motor (A)")
                  TextField("A", value: $advanced.currentLimit, format: .number)
                }
                GridRow {
                  Text("Resistance at 20 °C (Ω)")
                  TextField("Ω", value: $advanced.resistance, format: .number)
                  Text("Ambient (°C)")
                  TextField("°C", value: $advanced.ambient, format: .number)
                }
                GridRow {
                  Text("Winding capacity (J/K)")
                  TextField("J/K", value: $advanced.windingCapacity, format: .number)
                  Text("Case capacity (J/K)")
                  TextField("J/K", value: $advanced.caseCapacity, format: .number)
                }
              }.textFieldStyle(.roundedBorder)
            }
            HStack {
              Picker("Recording", selection: $trial) {
                ForEach(lift.trials.indices, id: \.self) { i in
                  Text(
                    lift.trials[i].name
                      + (lift.trials[i].calibration ? " · calibration" : " · evaluation")
                  ).tag(i)
                }
              }
              if lift.currentResponse?.stopForecast != nil && channel != 5 {
                InspectPeakButton(identifier: "lift.inspectCurrent", usePeakShortcut: false,
                                  explanation: "Compare the motor current forecasts against the recording",
                                  title: "Compare motor current") { channel = 5 }.fixedSize()
              }
              Picker("Signal", selection: $channel) {
                ForEach(lift.signalNames.indices, id: \.self) { i in
                  Text(i == 5 ? "Logged motor current (A)" : (i == 2 ? "Drive current (A)" : lift.signalNames[i])).tag(i)
                }
              }
            }
            HStack {
              if lift.predictions.indices.contains(trial), !lift.predictions[trial].isEmpty {
                carriage(lift)
              }
              plot()
            }
            if lift.trials.indices.contains(trial), lift.predictions.indices.contains(trial),
              !lift.predictions[trial].isEmpty
            {
              let i = sampleIndex(lift.trials[trial].samples)
              let sample = lift.trials[trial].samples[i]
              if let source = lift.trials[trial].source {
                Text("\(source.file) · logger reading \(i + 1) of \(lift.trials[trial].samples.count)")
                  .font(.caption).foregroundStyle(.secondary)
              }
              let value = LiftRecord.prediction(lift.predictions[trial][i], channel)
              HStack {
                Button(playing ? "Pause" : "Play") {
                  if !playing && fraction >= 1 { fraction = 0 }
                  playing.toggle()
                }
                Slider(value: $fraction, in: 0...1, onEditingChanged: { if $0 { playing = false } })
                  .accessibilityLabel("Recording time")
                Text(
                  "\(sample.t.formatted()) s   Predicted \(value?.formatted() ?? "—")   Measured \(LiftRecord.measured(sample,channel)?.formatted() ?? "—")"
                ).monospacedDigit()
              }
            }
            if channel == 5, let fit = lift.currentResponse, lift.trials.indices.contains(trial) {
              let i = sampleIndex(lift.trials[trial].samples)
              if encoderCurrent.indices.contains(i), let diagnostic = encoderCurrent[i] {
                Text("Electrical estimate with measured encoder speed \(diagnostic.formatted()) A").monospacedDigit()
              }
              if let stop = fit.stopForecast {
                HStack {
                  Text(fit.usesStopForecast ? "Showing end-stop response" : "Showing electrical response")
                  InspectPeakButton(identifier: "lift.chooseForecast", usePeakShortcut: false,
                                    explanation: "Recalculate the logged current against the same sensor readings",
                                    title: fit.usesStopForecast ? "Use electrical response" : "Use end-stop response") {
                    var proposed = doc
                    proposed.lift?.currentResponse?.stopForecastEnabled = !fit.usesStopForecast
                    run(proposed: proposed)
                  }.fixedSize().disabled(busy)
                }
                Text("End-stop calibration: \(stop.calibrationSamples) current readings · " +
                  stop.calibrationRuns.joined(separator: ", ")).foregroundStyle(.secondary)
              }
              Text("Electrical response fitted on \(fit.calibrationSamples) readings from " +
                fit.calibrationRuns.joined(separator: ", ")).foregroundStyle(.secondary)
            }
            if let s = currentScore {
              HStack {
                InspectPeakButton(identifier: "lift.inspectPeak", explanation: "Inspect logger reading " + String(s.worstSample + 1),
                                  title: "Inspect largest error") {
                  select(s.worstSample, in: lift.trials[trial].samples)
                }.fixedSize()
                if sparseMeasurements {
                  readingButtons(at: sampleIndex(lift.trials[trial].samples), samples: lift.trials[trial].samples)
                }
              }
              Text(
                "RMS error \(s.0.formatted())   ·   Peak error \(s.1.formatted())   ·   \(s.2) measurements"
              )
            } else {
              Text(lift.predictions.isEmpty ? "Run the lift to calculate predictions." : "Prediction only for this signal").foregroundStyle(.secondary)
            }
            if let worst = worstTrial {
              Button("Largest RMS for this signal · " + lift.trials[worst].name) {
                trial = worst
              }
            }
            if let fit = lift.fitLog { Text(fit).foregroundStyle(.secondary) }
          } else if let mech = doc.mechanism {
            HStack {
              Text(mech.name).font(.title)
              InspectPeakButton(identifier: "mechanism.run", usePeakShortcut: false,
                explanation: "Run and play the mechanism", title: "Run") { run() }.fixedSize()
              Spacer()
              Button(mech.recording == nil ? "Import recording…" : "Replace recording…") {
                chooseRecording()
              }.disabled(changed)
            }
            if let r = mech.recording {
              HStack {
                Text(r.name).font(.headline)
                Text(r.mapping.interpolation == "hold" ? "Hold last value" : "Linear interpolation")
                  .foregroundStyle(.secondary)
                Spacer()
                Button("Edit mapping…") { chooseRecording(remap: true) }.disabled(changed)
                Button("Remove recording") { attach(nil) }.disabled(changed)
              }
            }
            if !forceSamples.isEmpty {
              HStack {
                Text("Contact normal force").font(.caption)
                MechanismForceStrip(samples: forceSamples, ticket: displayedRun, probe: probe, display: display).frame(height: 30)
                Text("Peak " + (forceSamples.max() ?? 0).formatted(.number.precision(.significantDigits(1...4))) + " N").monospacedDigit()
              }.accessibilityElement(children: .combine)
            }
            if mech.poses != nil {
              MechanismPlayer(model: mech, playback: mechanismPlayback, display: display, focus: $focus,
                focusedScore: $focusedScore, ticket: displayedRun, probe: probe)
                .id("mechanism-preview")
            }

            if let s = focusedScore, let step = s.step, let t = s.modelTime, let log = s.logTime {
              VStack(alignment: .leading, spacing: 3) {
                Text(s.name + " · step " + String(step)).font(.headline).accessibilityIdentifier(
                  "recording.focusedPeak")
                Text(
                  "Log \(log.formatted(.number.precision(.fractionLength(0...9)))) s · Model \(t.formatted(.number.precision(.fractionLength(0...9)))) s · Measured \(s.logged!.formatted(.number.precision(.significantDigits(1...7)))) \(s.unit) · Simulated \(s.simulated!.formatted(.number.precision(.significantDigits(1...7)))) \(s.unit)"
                )
                if let joint = s.joint { Text("Joint · " + joint) }
                if let contact = s.contact, let normal = s.contactNormal {
                  Text(
                    "Strongest matching contact · " + contact + " · " + normal.formatted() + " N")
                  if let point = s.contactPoint {
                    Text(
                      "World XYZ (m) · "
                        + point.map { $0.formatted(.number.precision(.significantDigits(1...6))) }
                        .joined(separator: ", "))
                  }
                } else {
                  Text("No matching active contact at this step.")
                }
              }.font(.callout).textSelection(.enabled)
            }
            if let analysis {
              RecordedSignalsView(analysis: analysis, fraction: mechanismPlayback.fraction) { j in
                inspect(j)
                withAnimation { proxy.scrollTo("mechanism-preview", anchor: .top) }
              }
            }
            HStack {
              Picker("Body", selection: $bodyID) {
                ForEach(bodyNames.indices, id: \.self) { i in
                  Text(bodyNames[i]).tag(i)
                }
              }
              Text("Mass ×")
              TextField("Scale", text: $massText).frame(width: 55)
              Text("Drive fraction")
              TextField("Drive", text: $driveText).frame(width: 65).disabled(mech.recording != nil)
            }
            if mech.requiresReferenceDynamics == true {
              Text("MuJoCo runs the authored actuator dynamics, integrator or flexible model.")
                .font(.caption)
            }
            if mech.requiresNoSlip == true {
              Text(
                "This model requests no-slip iterations. MuJoCo runs it with the authored settings."
              )
              .font(.caption)
            }
            HStack {
              Picker("Solver", selection: $backend) {
                Text("Numi automatic").tag("projected").disabled(
                  mech.requiresNoSlip == true || mech.requiresReferenceDynamics == true)
                Text("Numi active-set (independent constraints)").tag("active-set").disabled(
                  mech.requiresNoSlip == true || mech.requiresReferenceDynamics == true)
                Text("MuJoCo reference").tag("mujoco")
              }
              if mech.recording == nil {
                Stepper("\(durationSteps) steps", value: $durationSteps, in: 10...2000, step: 10)
              } else {
                Text("\(mech.steps) recorded steps")
              }
              Button("Compare MuJoCo") {
                execute { input in
                  var d = input
                  try d.mechanism!.compare()
                  return d
                }
              }.disabled(changed || backend == "mujoco")
            }
            DisclosureGroup("Parameter sweep") {
              HStack {
                Picker("Parameter", selection: $sweepParameter) {
                  if mech.recording == nil { Text("Drive fraction").tag(MechanismSweep.Parameter.drive) }
                  Text("Selected body mass ×").tag(MechanismSweep.Parameter.mass)
                }
                TextField("Comma-separated values", text: $sweepValues)
                Button("Run sweep") {
                  let fields = sweepValues.split(separator: ",", omittingEmptySubsequences: false)
                  let values = fields.compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                  guard fields.count == values.count else { status = "Enter comma-separated numbers."; return }
                  let parameter = sweepParameter
                  execute { input in
                    var result = input
                    result.mechanism!.sweep = try MechanismSweep.run(input.mechanism!, parameter: parameter, values: values)
                    return result
                  }
                }.disabled(changed)
              }
              if let sweep = mech.sweep {
                ForEach(sweep.trials.indices, id: \.self) { i in
                  let t = sweep.trials[i]
                  Text((sweep.parameter == .mass ? "Mass × " : "Drive ") + t.setting.formatted() + "   Peak normal force " + t.peakNormalN.formatted() + " N")
                }
              }
            }
            if mech.recording == nil, !signalNames.isEmpty {
              Picker("Signal", selection: $selectedQ) {
                ForEach(Array(signalNames.enumerated()), id: \.offset) { i, n in Text(n).tag(i) }
              }
            }
            if mech.recording == nil { plot() }
            DisclosureGroup("Bodies, joints, actuator limits and collision geometry") {
              Text(
                "Body rows list parent ID, mass (kg) and principal inertias (kg·m²). Joint rows list body, type, limit flag and range (rad or m). Actuator rows list control limits. Geom rows list body, type and collision masks."
              ).font(.caption)
              ScrollView([.horizontal, .vertical]) {
                Text(mech.inventory).font(.system(.caption, design: .monospaced)).textSelection(
                  .enabled)
              }.frame(maxHeight: 85)
              TextField("Range edit, e.g. joint 0 -0.5 0.5 or actuator 0 -1 1", text: $rangeEdits)
                .textFieldStyle(.roundedBorder)
            }
            Text(mech.diagnostics.trimmingCharacters(in: .whitespacesAndNewlines)).font(.caption)
          }
          HStack {
            Button("Save study…") { save(csv: false) }.disabled(changed)
            Button(analysis == nil ? "Export CSV…" : "Export aligned CSV…") { save(csv: true) }
              .disabled(changed)
            Button("Replay saved results") {
              execute { input in
                try input.verify()
                return input
              }
            }.disabled(changed)
            if busy { ProgressView().controlSize(.small) }
            Text(changed ? "Run to apply edits" : status).foregroundStyle(.secondary).textSelection(
              .enabled)
          }
        }.padding(22)
      }
    }.disabled(busy)
      .task(id: playing) {
        guard playing, let lift = doc.lift, lift.trials.indices.contains(trial),
              let length = lift.trials[trial].samples.last?.t else { return }
        await numiPlayTrajectory(from: fraction, seconds: length) {
          fraction = $0
          if $0 >= 1 { playing = false }
        }
      }.sheet(isPresented: $mapOpen) { mapSheet }
      .sheet(item: $draft) { d in RecordingSheet(d, apply: attach) }
      .task(id: doc.mechanism?.packed) {
        guard let model = doc.mechanism else { return }
        do {
          try await Task.detached(priority: .userInitiated) {
            try model.session.perform(model.packed, inventory: model.inventory) { _, _, _ in () }
          }.value
        } catch { if !Task.isCancelled { status = error.localizedDescription } }
      }
      .onAppear {
        rangeEdits = doc.mechanism?.rangeEdits ?? ""
        advanced = doc.lift?.parameters ?? LiftParameters()
        massText = String(doc.lift?.parameters.mass ?? doc.mechanism?.massScale ?? 1)
        driveText = String(doc.mechanism?.drive ?? 0)
        bodyID = doc.mechanism?.body ?? 0
        bodyNames = doc.mechanism?.inventory.split(separator: "\n").filter { $0.hasPrefix("body\t") }.enumerated().map { i, row in
          let fields = row.split(separator: "\t", omittingEmptySubsequences: false)
          return fields.count > 2 && !fields[2].isEmpty ? "\(i)  " + fields[2] : "Body \(i)"
        } ?? []
        backend = doc.mechanism?.backend ?? "projected"
        if let probe {
          probe.prepareClick = { arm in
            backend = arm
            mechanismPlayback.playing = false
            mechanismPlayback.fraction = 0
          }
        }
        sweepParameter = doc.mechanism?.sweep?.parameter ?? (doc.mechanism?.recording == nil ? .drive : .mass)
        refreshRecording()
        durationSteps = doc.mechanism?.steps ?? 100
        refresh()
      }
      .onChange(of: trial) {
        playing = false
        fraction = 0
        refresh()
      }.onChange(of: channel) { refresh() }.onChange(of: selectedQ) { refresh() }
      .onChange(of: rangeEdits) { updateDirty() }.onChange(of: advanced) { updateDirty() }.onChange(
        of: massText
      ) { updateDirty() }.onChange(of: driveText) { updateDirty() }
      .onChange(of: bodyID) { updateDirty() }.onChange(of: backend) { updateDirty() }.onChange(
        of: durationSteps
      ) { updateDirty() }
  }
  private func updateDirty() {
    if let lift = doc.lift {
      changed = advanced != lift.parameters || Double(massText) != lift.parameters.mass
    } else if let m = doc.mechanism {
      changed =
        rangeEdits != (m.rangeEdits ?? "") || Double(massText) != m.massScale
        || Double(driveText) != m.drive || bodyID != m.body || backend != m.backend
        || durationSteps != m.steps
    }

  }
}
