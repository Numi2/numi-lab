import AppKit
import Charts
import SwiftUI

struct RecordingDraft: Identifiable {
  let id = UUID()
  let bytes: Data, name: String, model: MechanismChannels, catalog: String, headers: [String],
    mapping: LogMapping
  init(_ m: MechanismRecord, _ url: URL? = nil) throws {
    if let url {
      guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 8 << 20
      else { throw NetworkError("Choose a CSV below 8 MiB.") }
      bytes = try Data(contentsOf: url)
      name = url.lastPathComponent
    } else if let r = m.recording {
      bytes = r.csv
      name = r.name
    } else {
      throw NetworkError("Choose a recording.")
    }
    catalog = try m.channelCatalog()
    model = try MechanismChannels(inventory: m.inventory, catalog: catalog)
    headers = try StudyCSV(data: bytes).headers
    if let saved = m.recording?.mapping, Set(headers) == Set(saved.channels.map(\.column)) {
      mapping = saved
    } else {
      mapping = LogMapping.suggested(headers: headers, model: model)
    }
  }
  func record(_ map: LogMapping) -> ControlRecording {
    .init(name: name, csv: bytes, catalog: catalog, mapping: map)
  }
}
struct RecordingSheet: View {
  let draft: RecordingDraft
  let apply: (ControlRecording) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var map: LogMapping
  @State private var error = ""
  init(_ draft: RecordingDraft, apply: @escaping (ControlRecording) -> Void) {
    self.draft = draft
    self.apply = apply
    _map = State(initialValue: draft.mapping)
  }
  private func target(_ selection: String, _ b: Binding<LogBinding>) {
    var next = b.wrappedValue
    next.target = selection
    if selection == "pair" && draft.model.geomNames.count >= 2 { next.target = "pair.0.1" }
    next.modelUnit = draft.model.target(next.target)?.unit ?? ""
    b.wrappedValue = next
  }
  private func unit(_ title: String, _ binding: Binding<String>, dimension: String? = nil)
    -> some View
  {
    Picker(title, selection: binding) {
      Text("Choose").tag("")
      ForEach(
        LogUnit.all.filter { dimension == nil || $0.dimension == dimension }.map(\.name), id: \.self
      ) { Text($0).tag($0) }
    }.fixedSize()
  }
  private func pair(_ b: Binding<LogBinding>, _ side: Int) -> some View {
    let ids = b.wrappedValue.target.split(separator: ".").dropFirst().compactMap { Int($0) }
    return Picker(
      side == 0 ? "Geom A" : "Geom B",
      selection: Binding(
        get: { ids.count == 2 ? ids[side] : 0 },
        set: { i in
          guard ids.count == 2 else { return }
          let other = ids[1 - side]
          b.wrappedValue.target = "pair.\(min(i,other)).\(max(i,other))"
        })
    ) {
      ForEach(draft.model.geomNames.indices, id: \.self) { i in
        Text("\(draft.model.geom(i)) · \(i)").tag(i).disabled(ids.count == 2 && i == ids[1 - side])
      }
    }
  }
  private func row(_ b: Binding<LogBinding>) -> some View {
    let current = b.wrappedValue
    let isPair = current.target.hasPrefix("pair.")
    let t = draft.model.target(current.target)
    return VStack(alignment: .leading) {
      Text(current.column).font(.headline).textSelection(.enabled)
      HStack {
        Picker(
          "Model channel",
          selection: Binding(get: { isPair ? "pair" : current.target }, set: { target($0, b) })
        ) {
          Text("Ignore").tag("")
          ForEach(
            [
              ("Actuator commands", "ctrl"), ("Gravity-compensated servo targets", "servo"),
              ("Servo target velocities", "refvel"),
              ("Applied joint forces and torques", "applied"),
              ("Joint positions", "q"), ("Joint velocities", "v"),
              ("Actuator efforts", "effort"), ("Contact forces", "normal"),
            ], id: \.0
          ) { group in
            Section(group.0) {
              ForEach(
                draft.model.targets.filter { $0.id.components(separatedBy: ".").first == group.1 }
              ) { t in Text(t.name).tag(t.id) }
              if group.1 == "normal", draft.model.geomNames.count >= 2 {
                Text("Normal force between two geoms…").tag("pair")
              }
            }
          }
        }
        if let t {
          unit("CSV unit", b.unit)
          if t.unit == "native" {
            unit("Model unit", b.modelUnit)
          } else {
            Text("→ " + t.unit).foregroundStyle(.secondary)
          }
        }
      }
      if isPair {
        HStack {
          pair(b, 0)
          pair(b, 1)
        }
      }
    }
  }
  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text("Map recording").font(.title)
      Text(draft.name).textSelection(.enabled)
      HStack {
        Picker("Time column", selection: $map.time) {
          Text("Choose").tag("")
          ForEach(draft.headers, id: \.self) { Text($0).tag($0) }
        }
        unit("Time unit", $map.timeUnit, dimension: "time")
      }
      Picker("Between commands", selection: $map.interpolation) {
        Text("Hold last value").tag("hold")
        Text("Linear interpolation").tag("linear")
      }.pickerStyle(.segmented)
      Text(
        "The first timestamp starts the run. Unmapped actuators keep their initial controls. Measurements are compared at the nearest simulation step."
      ).font(.callout).foregroundStyle(.secondary)
      Divider()
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 10) {
          ForEach($map.channels, id: \.column) { b in
            if b.wrappedValue.column != map.time {
              row(b)
              Divider()
            }
          }
        }
      }
      HStack {
        Button("Load mapping…") {
          let panel = NSOpenPanel()
          panel.allowedContentTypes = [.json]
          guard panel.runModal() == .OK, let url = panel.url else { return }
          do {
            guard (try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max) <= 1 << 20
            else { throw NetworkError("Mapping exceeds 1 MiB.") }
            let next = try JSONDecoder().decode(LogMapping.self, from: Data(contentsOf: url))
            guard next.channels.count == draft.headers.count,
              Set(next.channels.map(\.column)) == Set(draft.headers)
            else { throw NetworkError("This mapping uses different column names.") }
            map = next
            error = ""
          } catch { self.error = error.localizedDescription }
        }
        Button("Save mapping…") {
          let panel = NSSavePanel()
          panel.allowedContentTypes = [.json]
          panel.nameFieldStringValue = "Channel mapping.json"
          guard panel.runModal() == .OK, let url = panel.url else { return }
          do {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(map).write(to: url, options: .atomic)
            error = ""
          } catch { self.error = error.localizedDescription }
        }
      }
      if !error.isEmpty { Text(error).foregroundStyle(.red).textSelection(.enabled) }
      HStack {
        Text("\(map.channels.filter{!$0.target.isEmpty && $0.column != map.time}.count) mapped")
          .foregroundStyle(.secondary)
        Spacer()
        Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
        Button("Apply and run") {
          do {
            var chosen = map
            if let i = chosen.channels.firstIndex(where: { $0.column == chosen.time }) {
              chosen.channels[i].target = ""
            }
            _ = try PreparedRecording(
              table: StudyCSV(data: draft.bytes), model: draft.model, mapping: chosen)
            apply(draft.record(chosen))
            dismiss()
          } catch { self.error = error.localizedDescription }
        }.keyboardShortcut(.defaultAction)
      }
    }.padding(20).frame(minWidth: 650, idealWidth: 730, minHeight: 400, idealHeight: 540)
  }
}
struct InspectPeakButton: NSViewRepresentable {
  var identifier = "recording.inspectPeak"
  var usePeakShortcut = true
  var explanation = "Show the joint and active contact at the largest error (⇧⌘E)"
  let title: String
  let action: () -> Void
  final class Coordinator: NSObject {
    var action: () -> Void
    init(_ action: @escaping () -> Void) { self.action = action }
    @objc func inspect() { action() }
  }
  func makeCoordinator() -> Coordinator { Coordinator(action) }
  func makeNSView(context: Context) -> NSButton {
    let button = NSButton(
      title: title, target: context.coordinator, action: #selector(Coordinator.inspect))
    button.bezelStyle = .rounded
    button.identifier = .init(identifier)
    button.setAccessibilityIdentifier(identifier)
    button.keyEquivalent = usePeakShortcut ? "e" : ""
    button.keyEquivalentModifierMask = [.command, .shift]
    button.toolTip = explanation
    return button
  }
  func updateNSView(_ button: NSButton, context: Context) {
    button.isEnabled = context.environment.isEnabled
    button.toolTip = explanation
    context.coordinator.action = action
    button.title = title
  }
}
struct RecordedSignalsView: View {
  let analysis: LogAnalysis
  let fraction: Double
  let jump: (Int) -> Void
  @State private var selected = ""
  var body: some View {
    let j =
      analysis.scores.firstIndex(where: { $0.id == selected }) ?? analysis.scores.firstIndex(
        where: { $0.peak != nil }) ?? 0
    let s = analysis.scores[j]
    let plan = analysis.data
    let indices = analysis.plotRows[j]
    VStack(alignment: .leading, spacing: 8) {
      let winners = analysis.scores.indices.filter { analysis.scores[$0].worstInGroup != nil }
      if analysis.scores.filter({ $0.peak != nil }).count > winners.count {
        ForEach(winners, id: \.self) { i in
          let winner = analysis.scores[i]
          if let category = winner.worstInGroup, let error = winner.peak {
            Button(
              "Worst \(category) · \(winner.name) · \(error.formatted(.number.precision(.significantDigits(1...6)))) \(winner.unit)"
            ) {
              selected = winner.id
              jump(i)
            }
          }
        }
      }
      Picker("Recorded signal", selection: Binding(get: { s.id }, set: { selected = $0 })) {
        ForEach(analysis.scores) { Text($0.name + " (" + $0.unit + ")").tag($0.id) }
      }
      Chart {
        ForEach(indices, id: \.self) { i in
          LineMark(x: .value("Elapsed (s)", plan.times[i]), y: .value("Value", plan.values[j][i]))
            .foregroundStyle(by: .value("Source", s.peak == nil ? "Requested" : "Measured"))
            .interpolationMethod(s.peak == nil && !plan.linear ? .stepEnd : .linear)
          LineMark(
            x: .value("Elapsed (s)", analysis.modelTimes[i] - analysis.modelTimes[0]),
            y: .value("Value", analysis.predictions[j][i])
          ).foregroundStyle(
            by: .value("Source", s.peak == nil ? "Applied at nearest step" : "Simulated"))
        }
        RuleMark(x: .value("Replay", fraction * Double(plan.steps) * analysis.model.dt))
          .foregroundStyle(.secondary)
      }.frame(height: 130).chartXAxisLabel("Elapsed recording time (s)").chartYAxisLabel(s.unit)
      if let err = s.peak, let rms = s.rms {
        InspectPeakButton(
          title:
            "Inspect worst error · \(err.formatted(.number.precision(.significantDigits(1...6)))) \(s.unit)"
        ) { jump(j) }.fixedSize()
        Text(
          "RMS \(rms.formatted(.number.precision(.significantDigits(1...6)))) \(s.unit) across \(s.samples) measurements"
        ).font(.caption)
      } else if s.id.hasPrefix("refvel.") {
        Text("Velocity reference for the compensated servo").font(.caption)
      } else if s.id.hasPrefix("applied.") {
        Text("Applied directly to the joint in " + s.unit).font(.caption)
      } else {
        Text("\(s.clippedSteps) integration steps limited by the actuator range").font(.caption)
      }
      DisclosureGroup("Tracking and force errors") {
        ForEach(Array(analysis.scores.enumerated()), id: \.element.id) { i, score in
          if let peak = score.peak {
            Button(
              "\(score.name) · \(peak.formatted(.number.precision(.significantDigits(1...6)))) \(score.unit)"
            ) {
              selected = score.id
              jump(i)
            }
          }
        }
      }
    }
  }
}
