import AppKit
import Foundation
import SceneKit
import SwiftUI

// The desktop probe stamps real draw callbacks. It never advances playback.
final class MechanismPresentationProbe: @unchecked Sendable {
  // Set only for an untimed calibration of the actual Metal drawable.
  let captureFolder: URL?
  init(captureFolder: URL? = nil) { self.captureFolder = captureFolder }
  private let lock = NSLock()
  private var captured = Set<String>()
  func savedFrame(_ name: String) { lock.withLock { _ = captured.insert(name) } }
  var calibrationComplete: Bool { lock.withLock { captured == ["rest","rest-control","motion"] } }
  @MainActor var prepareClick: ((String) -> Void)?
  private var backend: String?
  func completed(_ arm: String, ticket: Int, diagnostics: String) {
    lock.withLock {
      guard generation == ticket else { return }
      backend = arm
      for field in diagnostics.split(whereSeparator: \.isWhitespace) where field.hasPrefix("rollout_ms=") {
        phases["worker_rollout_ms"] = Double(field.dropFirst("rollout_ms=".count))
      }
    }
  }
  var executedBackend: String? { lock.withLock { backend } }
  var currentGeneration: Int { lock.withLock { generation } }
  private var generation = 0
  private var start: UInt64 = 0
  private var motion: Double?, force: Double?
  private var sceneReady = false
  private var phases = [String:Double]()
  func begin() -> Int {
    lock.withLock {
      generation += 1; start = DispatchTime.now().uptimeNanoseconds
      motion = nil; force = nil; backend = nil; phases = [:]
      return generation
    }
  }
  func rendered(_ ticket: Int, moved: Bool) {
    lock.withLock {
      sceneReady = true
      guard moved, ticket != 0, ticket == generation, motion == nil else { return }
      motion = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
  }
  func drewForce(_ ticket: Int) {
    lock.withLock {
      guard ticket != 0, ticket == generation, force == nil else { return }
      force = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }
  }
  func phase(_ ticket: Int, _ name: String) {
    lock.withLock {
      if ticket != 0 && ticket == generation { phases[name] = Double(DispatchTime.now().uptimeNanoseconds-start)/1e6 }
    }
  }
  var ready: Bool { lock.withLock { sceneReady } }
  var timings: [String:Double] {
    lock.withLock {
      var row = phases
      row["first_motion_ms"] = motion; row["first_force_trace_ms"] = force
      return row
    }
  }
}

final class MechanismFrameObserver: NSObject, SCNSceneRendererDelegate {
  let probe: MechanismPresentationProbe?
  weak var viewport: MechanismViewport?
  private let lock = NSLock()
  private struct Frame {
    var ticket: Int
    var moved: Bool
    var reveal: Int?
  }
  private var pending: Frame?
  private var rendering: Frame?
  init(_ probe: MechanismPresentationProbe?, viewport: MechanismViewport) {
    self.probe = probe
    self.viewport = viewport
  }
  func updated(_ ticket: Int, moved: Bool, reveal: Int? = nil) {
    lock.withLock { pending = Frame(ticket: ticket, moved: moved, reveal: reveal) }
  }
  func renderer(_ renderer: SCNSceneRenderer, willRenderScene scene: SCNScene, atTime time: TimeInterval) {
    lock.withLock { rendering = pending }
  }
  func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
    guard let frame = lock.withLock({ rendering }) else { return }
    if let id = frame.reveal {
      DispatchQueue.main.async { [weak viewport] in viewport?.yieldToScene(id) }
    } else {
      probe?.rendered(frame.ticket, moved: frame.moved)
    }
  }
}

// The live preview belongs to the document window. Publishing a completed
// run here lets AppKit draw it before SwiftUI lays out the inspector again.
@MainActor final class MechanismDisplay {
  var runPending = false
  weak var strip: MechanismForceStrip.Strip?
  weak var scene: MechanismSceneView.Coordinator?

  func present(_ record: MechanismRecord, samples: [Double], fraction: Double, ticket: Int) {
    if let strip, strip.window?.isVisible == true, !strip.visibleRect.isEmpty {
      strip.samples = samples
      strip.ticket = ticket
      strip.needsDisplay = true
      strip.displayIfNeeded()
    }
    scene?.drawRun?(record, fraction, ticket)
  }
}

struct MechanismForceStrip: NSViewRepresentable {
  let samples: [Double]
  let ticket: Int
  let probe: MechanismPresentationProbe?
  let display: MechanismDisplay
  final class Strip: NSView {
    var samples = [Double](), ticket = 0
    weak var probe: MechanismPresentationProbe?
    override func draw(_ dirtyRect: NSRect) {
      super.draw(dirtyRect)
      guard samples.count > 1, !visibleRect.isEmpty, window?.isVisible == true else { return }
      let rect = bounds.insetBy(dx: 2, dy: 3)
      let high = max(samples.max() ?? 0, 1e-12)
      let path = NSBezierPath()
      for (i,value) in samples.enumerated() {
        let point = NSPoint(x: rect.minX + rect.width * Double(i) / Double(samples.count-1),
                            y: rect.minY + rect.height * value / high)
        if i == 0 { path.move(to: point) } else { path.line(to: point) }
      }
      NSColor.systemBlue.setStroke(); path.lineWidth = 1.5; path.stroke()
      probe?.drewForce(ticket)
    }
  }
  func makeNSView(context: Context) -> Strip { Strip() }
  func updateNSView(_ view: Strip, context: Context) {
    if view.ticket != ticket || view.samples != samples {
      view.samples = samples; view.ticket = ticket; view.needsDisplay = true
    }
    view.probe = probe
    display.strip = view
  }
}


@MainActor
func benchmarkMechanismWindow(_ args: [String]) throws {
  guard (args.count == 5 || (args.count == 6 && args[3] == "1")), let pairs = Int(args[3]), (1...100).contains(pairs), var seed = UInt64(args[4]) else {
    throw NetworkError("Expected document, result file, desktop pair count and seed.")
  }
  let document = try BenchProject.read(URL(fileURLWithPath: args[1]))
  guard document.mechanism != nil else { throw NetworkError("Expected an imported mechanism.") }
  let destination = URL(fileURLWithPath: args[2])
  let app = NSApplication.shared
  app.setActivationPolicy(.regular)
  app.finishLaunching()
  var failure: Error?
  Task { @MainActor in
    var windows = [String:BenchWindow](), probes = [String:MechanismPresentationProbe]()
    var samples = [[String:Any]]()
    defer {
      for (key, window) in windows { probes[key]?.prepareClick = nil; window.window.close() }
      document.mechanism?.session.close()
      numiStopWindowApplication()
    }
    do {
      let calibrating = args.count == 6
      // Both timed solvers use the same open document, camera, drawable and
      // helper process. Calibration needs a separate readback for each arm.
      for arm in (calibrating ? ["projected","mujoco"] : ["projected"]) {
        var copy = document
        copy.mechanism!.backend = arm
        copy.mechanism!.solverRevision = 5
        let folder = args.count == 6 ? URL(fileURLWithPath: args[5]).appendingPathComponent(arm) : nil
        if let folder { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) }
        let probe = MechanismPresentationProbe(captureFolder: folder)
        let editor = BenchWindow(copy, name: copy.mechanism!.name, probe: probe)
        windows[arm] = editor; probes[arm] = probe
        editor.present()
        app.activate(ignoringOtherApps: true)
        for _ in 0..<240 {
          if probe.ready { break }
          try await Task.sleep(for: .milliseconds(50))
        }
        guard probe.ready else { throw NetworkError("The displayed \(arm) mechanism did not render its initial mesh frame.") }
        if calibrating { editor.window.orderOut(nil) }
      }
      var firstNative = false
      for block in 0...pairs {
        if block == 0 || block % 2 == 1 {
          seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17
          firstNative = seed & 1 == 0
        } else { firstNative.toggle() }
        let arms: [String] = firstNative ? ["projected","mujoco"] : ["mujoco","projected"]
        for ordinal in arms.indices {
          let arm = arms[ordinal]
          let key = calibrating ? arm : "projected"
          let editor = windows[key]!, probe = probes[key]!
          if calibrating { editor.present() }
          guard let prepare = probe.prepareClick else { throw NetworkError("Workbench controls are unavailable.") }
          prepare(arm)
          try await Task.sleep(for: .milliseconds(120))
          let generation = probe.currentGeneration
          guard editor.clickMechanismRun(), probe.currentGeneration == generation + 1 else { throw NetworkError("The displayed Run button was unavailable.") }
          for _ in 0..<250 {
            if probe.timings["first_motion_ms"] != nil && probe.timings["first_force_trace_ms"] != nil { break }
            try await Task.sleep(for: .milliseconds(12))
          }
          if block == 0, probe.captureFolder != nil, !probe.calibrationComplete {
            throw NetworkError("Could not read all three calibration images from the Metal surface.")
          }
          guard probe.executedBackend == arm else { throw NetworkError("The requested solver did not complete this Run.") }
          var row: [String:Any] = probe.timings
          row["backend"] = arm; row["block"] = block; row["ordinal"] = ordinal
          row["window_visible"] = editor.window.isVisible
          row["window_occluded"] = !editor.window.occlusionState.contains(.visible)
          samples.append(row)
          try JSONSerialization.data(withJSONObject: samples, options: [.prettyPrinted,.sortedKeys]).write(to: destination, options: .atomic)
          guard probe.timings["first_motion_ms"] != nil && probe.timings["first_force_trace_ms"] != nil else { throw NetworkError("Run did not produce both a drawn force trace and a changed rendered frame.") }
          if calibrating { editor.window.orderOut(nil) }
        }
      }
    } catch { failure = error }
  }
  app.run()
  if let failure { throw failure }
}
