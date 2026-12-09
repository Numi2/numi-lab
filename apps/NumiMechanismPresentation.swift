import AppKit
import Foundation
import SceneKit
import SwiftUI

// The desktop probe stamps real draw callbacks. It never advances playback.
final class MechanismPresentationProbe: @unchecked Sendable {
  private let lock = NSLock()
  private var generation = 0
  private var start: UInt64 = 0
  private var motion: Double?, force: Double?
  private var sceneReady = false
  private var phases = [String:Double]()
  func begin() -> Int {
    lock.withLock {
      generation += 1; start = DispatchTime.now().uptimeNanoseconds
      motion = nil; force = nil; phases = [:]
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
  let probe: MechanismPresentationProbe
  private let lock = NSLock()
  private var pending: (Int,Bool)?
  private var rendering: (Int,Bool)?
  init(_ probe: MechanismPresentationProbe) { self.probe = probe }
  func updated(_ ticket: Int, moved: Bool) { lock.withLock { pending = (ticket,moved) } }
  func renderer(_ renderer: SCNSceneRenderer, willRenderScene scene: SCNScene, atTime time: TimeInterval) {
    lock.withLock { rendering = pending }
  }
  func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
    if let current = lock.withLock({ rendering }) { probe.rendered(current.0, moved: current.1) }
  }
}

struct MechanismForceStrip: NSViewRepresentable {
  let samples: [Double]
  let ticket: Int
  let probe: MechanismPresentationProbe?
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
  }
}


@MainActor
func benchmarkMechanismWindow(_ args: [String]) throws {
  guard args.count == 5, let pairs = Int(args[3]), (1...100).contains(pairs), var seed = UInt64(args[4]) else {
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
      for window in windows.values { window.window.close() }
      document.mechanism?.session.close()
      numiStopWindowApplication()
    }
    do {
      for arm in ["projected","mujoco"] {
        var copy = document
        copy.mechanism!.backend = arm
        copy.mechanism!.solverRevision = 5
        let probe = MechanismPresentationProbe()
        let editor = BenchWindow(copy, name: copy.mechanism!.name, probe: probe)
        windows[arm] = editor; probes[arm] = probe
        editor.present()
        app.activate(ignoringOtherApps: true)
        for _ in 0..<240 {
          if probe.ready { break }
          try await Task.sleep(for: .milliseconds(50))
        }
        guard probe.ready else { throw NetworkError("The displayed \(arm) mechanism did not render its initial mesh frame.") }
        editor.window.orderOut(nil)
      }
      for block in 0...pairs {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17
        for arm in (seed & 1 == 0 ? ["projected","mujoco"] : ["mujoco","projected"]) {
          let editor = windows[arm]!, probe = probes[arm]!
          editor.present()
          try await Task.sleep(for: .milliseconds(120))
          guard editor.clickMechanismRun() else { throw NetworkError("The displayed Run button was unavailable.") }
          for _ in 0..<250 {
            if probe.timings["first_motion_ms"] != nil && probe.timings["first_force_trace_ms"] != nil { break }
            try await Task.sleep(for: .milliseconds(12))
          }
          var row: [String:Any] = probe.timings
          row["backend"] = arm; row["block"] = block
          row["window_visible"] = editor.window.isVisible
          row["window_occluded"] = !editor.window.occlusionState.contains(.visible)
          samples.append(row)
          try JSONSerialization.data(withJSONObject: samples, options: [.prettyPrinted,.sortedKeys]).write(to: destination, options: .atomic)
          guard probe.timings["first_motion_ms"] != nil && probe.timings["first_force_trace_ms"] != nil else { throw NetworkError("Run did not produce both a drawn force trace and a changed rendered frame.") }
          editor.window.orderOut(nil)
        }
      }
    } catch { failure = error }
  }
  app.run()
  if let failure { throw failure }
}

