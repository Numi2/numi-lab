import AppKit
import MetalKit
import SceneKit

// Keep the fast drawable visible until SceneKit has rendered a later scene
// update. Camera gestures immediately return control to the normal SCNView.
@MainActor final class MechanismViewport: SCNView {
  private var immediate: Surface?
  private var renderer: SCNRenderer?
  private var queue: MTLCommandQueue?
  private var pulseID = 0
  private var published = false

  private final class Surface: MTKView, MTKViewDelegate {
    var encode: (() -> Void)?
    func draw(in view: MTKView) { encode?() }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
  }

  func prepareImmediateFrame(capturing: Bool) {
    guard immediate == nil, let device, let queue = device.makeCommandQueue() else { return }
    let view = Surface(frame: bounds, device: device)
    view.delegate = view
    view.framebufferOnly = !capturing
    view.isPaused = true
    view.enableSetNeedsDisplay = false
    view.autoResizeDrawable = true
    view.colorPixelFormat = colorPixelFormat
    view.depthStencilPixelFormat = .depth32Float_stencil8
    view.sampleCount = device.supportsTextureSampleCount(2) ? 2 : 1
    view.autoresizingMask = [.width, .height]
    view.isHidden = true
    view.setAccessibilityElement(false)
    addSubview(view)
    immediate = view
    renderer = SCNRenderer(device: device, options: nil)
    self.queue = queue
  }

  var activePulse: Int? { published ? pulseID : nil }

  func yieldToScene(_ id: Int) {
    guard published, pulseID == id else { return }
    published = false
    immediate?.isHidden = true
  }

  override func mouseDown(with event: NSEvent) {
    yieldToScene(pulseID)
    super.mouseDown(with: event)
  }
  override func rightMouseDown(with event: NSEvent) {
    yieldToScene(pulseID)
    super.rightMouseDown(with: event)
  }
  override func otherMouseDown(with event: NSEvent) {
    yieldToScene(pulseID)
    super.otherMouseDown(with: event)
  }
  override func scrollWheel(with event: NSEvent) {
    yieldToScene(pulseID)
    super.scrollWheel(with: event)
  }
  override func magnify(with event: NSEvent) {
    yieldToScene(pulseID)
    super.magnify(with: event)
  }

  func drawImmediate(ticket: Int, moved: Bool, probe: MechanismPresentationProbe?, capture: URL? = nil) -> Bool {
    guard let surface = immediate, window?.isVisible == true, !visibleRect.isEmpty else { return false }
    surface.frame = bounds
    surface.isHidden = false
    var submitted = false
    surface.encode = { [unowned self, unowned surface] in
      submitted = self.encode(surface, ticket: ticket, moved: moved, probe: probe, capture: capture)
    }
    surface.draw()
    surface.encode = nil
    if !submitted { surface.isHidden = true; published = false }
    return submitted
  }

  private func encode(_ surface: Surface, ticket: Int, moved: Bool,
                      probe: MechanismPresentationProbe?, capture: URL?) -> Bool {
    guard let renderer, let camera = pointOfView, let scene,
          let buffer = queue?.makeCommandBuffer() else { return false }
    guard let pass = surface.currentRenderPassDescriptor, let drawable = surface.currentDrawable else {
      surface.isHidden = true
      published = false
      return false
    }
    if renderer.scene !== scene { renderer.scene = scene }
    renderer.pointOfView = camera
    renderer.autoenablesDefaultLighting = autoenablesDefaultLighting
    renderer.showsStatistics = false
    let bg = backgroundColor.usingColorSpace(.deviceRGB) ?? .black
    pass.colorAttachments[0].clearColor = MTLClearColorMake(bg.redComponent,bg.greenComponent,bg.blueComponent,bg.alphaComponent)
    let viewport = CGRect(origin: .zero, size: surface.drawableSize)
    renderer.render(atTime: sceneTime, viewport: viewport, commandBuffer: buffer, passDescriptor: pass)
    let texture = drawable.texture
    let width = texture.width, height = texture.height, rowBytes = ((texture.width * 4 + 255) / 256) * 256
    var pixels: MTLBuffer?
    if capture != nil, [.bgra8Unorm, .bgra8Unorm_srgb].contains(texture.pixelFormat),
       let storage = surface.device?.makeBuffer(length: rowBytes * height, options: .storageModeShared),
       let copy = buffer.makeBlitCommandEncoder() {
      copy.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                sourceSize: MTLSize(width: width, height: height, depth: 1),
                to: storage, destinationOffset: 0, destinationBytesPerRow: rowBytes,
                destinationBytesPerImage: rowBytes * height)
      copy.endEncoding()
      pixels = storage
    }
    pulseID += 1
    let id = pulseID
    published = true
    buffer.present(drawable)
    buffer.addCompletedHandler { [weak self] buffer in
      if buffer.status == .completed {
        probe?.rendered(ticket, moved: moved)
        probe?.phase(ticket, "metal_frame_complete_ms")
      } else {
        DispatchQueue.main.async { self?.yieldToScene(id) }
      }
    }
    buffer.commit()
    if let capture, let pixels {
      // Readback only on an explicitly requested calibration run, outside the timing suite.
      buffer.waitUntilCompleted()
      if buffer.status == .completed {
        let path = capture.appendingPathExtension("bgra")
        var bytes = Data("BGRA \(width) \(height) \(rowBytes)\n".utf8)
        bytes.append(pixels.contents().assumingMemoryBound(to: UInt8.self), count: pixels.length)
        do {
          try bytes.write(to: path, options: .atomic)
          probe?.savedFrame(capture.lastPathComponent)
        } catch {
          NSLog("Mechanism drawable calibration write failed: %@", error.localizedDescription)
        }
      }
    }
    return true
  }
}
