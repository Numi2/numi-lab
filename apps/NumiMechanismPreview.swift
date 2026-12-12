import AppKit
import SceneKit
import SwiftUI
import UniformTypeIdentifiers

// Assets and physics poses have different lifetimes. Extract triangles from
// the embedded model once when opening a mesh workbench, including old files.
struct MechanismMeshData {
  struct Instance {
    let mesh: Int?
    let group: Int
    let rgba: SIMD4<Float>
  }
  struct Asset {
    let vertices, indices: Data
  }
  let instances: [Instance]
  let assets: [Asset]

  static func isNeeded(_ inventory: String) -> Bool {
    inventory.split(separator: "\n").contains { row in
      let fields = row.split(separator: "\t", omittingEmptySubsequences: false)
      return fields.count > 4 && fields[0] == "geom" && fields[4] == "7"
    }
  }
  static func load(_ model: MechanismRecord) throws -> Self {
    try model.session.perform(model.packed, inventory: model.inventory) { dir, command, _ in
      let output = dir.appending(path: "preview.bin")
      defer { try? FileManager.default.removeItem(at: output) }
      _ = try command(["--preview-meshes", "-", output.path])
      return try Self(Data(contentsOf: output))
    }
  }
  init(_ data: Data) throws {
    let invalid = NetworkError("Invalid mechanism preview geometry.")
    var at = 0
    func bytes(_ count: Int) throws -> Data {
      guard count <= data.count - at else { throw invalid }
      defer { at += count }
      return data.subdata(in: at..<at + count)
    }
    func word() throws -> UInt32 {
      guard data.count - at >= 4 else { throw invalid }
      defer { at += 4 }
      return data.withUnsafeBytes {
        UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self))
      }
    }
    guard data.count <= 128 << 20, try bytes(4) == Data("NMP1".utf8) else { throw invalid }
    let geoms = try Int(word())
    let meshes = try Int(word())
    guard geoms <= 1024, meshes <= geoms else { throw invalid }
    instances = try (0..<geoms).map { _ in
      let id = try word()
      guard id == UInt32.max || id < meshes else { throw invalid }
      let group = try Int(word())
      let rgba = try SIMD4<Float>(
        Float(bitPattern: word()), Float(bitPattern: word()),
        Float(bitPattern: word()), Float(bitPattern: word()))
      return Instance(mesh: id == UInt32.max ? nil : Int(id), group: group, rgba: rgba)
    }
    assets = try (0..<meshes).map { _ in
      let vertices = try Int(word())
      let indices = try Int(word())
      guard vertices > 0, indices > 0, indices.isMultiple(of: 3) else { throw invalid }
      return try Asset(vertices: bytes(vertices * 24), indices: bytes(indices * 4))
    }
    guard at == data.count else { throw invalid }
  }
}

// SceneKit instances share vertex and index buffers, while keeping their own materials.
final class MechanismSurfaces {
  let instances: [MechanismMeshData.Instance]
  let geometry: [SCNGeometry]
  init(_ input: MechanismMeshData) {
    instances = input.instances
    geometry = input.assets.map { asset in
      func source(_ semantic: SCNGeometrySource.Semantic, offset: Int) -> SCNGeometrySource {
        SCNGeometrySource(
          data: asset.vertices, semantic: semantic, vectorCount: asset.vertices.count / 24,
          usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: 4,
          dataOffset: offset, dataStride: 24)
      }
      let element = SCNGeometryElement(
        data: asset.indices, primitiveType: .triangles,
        primitiveCount: asset.indices.count / 12, bytesPerIndex: 4)
      return SCNGeometry(
        sources: [source(.vertex, offset: 0), source(.normal, offset: 12)], elements: [element])
    }
  }
}

@MainActor final class MechanismCapture {
  weak var view: SCNView?
  func save(name: String) throws {
    guard let view else { throw NetworkError("No preview is open.") }
    let panel = NSSavePanel()
    panel.allowedContentTypes = [.png]
    panel.nameFieldStringValue = (name as NSString).deletingPathExtension + ".png"
    if panel.runModal() == .OK, let url = panel.url {
      try Self.write(view.snapshot(), to: url)
    }
  }
  static func write(_ image: NSImage, to url: URL) throws {
    guard let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff),
      let png = bitmap.representation(using: .png, properties: [:])
    else {
      throw NetworkError("Could not encode the mechanism preview.")
    }
    try png.write(to: url, options: .atomic)
  }
}

struct MechanismPreview: View {
  let model: MechanismRecord
  let fraction: Double
  var focus: LogFocus? = nil
  var ticket = 0
  var probe: MechanismPresentationProbe? = nil
  var display: MechanismDisplay? = nil
  @State private var surfaces: MechanismSurfaces?
  @State private var message = ""
  @State private var showHiddenGroups = false
  @State private var capture = MechanismCapture()
  var body: some View {
    MechanismSceneView(
      model: model, fraction: fraction, focus: focus, ticket: ticket, probe: probe, surfaces: surfaces,
      showHiddenGroups: showHiddenGroups,
      capture: capture, display: display
    )
    .overlay(alignment: .topLeading) {
      if !message.isEmpty {
        Text(message).font(.caption).padding(5).background(.regularMaterial)
      }
    }
    .overlay(alignment: .topTrailing) {
      if surfaces?.instances.contains(where: { $0.group >= 3 }) == true {
        Toggle("Show hidden geom groups", isOn: $showHiddenGroups)
          .toggleStyle(.checkbox).font(.caption).padding(5).background(.regularMaterial)
      }
    }
    .contextMenu {
      Button("Save Preview Image…") {
        do { try capture.save(name: model.name) } catch { message = error.localizedDescription }
      }
    }
    .task(id: model.packed) {
      showHiddenGroups = false
      surfaces = nil
      message = ""
      guard MechanismMeshData.isNeeded(model.inventory) else { return }
      let input = model
      message = "Loading mesh geometry…"
      do {
        let data = try await Task.detached { try MechanismMeshData.load(input) }.value
        try Task.checkCancellation()
        surfaces = MechanismSurfaces(data)
        message = ""
      } catch {
        if !Task.isCancelled { message = error.localizedDescription }
      }
    }
  }
}

struct MechanismSceneView: NSViewRepresentable {
  let model: MechanismRecord
  let fraction: Double
  var focus: LogFocus? = nil
  var ticket = 0
  var probe: MechanismPresentationProbe? = nil
  let surfaces: MechanismSurfaces?
  var showHiddenGroups = false
  var capture: MechanismCapture?
  var display: MechanismDisplay? = nil
  final class Coordinator {
    var surfaces: MechanismSurfaces?
    var marker: SCNNode?
    var camera: SCNNode?
    var nodes = [SCNNode]()
    var inventory = ""
    var rows: [Substring] = []
    var drawRun: ((MechanismRecord, Double, Int) -> Void)?
    var observer: MechanismFrameObserver?
    var initialized = false
    var moved = false
    var lastFrames: Data?
    var lastFrame = -1
    var lastTicket = -1
    var lastShowHiddenGroups = false
    var highlighted = Set<Int>()
  }
  func makeCoordinator() -> Coordinator { Coordinator() }
  func makeNSView(context: Context) -> SCNView {
    let view = Self.sceneView()
    if display != nil {
      view.prepareImmediateFrame(capturing: probe?.captureFolder != nil)
      let observer = MechanismFrameObserver(probe, viewport: view)
      context.coordinator.observer = observer
      view.delegate = observer
    }
    capture?.view = view
    return view
  }
  static func sceneView() -> MechanismViewport {
    let v = MechanismViewport()
    v.scene = SCNScene()
    v.allowsCameraControl = true
    v.autoenablesDefaultLighting = true
    v.backgroundColor = .windowBackgroundColor
    v.antialiasingMode = .multisampling2X
    return v
  }
  func updateNSView(_ v: SCNView, context: Context) {
    let coordinator = context.coordinator
    if let display {
      display.scene = coordinator
      let surfaces = self.surfaces, hidden = showHiddenGroups, observer = probe
      coordinator.drawRun = { [weak v, weak coordinator] record, fraction, ticket in
        guard let v, let coordinator, v.window?.isVisible == true, !v.visibleRect.isEmpty else { return }
        let capture = ticket == 1 ? observer?.captureFolder : nil
        if let capture, let view = v as? MechanismViewport {
          let rest = Self(model: record, fraction: 0, ticket: 0, probe: observer,
                          surfaces: surfaces, showHiddenGroups: hidden)
          rest.updateScene(v, coordinator, immediate: true)
          SCNTransaction.flush()
          _ = view.drawImmediate(ticket: 0, moved: false, probe: observer, capture: capture.appendingPathComponent("rest"))
          _ = view.drawImmediate(ticket: 0, moved: false, probe: observer, capture: capture.appendingPathComponent("rest-control"))
        }
        let preview = Self(model: record, fraction: fraction, ticket: ticket, probe: observer,
                           surfaces: surfaces, showHiddenGroups: hidden)
        preview.updateScene(v, coordinator, immediate: true)
        SCNTransaction.flush()
        if let view = v as? MechanismViewport,
           view.drawImmediate(ticket: ticket, moved: coordinator.moved, probe: observer, capture: capture?.appendingPathComponent("motion")) { return }
        coordinator.observer?.updated(ticket, moved: coordinator.moved)
        v.displayIfNeeded()
      }
    }
    updateScene(v, coordinator)
  }
  func updateScene(_ v: SCNView, _ c: Coordinator, immediate: Bool = false) {
    if c.inventory != model.inventory {
      c.rows = model.inventory.split(separator: "\n").filter { $0.hasPrefix("geom\t") }
    }
    let info = c.rows
    guard !info.isEmpty, let frames = focus?.pose ?? model.poses else { return }
    let width = 1 + 7 * info.count
    let bytes = width * 4
    guard frames.count >= bytes, frames.count % bytes == 0 else { return }
    if c.inventory != model.inventory || c.surfaces !== surfaces {
      c.surfaces = surfaces
      c.camera?.removeFromParentNode()
      c.nodes.forEach { $0.removeFromParentNode() }
      c.nodes = []
      c.inventory = model.inventory
      c.initialized = false
      c.highlighted.removeAll()
      for (index, row) in info.enumerated() {
        let f = row.components(separatedBy: "\t")
        guard f.count >= 14 else { return }
        let kind = Int(f[4]) ?? -1
        let x = Double(f[7]) ?? 0
        let y = Double(f[8]) ?? 0
        let z = Double(f[9]) ?? 0
        let shape: SCNGeometry?
        switch kind {
        case 0:
          shape = SCNBox(
            width: max(2, 2 * x), height: max(2, 2 * y), length: 0.005, chamferRadius: 0)
        case 2: shape = SCNSphere(radius: x)
        case 3: shape = SCNCapsule(capRadius: x, height: 2 * (x + y))
        case 4: shape = SCNSphere(radius: 1)
        case 5: shape = SCNCylinder(radius: x, height: 2 * y)
        case 6: shape = SCNBox(width: 2 * x, height: 2 * y, length: 2 * z, chamferRadius: 0)
        case 7:
          if let surfaces, index < surfaces.instances.count, let id = surfaces.instances[index].mesh
          {
            let shared = surfaces.geometry[id]
            shape = SCNGeometry(sources: shared.sources, elements: shared.elements)
          } else {
            shape = nil
          }
        default: shape = SCNSphere(radius: max(0.005, min(0.1, x)))
        }
        let mat = SCNMaterial()
        mat.diffuse.contents = NSColor(
          srgbRed: Double(f[10]) ?? 0.6, green: Double(f[11]) ?? 0.6, blue: Double(f[12]) ?? 0.6,
          alpha: Double(f[13]) ?? 1)
        if let surfaces, index < surfaces.instances.count {
          let rgba = surfaces.instances[index].rgba
          mat.diffuse.contents = NSColor(
            srgbRed: CGFloat(rgba.x), green: CGFloat(rgba.y),
            blue: CGFloat(rgba.z), alpha: CGFloat(rgba.w))
        }
        if kind > 7 { mat.fillMode = .lines }
        shape?.materials = [mat]
        let node = SCNNode()
        if kind == 0 { node.name = "ground-plane" }
        let geom = SCNNode(geometry: shape)
        if kind == 3 || kind == 5 { geom.eulerAngles.x = .pi / 2 }
        if kind == 4 { geom.scale = SCNVector3(x, y, z) }
        node.addChildNode(geom)
        v.scene?.rootNode.addChildNode(node)
        c.nodes.append(node)
      }
    }
    let frame = min(
      frames.count / bytes - 1, Int(Double(frames.count / bytes - 1) * max(0, min(1, fraction))))
    // Status and plot updates can reevaluate the window without advancing the scene.
    if focus == nil, c.initialized, c.lastFrame == frame, c.lastTicket == ticket,
       c.lastShowHiddenGroups == showHiddenGroups, c.lastFrames == frames { return }
    c.lastFrames = focus == nil ? frames : nil
    c.lastFrame = frame
    c.lastTicket = ticket
    c.lastShowHiddenGroups = showHiddenGroups
    let highlighted = focus?.geoms ?? []
    var moved = false
    frames.withUnsafeBytes { raw in
      func val(_ i: Int) -> Float {
        raw.loadUnaligned(fromByteOffset: frame * bytes + 4 * i, as: Float.self)
      }
      for (g, node) in c.nodes.enumerated() {
        if let surfaces, g < surfaces.instances.count {
          node.isHidden = surfaces.instances[g].group >= 3 && !showHiddenGroups
        }
        if let hit = focus?.contact, g == hit.a || g == hit.b { node.isHidden = false }
        if highlighted.contains(g) != c.highlighted.contains(g), node.name != "ground-plane" {
          node.childNodes.first?.geometry?.firstMaterial?.emission.contents =
            highlighted.contains(g) ? NSColor.systemOrange.withAlphaComponent(0.65) : NSColor.black
        }
        let i = 1 + g * 7
        if probe != nil, ticket != 0, frame > 0, !moved, !node.isHidden, node.childNodes.first?.geometry != nil {
          func initial(_ j: Int) -> Float { raw.loadUnaligned(fromByteOffset: 4 * j, as: Float.self) }
          let delta = SIMD3(val(i)-initial(i), val(i+1)-initial(i+1), val(i+2)-initial(i+2))
          let q = SIMD4(val(i+3),val(i+4),val(i+5),val(i+6))
          let q0 = SIMD4(initial(i+3),initial(i+4),initial(i+5),initial(i+6))
          moved = simd_length_squared(delta) > 1e-14 || min(simd_length_squared(q-q0),simd_length_squared(q+q0)) > 1e-14
        }
        node.simdPosition = SIMD3(val(i), val(i + 1), val(i + 2))
        node.simdOrientation = simd_quatf(
          ix: val(i + 4), iy: val(i + 5), iz: val(i + 6), r: val(i + 3))
      }
    }
    c.moved = moved
    c.highlighted = highlighted
    if let observer = c.observer, surfaces != nil || !MechanismMeshData.isNeeded(model.inventory) {
      // A small mesh can finish before AppKit attaches the view to its window.
      // Arm the initial frame here. A measured motion must be in the visible view.
      if ticket == 0 || (v.window?.isVisible == true && !v.visibleRect.isEmpty) {
        // The ordinary layer is underneath the direct frame until handoff.
        let reveal = (v as? MechanismViewport)?.activePulse
        observer.updated(ticket, moved: moved && !immediate && reveal == nil, reveal: immediate ? nil : reveal)
      }
    }
    v.needsDisplay = true
    if !c.initialized {
      var low = SIMD3<Float>(repeating: .infinity)
      var high = -low
      for (index, node) in c.nodes.enumerated() {
        guard !node.isHidden, info[index].components(separatedBy: "\t")[4] != "0",
          let geom = node.childNodes.first, let shape = geom.geometry
        else { continue }
        let (a, b) = shape.boundingBox
        for x in [a.x, b.x] {
          for y in [a.y, b.y] {
            for z in [a.z, b.z] {
              let p = geom.simdConvertPosition(SIMD3(Float(x), Float(y), Float(z)), to: nil)
              low = simd_min(low, p)
              high = simd_max(high, p)
            }
          }
        }
      }
      let center = low.x.isFinite ? (low + high) / 2 : .zero
      let extent = low.x.isFinite ? max(0.02, simd_length(high - low) / 2) : 0.45
      let camera = SCNNode()
      camera.camera = SCNCamera()
      camera.camera?.zNear = 0.002
      camera.camera?.zFar = 1000
      camera.simdPosition = center + SIMD3(1.8, -2, 1.15) * extent
      camera.simdLook(at: center, up: SIMD3(0, 0, 1), localFront: SIMD3(0, 0, -1))
      v.scene?.rootNode.addChildNode(camera)
      v.pointOfView = camera
      v.defaultCameraController.target = SCNVector3(center)
      c.camera = camera
      c.initialized = true
    }
    v.identifier = .init(focus == nil ? "mechanism.preview" : "recording.focusedScene")
    if let peak = focus?.contact, peak.a >= 0 {
      if c.marker == nil {
        // A contact lies between opaque surfaces. Draw a two-tone pin at its true
        // world coordinate after the geometry pass, including in offscreen exports.
        let node = SCNNode()
        for (order, radius, color) in [
          (1000, 1.0, NSColor.black),
          (1001, 0.74, NSColor(srgbRed: 1, green: 0.9, blue: 0.04, alpha: 1)),
        ] {
          let sphere = SCNSphere(radius: radius)
          let paint = SCNMaterial()
          paint.lightingModel = .constant
          paint.diffuse.contents = color
          paint.readsFromDepthBuffer = false
          paint.writesToDepthBuffer = false
          sphere.materials = [paint]
          let dot = SCNNode(geometry: sphere)
          dot.renderingOrder = order
          node.addChildNode(dot)
        }
        v.scene?.rootNode.addChildNode(node)
        c.marker = node
      }
      let point = SIMD3<Float>(Float(peak.x), Float(peak.y), Float(peak.z))
      let radius = max(0.001, simd_distance(c.camera?.simdPosition ?? point, point) * 0.013)
      c.marker?.simdScale = SIMD3(repeating: radius)
      c.marker?.simdPosition = point
    } else {
      c.marker?.removeFromParentNode()
      c.marker = nil
    }
  }
}

extension MechanismSceneView {
  // Export uses exactly the scene and recorded transforms shown by the scrubber.
  @MainActor static func exportPNG(
    _ model: MechanismRecord, fraction: Double, focus: LogFocus? = nil, to url: URL
  ) throws {
    guard let poses = model.poses, !poses.isEmpty, fraction.isFinite, (0...1).contains(fraction)
    else {
      throw NetworkError("Choose a recorded mechanism and a replay fraction between 0 and 1.")
    }
    let surfaces =
      try MechanismMeshData.isNeeded(model.inventory)
      ? MechanismSurfaces(MechanismMeshData.load(model)) : nil
    let preview = Self(model: model, fraction: fraction, focus: focus, surfaces: surfaces)
    let view = sceneView()
    preview.updateScene(view, Coordinator())
    guard let camera = view.pointOfView, let device = MTLCreateSystemDefaultDevice() else {
      throw NetworkError(
        "A recorded camera view and Metal device are required to export a preview.")
    }
    let renderer = SCNRenderer(device: device, options: nil)
    renderer.scene = view.scene
    renderer.pointOfView = camera
    renderer.autoenablesDefaultLighting = true
    renderer.scene?.background.contents = NSColor(calibratedWhite: 0.93, alpha: 1)
    let image = renderer.snapshot(
      atTime: 0, with: CGSize(width: 1200, height: 800), antialiasingMode: .multisampling4X)
    try MechanismCapture.write(image, to: url)
  }
}
