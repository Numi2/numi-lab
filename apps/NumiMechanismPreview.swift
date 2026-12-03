import AppKit
import SceneKit
import SwiftUI

struct MechanismPreview: NSViewRepresentable {
  let model: MechanismRecord
  let fraction: Double
  final class Coordinator {
    var nodes = [SCNNode]()
    var inventory = ""
    var initialized = false
  }
  func makeCoordinator() -> Coordinator { Coordinator() }
  func makeNSView(context: Context) -> SCNView {
    let v = SCNView()
    v.scene = SCNScene()
    v.allowsCameraControl = true
    v.autoenablesDefaultLighting = true
    v.backgroundColor = .windowBackgroundColor
    v.antialiasingMode = .multisampling2X
    return v
  }
  func updateNSView(_ v: SCNView, context: Context) {
    let c = context.coordinator
    let info = model.inventory.split(separator: "\n").filter { $0.hasPrefix("geom\t") }
    guard !info.isEmpty, let frames = model.poses else { return }
    let width = 1 + 7 * info.count
    let bytes = width * 4
    guard frames.count >= bytes, frames.count % bytes == 0 else { return }
    if c.inventory != model.inventory {
      c.nodes.forEach { $0.removeFromParentNode() }
      c.nodes = []
      c.inventory = model.inventory
      c.initialized = false
      for row in info {
        let f = row.components(separatedBy: "\t")
        guard f.count >= 14 else { return }
        let kind = Int(f[4]) ?? -1
        let x = Double(f[7]) ?? 0
        let y = Double(f[8]) ?? 0
        let z = Double(f[9]) ?? 0
        let shape: SCNGeometry
        switch kind {
        case 0:
          shape = SCNBox(
            width: max(2, 2 * x), height: max(2, 2 * y), length: 0.005, chamferRadius: 0)
        case 2: shape = SCNSphere(radius: x)
        case 3: shape = SCNCapsule(capRadius: x, height: 2 * (x + y))
        case 4: shape = SCNSphere(radius: 1)
        case 5: shape = SCNCylinder(radius: x, height: 2 * y)
        case 6: shape = SCNBox(width: 2 * x, height: 2 * y, length: 2 * z, chamferRadius: 0)
        default: shape = SCNSphere(radius: max(0.005, min(0.1, x)))
        }
        let mat = SCNMaterial()
        mat.diffuse.contents = NSColor(
          srgbRed: Double(f[10]) ?? 0.6, green: Double(f[11]) ?? 0.6, blue: Double(f[12]) ?? 0.6,
          alpha: Double(f[13]) ?? 1)
        if kind > 6 { mat.fillMode = .lines }
        shape.materials = [mat]
        let node = SCNNode()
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
    frames.withUnsafeBytes { raw in
      func val(_ i: Int) -> Float {
        raw.loadUnaligned(fromByteOffset: frame * bytes + 4 * i, as: Float.self)
      }
      for (g, node) in c.nodes.enumerated() {
        let i = 1 + g * 7
        node.simdPosition = SIMD3(val(i), val(i + 1), val(i + 2))
        node.simdOrientation = simd_quatf(
          ix: val(i + 4), iy: val(i + 5), iz: val(i + 6), r: val(i + 3))
      }
    }
    if !c.initialized {
      let points = c.nodes.enumerated().filter {
        info[$0.offset].components(separatedBy: "\t")[4] != "0"
      }.map { $0.element.simdPosition }
      let center = points.reduce(SIMD3<Float>(repeating: 0), +) / Float(max(1, points.count))
      let extent = max(0.45, points.map { simd_length($0 - center) }.max() ?? 1)
      let camera = SCNNode()
      camera.camera = SCNCamera()
      camera.camera?.zNear = 0.002
      camera.camera?.zFar = 1000
      camera.simdPosition = center + SIMD3(1.8, -2, 1.15) * extent
      camera.simdLook(at: center, up: SIMD3(0, 0, 1), localFront: SIMD3(0, 0, -1))
      v.scene?.rootNode.addChildNode(camera)
      v.pointOfView = camera
      v.defaultCameraController.target = SCNVector3(center)
      c.initialized = true
    }
  }
}
