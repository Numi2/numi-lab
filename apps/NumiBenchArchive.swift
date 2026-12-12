import Foundation
import CryptoKit
import Darwin

// Large .numibench files keep the small Codable document separate from the binary
// model. All bytes travel in one file, with no paths to the original machine.
enum BenchArchive {
  // Keep small fixtures readable while avoiding Base64 for mesh assets.
  static let inlineLimit = 1 << 20
  static let modelLimit = 1024 << 20
  static let metadataLimit = 128 << 20
  private static let signature = Data("NUMIBCH1".utf8)
  private static let headerSize = 16

  private struct Manifest: Codable {
    var modelBytes: Int
    var modelSHA256: String
    var project: BenchProject
  }

  private static func fingerprint(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  static func read(_ url: URL) throws -> BenchProject {
    let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard values.isRegularFile == true, let size = values.fileSize,
      size <= headerSize + metadataLimit + modelLimit else {
      throw NetworkError("Choose a regular workbench file within the supported size.")
    }
    let file = try Data(contentsOf: url, options: .alwaysMapped)
    guard file.starts(with: signature) else {
      guard file.count <= metadataLimit else { throw NetworkError("Legacy workbench exceeds 128 MiB.") }
      return try JSONDecoder().decode(BenchProject.self, from: file)
    }
    guard file.count >= headerSize else { throw NetworkError("Incomplete workbench header.") }
    let length = file.withUnsafeBytes {
      UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
    }
    guard length > 0, length <= metadataLimit, length <= file.count - headerSize else {
      throw NetworkError("Invalid workbench metadata length.")
    }
    let offset = headerSize + Int(length)
    let manifest = try JSONDecoder().decode(Manifest.self, from: file[headerSize..<offset])
    var project = manifest.project
    guard project.mechanism?.packed.isEmpty == true, project.lift == nil,
      (1...modelLimit).contains(manifest.modelBytes), file.count - offset == manifest.modelBytes
    else { throw NetworkError("Incomplete or ambiguous workbench model.") }
    let asset = file[offset...]
    guard fingerprint(asset) == manifest.modelSHA256 else {
      throw NetworkError("The packed mechanism checksum differs from the saved document.")
    }
    project.mechanism!.packed = asset
    return project
  }

  static func write(_ project: BenchProject, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    guard let asset = project.mechanism?.packed, asset.count > inlineLimit else {
      let data = try encoder.encode(project)
      guard data.count <= metadataLimit else { throw NetworkError("Workbench metadata exceeds 128 MiB.") }
      try data.write(to: url, options: .atomic)
      return
    }
    guard asset.count <= modelLimit else { throw NetworkError("Packed mechanism exceeds 1 GiB.") }
    var metadata = project
    metadata.mechanism!.packed = Data()
    let manifest = try encoder.encode(Manifest(modelBytes: asset.count, modelSHA256: fingerprint(asset), project: metadata))
    guard manifest.count <= metadataLimit else { throw NetworkError("Workbench metadata exceeds 128 MiB.") }
    let staged = url.deletingLastPathComponent().appending(path: ".numi-save-" + UUID().uuidString)
    let fd = open(staged.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
    guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    defer { try? FileManager.default.removeItem(at: staged) }
    try handle.write(contentsOf: signature)
    var length = UInt64(manifest.count).littleEndian
    try withUnsafeBytes(of: &length) { try handle.write(contentsOf: Data($0)) }
    try handle.write(contentsOf: manifest)
    var start = asset.startIndex
    while start < asset.endIndex {
      let end = min(start + (4 << 20), asset.endIndex)
      try handle.write(contentsOf: asset[start..<end])
      start = end
    }
    try handle.synchronize()
    try handle.close()
    guard rename(staged.path, url.path) == 0 else {
      throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
  }
}
