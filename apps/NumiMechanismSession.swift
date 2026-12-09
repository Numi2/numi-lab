import Foundation
import Darwin
import MetalRoboC

// Value copies of an open mechanism share its process. Only the immutable
// compiled asset survives a run; the helper creates fresh physics state.
final class MechanismSession: @unchecked Sendable {
  private final class Worker {
    let process = Process()
    let input: FileHandle
    let output: FileHandle
    let directory: URL
    let packed: Data
    private(set) var inventory = ""


    private static func share(_ data: Data) -> String? {
      let name = "/nl" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24)
      let fd = numi_create_model_memory(name)
      guard fd >= 0 else { return nil }
      defer { Darwin.close(fd) }
      guard ftruncate(fd, off_t(data.count)) == 0,
            let address = mmap(nil, data.count, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0),
            address != MAP_FAILED else {
        shm_unlink(name)
        return nil
      }
      data.copyBytes(to: address.assumingMemoryBound(to: UInt8.self), count: data.count)
      munmap(address, data.count)
      return name
    }

    init(_ data: Data) throws {
      guard !data.isEmpty, data.count <= BenchArchive.modelLimit else {
        throw NetworkError("Invalid compiled mechanism size.")
      }
      packed = data
      directory = try numiDocumentWorkspace(near: nil)
      let requests = Pipe(), responses = Pipe()
      input = requests.fileHandleForWriting
      output = responses.fileHandleForReading
      _ = fcntl(input.fileDescriptor, F_SETNOSIGPIPE, 1)
      process.executableURL = Bundle.main.bundleURL.appending(path: "Contents/Helpers/metalrobo_mechanism")
      let shared = Self.share(data)
      defer { if let shared { shm_unlink(shared) } }
      process.arguments = ["--model-session"] + (shared.map { [$0, String(data.count)] } ?? [])
      process.standardInput = requests
      process.standardOutput = responses
      do {
        try process.run()
        try requests.fileHandleForReading.close()
        try responses.fileHandleForWriting.close()
        if shared == nil {
          try input.write(contentsOf: Self.word(data.count))
          try input.write(contentsOf: data)
        }
        inventory = try response()
      } catch {
        close()
        throw error
      }
    }

    func close() {
      try? input.close()
      try? output.close()
      if process.isRunning { process.terminate() }
      try? FileManager.default.removeItem(at: directory)
    }

    static func word(_ value: Int) -> Data {
      withUnsafeBytes(of: UInt32(value).littleEndian) { Data($0) }
    }
    private func read(_ count: Int) throws -> Data {
      var data = Data()
      while data.count < count {
        guard let piece = try output.read(upToCount: count - data.count), !piece.isEmpty else {
          throw NetworkError("The mechanism worker stopped before returning its result.")
        }
        data.append(piece)
      }
      return data
    }
    private func response() throws -> String {
      let header = try read(8)
      let (status, length) = header.withUnsafeBytes { bytes in
        (bytes.loadUnaligned(as: UInt32.self), Int(bytes.loadUnaligned(fromByteOffset: 4, as: UInt32.self)))
      }
      guard status <= 1, length <= 16 << 20 else { throw NetworkError("Invalid mechanism worker response.") }
      let data = try read(length)
      guard let text = String(data: data, encoding: .utf8) else { throw NetworkError("Invalid mechanism worker text.") }
      if status != 0 { throw NetworkError(text) }
      return text
    }
    func command(_ args: [String]) throws -> String {
      var frame = Self.word(args.count)
      for arg in args {
        let bytes = Data(arg.utf8)
        guard bytes.count <= 65536 else { throw NetworkError("Mechanism argument is too long.") }
        frame.append(Self.word(bytes.count))
        frame.append(bytes)
      }
      try input.write(contentsOf: frame)
      return try response()
    }
  }

  private let lock = NSLock()
  private var worker: Worker?
  private(set) var loadCount = 0
  deinit { worker?.close() }

  func close() {
    lock.withLock {
      worker?.close()
      worker = nil
    }
  }

  func perform<T>(_ packed: Data, inventory: String, _ action: (URL, ([String]) throws -> String) throws -> T) throws -> T {
    lock.lock()
    defer { lock.unlock() }
    let current: Worker
    if let worker, worker.process.isRunning, worker.packed == packed {
      current = worker
    } else {
      worker?.close()
      worker = nil
      current = try Worker(packed)
      worker = current
      loadCount += 1
    }
    guard current.inventory == inventory else { throw NetworkError("The embedded body and joint inventory changed.") }
    return try action(current.directory, current.command)
  }
}

