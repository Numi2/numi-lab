import Foundation
import Darwin

/// Each open editor owns one locked recovery directory. Another app instance
/// can claim it only after the owning process exits or releases the lock.
final class RecoverySlot: @unchecked Sendable {
    enum Kind: String { case network, study }
    let folder: URL
    let kind: Kind
    private let fd: Int32
    private let io=DispatchQueue(label:"com.numilab.document-recovery",qos:.utility)
    private let state=NSLock()
    private var generation:UInt64=0
    private var deleted=false
    static var root:URL {
        if let path=ProcessInfo.processInfo.environment["NUMI_RECOVERY_DIRECTORY"] { return URL(fileURLWithPath:path,isDirectory:true) }
        return URL.applicationSupportDirectory.appending(path:"Numi Lab/Recovery",directoryHint:.isDirectory)
    }
    private init(_ directory:URL,kind:Kind,create:Bool) throws {
        folder=directory;self.kind=kind
        if create { try FileManager.default.createDirectory(at:directory,withIntermediateDirectories:true) }
        let descriptor=Darwin.open(directory.path,O_RDONLY | O_CLOEXEC)
        guard descriptor>=0 else { throw CocoaError(.fileReadNoSuchFile) }
        guard flock(descriptor,LOCK_EX|LOCK_NB)==0 else {
            Darwin.close(descriptor)
            throw NetworkError("The document is already open in another process.")
        }
        fd=descriptor
    }
    convenience init(kind:Kind) throws {
        try self.init(Self.root.appending(path:UUID().uuidString+"."+kind.rawValue),kind:kind,create:true)
    }
    static func claim(_ folder:URL) throws -> RecoverySlot {
        guard let kind=Kind(rawValue:folder.pathExtension) else { throw NetworkError("Unknown recovered document.") }
        return try Self(folder,kind:kind,create:false)
    }
    static func available() -> [URL] {
        let files=(try? FileManager.default.contentsOfDirectory(at:root,includingPropertiesForKeys:nil)) ?? []
        return files.sorted(by: { $0.lastPathComponent<$1.lastPathComponent }).filter {
            guard FileManager.default.fileExists(atPath:$0.appending(path:"draft.json").path),
                  let slot=try? claim($0) else { return false }
            return withExtendedLifetime(slot) { true }
        }
    }
    func read<T:Decodable>(_ type:T.Type) throws -> T {
        try JSONDecoder().decode(type,from:Data(contentsOf:folder.appending(path:"draft.json")))
    }
    func save<T:Encodable & Sendable>(_ draft:T, onError:@escaping @MainActor @Sendable (Error)->Void) {
        let ticket=state.withLock { generation &+= 1; return generation }
        io.async { [self] in
            guard state.withLock({ !deleted && ticket==generation }) else { return }
            do {
                let data=try JSONEncoder().encode(draft)
                try data.write(to:folder.appending(path:"draft.json"),options:.atomic)
            } catch { DispatchQueue.main.async { onError(error) } }
        }
    }
    func flush() { io.sync {} }
    func clear() throws {
        state.withLock { generation &+= 1 }
        try io.sync {
            let url=folder.appending(path:"draft.json")
            if FileManager.default.fileExists(atPath:url.path) { try FileManager.default.removeItem(at:url) }
        }
    }
    func retire() throws {
        state.withLock { generation &+= 1;deleted=true }
        try io.sync { try FileManager.default.removeItem(at:folder) }
    }
    deinit { Darwin.close(fd) }
}

@MainActor
final class EditorHistory<T> {
    private var previous=[T](), following=[T]()
    var canUndo:Bool { !previous.isEmpty }
    var canRedo:Bool { !following.isEmpty }
    func record(_ old:T) {
        if previous.count>=50 { previous.removeFirst() }
        previous.append(old);following.removeAll()
    }
    func undo(_ current:T)->T? { guard let last=previous.popLast() else { return nil };following.append(current);return last }
    func redo(_ current:T)->T? { guard let next=following.popLast() else { return nil };previous.append(current);return next }
    func reset() { previous=[];following=[] }
}
