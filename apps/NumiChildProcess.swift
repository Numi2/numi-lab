import Foundation

/// Arms completion before launch so even a child that exits immediately wakes
/// its caller. A caller using a pipe must drain its output before waiting.
struct NumiChildProcess {
    private let finished = DispatchGroup()

    init(launching process: Process) throws {
        let group = finished
        group.enter()
        process.terminationHandler = { _ in group.leave() }
        do {
            try process.run()
        } catch {
            process.terminationHandler = nil
            group.leave()
            throw error
        }
    }

    func wait() { finished.wait() }

    func wait(for interval: DispatchTimeInterval) -> Bool {
        finished.wait(timeout: .now() + interval) == .success
    }

    static func run(_ process: Process) throws {
        try Self(launching: process).wait()
    }
}
