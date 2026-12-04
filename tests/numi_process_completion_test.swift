import Foundation

@main
struct ProcessCompletionTest {
    static func main() throws {
        func launch(_ executable: String, _ arguments: [String] = []) -> Process {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: executable)
            process.arguments = arguments
            return process
        }
        let missing = launch("/does-not-exist-numi-test")
        do {
            try NumiChildProcess.run(missing)
            fatalError("missing executable was reported as successful")
        } catch {}
        let exit = launch("/bin/sh", ["-c", "exit 9"])
        let child = try NumiChildProcess(launching: exit)
        child.wait()
        precondition(child.wait(for: .nanoseconds(0)) && exit.terminationStatus == 9)

        let writer = launch("/bin/dd", ["if=/dev/zero", "bs=65536", "count=16"])
        let output = Pipe()
        writer.standardOutput = output
        writer.standardError = FileHandle.nullDevice
        let writing = try NumiChildProcess(launching: writer)
        let bytes = output.fileHandleForReading.readDataToEndOfFile()
        writing.wait()
        precondition(bytes.count == 1_048_576 && writer.terminationStatus == 0)

        var times = [Double]()
        for _ in 0..<31 {
            let process = launch("/usr/bin/true")
            let start = DispatchTime.now().uptimeNanoseconds
            try NumiChildProcess.run(process)
            times.append(Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6)
        }
        let median = times.sorted()[times.count / 2]
        print("Median short-lived helper launch and completion \(median) ms")
        precondition(median < 30, "Short-lived helper regained a polling-sized wait")
    }
}
