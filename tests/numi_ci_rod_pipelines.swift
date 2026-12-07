import Foundation
import Metal

// The released rod probe can report an empty reason when its contact count is
// zero. Compare the actual pipelines before attributing this to the virtual GPU.
guard CommandLine.arguments.count == 2, let device = MTLCreateSystemDefaultDevice() else {
    exit(2)
}
do {
    let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
    let names = ["mr_discrete_elastic_rod_step", "mr_resolve_rod_rigid_attachments",
                 "mr_apply_rod_rigid_reactions", "mr_rod_tool_narrowphase", "mr_solve_rod_tool_contacts"]
    var failed = false
    for name in names {
        guard let function = library.makeFunction(name: name) else {
            print("missing \(name)")
            exit(2)
        }
        do {
            _ = try device.makeComputePipelineState(function: function)
        } catch let error as NSError {
            print("unsupported \(name) \(error.domain) \(error.code)")
            failed = true
        }
    }
    exit(failed ? 1 : 0)
} catch {
    print("could not load Metal library: \(error)")
    exit(2)
}
