import Foundation
import simd

/// Compare accepted states at the same applied control and average forces over
/// the whole 20 ms interval, including every physics step on each side.
struct TowelStepComparison: Encodable {
    struct Maximum: Encodable {
        var value = 0.0
        var control = 0
        mutating func sample(_ next: Double, at index: Int) {
            if next > value { value = next; control = index }
        }
    }
    let firstSubsteps, secondSubsteps, controls: Int
    var clothRmsMm = Maximum(), clothPointMm = Maximum()
    var leftForceN = Maximum(), rightForceN = Maximum()
    var firstPeakLiftMm = 0.0, secondPeakLiftMm = 0.0

    static func read(_ url: URL) throws -> ClothRecording {
        guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 256 * 1024 * 1024 else {
            throw CocoaError(.fileReadTooLarge)
        }
        return try ClothRecording.read(Data(contentsOf: url, options: .mappedIfSafe))
    }

    static func compare(_ a: ClothRecording, _ b: ClothRecording) throws -> Self {
        func issue(_ message: String) -> NSError {
            NSError(domain: "NumiTowelComparison", code: 1, userInfo: [NSLocalizedDescriptionKey:message])
        }
        guard let ar = ClothRunRecipe(a), let br = ClothRunRecipe(b),
              let commands = ar.commands, commands == br.commands, ar.scene == br.scene else {
            throw issue("Choose two complete Panda recordings with the same applied controls.")
        }
        let ap = ar.parameters, bp = br.parameters
        guard ap.controlSubsteps != bp.controlSubsteps else {
            throw issue("Choose a second recording with a different number of physics steps per control.")
        }
        guard a.format == b.format, ap.samePhysics(as: bp) else {
            throw issue("The recordings use different materials or solver settings. Change only the step count.")
        }
        let idA = ap.runtimeIdentity, idB = bp.runtimeIdentity
        let first = a.frames[0], second = b.frames[0]
        guard idA == idB, idA.allSatisfy({ $0?.count == 64 }),
              ap.pins != nil, ap.pins == bp.pins, a.triangles == b.triangles,
              first.positions == second.positions, first.q == second.q, first.pads == second.pads else {
            throw issue("The models, runtimes or initial states differ. Rerun older recordings in this build before comparing step sizes.")
        }
        let stepsA = ap.controlSubsteps, stepsB = bp.controlSubsteps
        var result = Self(firstSubsteps: stepsA, secondSubsteps: stepsB, controls: ar.ticks)
        func interval(_ recording: ClothRecording, _ index: Int, _ steps: Int, _ peakLift: inout Double)
            throws -> (SIMD3<Double>, SIMD3<Double>) {
            var left = SIMD3<Double>.zero, right = SIMD3<Double>.zero
            for step in ((index - 1) * steps + 1)...(index * steps) {
                let frame = recording.frames[step]
                guard frame.pads.count == 2 else { throw issue("A recording is missing a fingertip force.") }
                let l = frame.pads[0], r = frame.pads[1]
                left += SIMD3(l[4], l[5], l[6]); right += SIMD3(r[4], r[5], r[6])
                for i in frame.positions.indices {
                    peakLift = max(peakLift, 1000 * (Double(frame.positions[i].z) - Double(first.positions[i].z)))
                }
            }
            return (left / Double(steps), right / Double(steps))
        }
        for control in 1...ar.ticks {
            try Task.checkCancellation()
            let x = a.frames[control * stepsA].positions, y = b.frames[control * stepsB].positions
            var sum = 0.0
            for i in x.indices {
                let delta = SIMD3<Double>(x[i]) - SIMD3<Double>(y[i])
                let squared = simd_length_squared(delta)
                sum += squared
                result.clothPointMm.sample(1000 * sqrt(squared), at: control)
            }
            result.clothRmsMm.sample(1000 * sqrt(sum / Double(x.count)), at: control)
            let f = try interval(a, control, stepsA, &result.firstPeakLiftMm)
            let g = try interval(b, control, stepsB, &result.secondPeakLiftMm)
            result.leftForceN.sample(simd_distance(f.0, g.0), at: control)
            result.rightForceN.sample(simd_distance(f.1, g.1), at: control)
        }
        return result
    }
}
