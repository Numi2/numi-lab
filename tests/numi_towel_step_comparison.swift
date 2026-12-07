import Foundation

@main
struct StepComparisonTests {
    static func recording(steps: Int, pulse: Bool, action: Double = 0, law: String = "fixed-speed") throws -> ClothRecording {
        let model = String(repeating: "a", count: 64)
        var doc: [String: Any] = ["format":"numi.cloth.v2", "schemaRevision":4, "frictionLaw":law,
            "worldSHA256":model, "solverCodeSHA256":model, "rigAssetsSHA256":model, "shaderSHA256":model,
            "optimizerWeightsSHA256":model, "scene":"panda-fold", "dt":0.02 / Double(steps), "pins":[0],
            "triangles":[[0,1,2]], "controlSubsteps":steps, "solver":"tangent", "shear":35, "bulk":80,
            "bend":0.00008, "density":0.32, "friction":0.7, "iterations":4, "repairSweeps":16, "learnedIterations":1, "newton":true]
        var frames = [[String:Any]]()
        for i in 0...2*steps {
            var positions = Array(repeating:[0.0,0.0,0.0],count:9)
            var pads = Array(repeating:[0.0,0,0,0.01,0,0,0],count:2)
            if pulse && i == steps { positions[7][2] = 0.006; pads[0][5] = 8 }
            if pulse && (i == steps - 1 || i == steps) { pads[1][5] = -8 }
            frames.append(["steps":i,"status":0,"rms":0,"worstNode":0,"worstForceResidualN":0,
                           "positions":positions, "pads":pads, "q":Array(repeating:0.0,count:9),
                           "action":i == 0 ? [] : Array(repeating:action,count:9)])
        }
        doc["frames"] = frames
        return try ClothRecording.read(JSONSerialization.data(withJSONObject: doc))
    }
    static func main() throws {
        let coarse = try recording(steps:4, pulse:false), fine = try recording(steps:8, pulse:true)
        let result = try TowelStepComparison.compare(coarse, fine)
        precondition(result.controls == 2 && abs(result.clothRmsMm.value - 2) < 1e-6)
        precondition(abs(result.clothPointMm.value - 6) < 1e-6 && result.clothPointMm.control == 1)
        precondition(result.leftForceN.value == 1 && result.rightForceN.value == 2 && result.rightForceN.control == 1)
        precondition(abs(result.secondPeakLiftMm - 6) < 1e-6 && result.firstPeakLiftMm == 0)
        let reverse = try TowelStepComparison.compare(fine, coarse)
        precondition(reverse.firstSubsteps == 8 && reverse.leftForceN.value == result.leftForceN.value)
        precondition((try? TowelStepComparison.compare(fine, fine)) == nil)
        let different = try recording(steps:8, pulse:false, action:0.5)
        precondition((try? TowelStepComparison.compare(coarse, different)) == nil)
        precondition((try? recording(steps:8, pulse:false, law:"unknown")) == nil)
        print("Matched cloth displacement, bilateral interval forces, reversed order and incompatible inputs.")
    }
}
