import CryptoKit
import Foundation
import SwiftUI
import simd

enum TowelFinger: Int, CaseIterable, Identifiable {
    case left, right
    var id: Self { self }
    var name: String { self == .left ? "Left" : "Right" }
}

struct TowelLoadTrace {
    let vectors: [SIMD3<Double>?]
    let peakFrame: Int?
    let peak: Double
    let path: Path

    init(_ vectors: [SIMD3<Double>?], times: [Double], intervals: Bool) {
        self.vectors = vectors
        let duration = (times.last ?? 0) - (times.first ?? 0)
        var largest = 0.0, firstPeak: Int?
        var line = Path(), connected = false
        for (i, vector) in vectors.enumerated() {
            guard let vector else { connected = false; continue }
            let load = simd_length(vector)
            if firstPeak == nil || load > largest { largest = load; firstPeak = i }
            let point = CGPoint(x: duration > 0 ? (times[i] - times[0]) / duration : 0, y: load)
            if intervals && i>0 && duration>0 {
                let start = CGPoint(x:(times[i-1]-times[0])/duration,y:load)
                if connected { line.addLine(to:start) } else { line.move(to:start) }
                line.addLine(to:point)
            } else if connected { line.addLine(to:point) } else { line.move(to:point) }
            connected = true
        }
        self.peak = largest
        self.peakFrame = firstPeak
        self.path = line
    }
}

struct TowelForceHistory {
    let times: [Double]
    let loads: [TowelLoadTrace]
    let recordingHash: String
    let intervalLoads: Bool
    let namedFingers: Bool

    init(_ recording: ClothRecording, bytes: Data) {
        intervalLoads = recording.scene.hasPrefix("panda-")
        namedFingers = intervalLoads && recording.frames.allSatisfy { $0.pads.count == 2 }
        recordingHash = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        let stamps = recording.frames.map { Double($0.steps) * recording.dt }
        times = stamps
        loads = TowelFinger.allCases.map { side in
            TowelLoadTrace(recording.frames.map { frame in
                guard frame.pads.indices.contains(side.rawValue) else { return nil }
                let pad = frame.pads[side.rawValue]
                return SIMD3(Double(pad[4]), Double(pad[5]), Double(pad[6]))
            }, times: stamps, intervals: recording.scene.hasPrefix("panda-"))
        }
    }

    func csv(recording: ClothRecording, comparison: TowelTrialComparison?) -> String {
        var columns=["frame","step","time_s"]
        let labels=namedFingers ? ["left","right"] : ["pad1","pad2"]
        let axes=["x_N","y_N","z_N","magnitude_N"]
        for label in labels {
            columns += axes.map { label+"_sim_"+$0 }
            if comparison != nil {
                columns += axes.map { label+"_trial_"+$0 }
                columns += [label+"_force_vector_error_N",label+"_pad_position_error_m"]
            }
        }
        let hasSamplePeaks = comparison?.fingers.contains { $0.samplePeak != nil } == true
        if hasSamplePeaks {
            for label in labels {
                columns.append(label + "_sample_peak_time_s")
                columns += axes.map { label + "_sample_peak_" + $0 }
            }
        }
        var result=columns.joined(separator:",")+"\n"
        func fields(_ v: SIMD3<Double>?) -> [String] {
            guard let v else { return ["","","",""] }
            return [v.x,v.y,v.z,simd_length(v)].map { String($0) }
        }
        for i in times.indices {
            var row=[String(i),String(recording.frames[i].steps),String(times[i])]
            for side in loads.indices {
                let predicted=loads[side].vectors[i]
                row+=fields(predicted)
                if let trial=comparison?.fingers[side] {
                    let measured=trial.force.vectors[i]
                    row+=fields(measured)
                    if let predicted,let measured { row.append(String(simd_distance(predicted,measured))) }
                    else { row.append("") }
                    row.append(String(trial.positionErrors[i]))
                }
            }
            if hasSamplePeaks, let comparison {
                for trial in comparison.fingers {
                    let event = trial.samplePeak.flatMap { $0.frame == i ? $0 : nil }
                    row.append(event.map { String($0.time) } ?? "")
                    row += fields(event?.vector)
                }
            }
            result+=row.joined(separator:",")+"\n"
        }
        return result
    }

    private func lowerBound(_ time: Double) -> Int {
        var lo = 0, hi = times.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if times[mid] < time { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }

    func forceFrame(at time: Double) -> Int {
        // Each Panda load applies to the interval ending at the stored frame.
        if intervalLoads { return min(lowerBound(time), times.count - 1) }
        return nearestFrame(to: time)
    }

    func nearestFrame(to time: Double) -> Int {
        let lo = lowerBound(time)
        guard lo > 0 else { return 0 }
        guard lo < times.count else { return times.count - 1 }
        return time - times[lo-1] <= times[lo] - time ? lo-1 : lo
    }
}

struct TowelTrialMetrics: Decodable {
    let max_pad_position_error_m: Double
    let force_vector_rms_error_N: Double
    let peak_magnitude_error_N: Double
    let impulse_vector_error_Ns: Double
    var values: [Double] { [max_pad_position_error_m,force_vector_rms_error_N,peak_magnitude_error_N,impulse_vector_error_Ns] }
}
struct TowelBenchTiming: Decodable {
    struct Pair: Decodable {
        let pulse: Int
        let edge: String
        let maxAbsSkewUs: Double
    }
    static let pairs = ["trigger_V to left_V", "trigger_V to right_V", "left_V to right_V"]
    let inputSHA256, source: String
    let pulseCount: Int
    let budgetUs, largestSampleGapUs: Double
    let withinBudget: Bool
    let comparisons: [String: Pair]

    var worstSeparation: Double { comparisons.values.map(\.maxAbsSkewUs).max() ?? 0 }
    var valid: Bool {
        ["generated", "measured"].contains(source) && inputSHA256.utf8.count == 64 && inputSHA256.allSatisfy(\.isHexDigit) &&
        Set(comparisons.keys) == Set(Self.pairs) && pulseCount > 0 &&
        budgetUs.isFinite && budgetUs > 0 && largestSampleGapUs.isFinite && largestSampleGapUs > 0 &&
        comparisons.values.allSatisfy { $0.pulse >= 1 && $0.pulse <= pulseCount &&
            ["rising", "falling"].contains($0.edge) && $0.maxAbsSkewUs.isFinite && $0.maxAbsSkewUs >= 0 } &&
        withinBudget == (max(worstSeparation, largestSampleGapUs) <= budgetUs)
    }
    var summary: String {
        String(format: "%@ bench timing %@ %.4g µs budget", source == "generated" ? "Generated" : "Measured",
               withinBudget ? "within" : "outside", budgetUs)
    }
    var detail: String {
        String(format: "Worst edge separation %.4g µs · largest sample gap %.4g µs · %d pulses",
               worstSeparation, largestSampleGapUs, pulseCount)
    }
}

private struct TrialTraceFile: Decodable {
    struct Jaw: Decodable {
        let pad_positions_m: [[Double]]
        let interval_forces_N: [[Double]]
    }
    let format: String, reference_sha256: String, trial_id: String, trial_kind: String
    let traces: [String: Jaw]
    let timing_check: TowelBenchTiming?
    struct SamplePeak: Decodable {
        let time_s: Double, vector_N: [Double], magnitude_N: Double
    }
    struct FingerReport: Decodable {
        let scores: TowelTrialMetrics
        let samplePeak: SamplePeak?

        private enum CodingKeys: String, CodingKey { case measured_sample_peak }
        init(from decoder: Decoder) throws {
            scores = try TowelTrialMetrics(from: decoder)
            let values = try decoder.container(keyedBy: CodingKeys.self)
            samplePeak = try values.decodeIfPresent(SamplePeak.self, forKey: .measured_sample_peak)
        }
    }
    let limits: TowelTrialMetrics, fingers: [String:FingerReport]
}

struct TowelTrialComparison {
    struct SamplePeak {
        let time: Double, vector: SIMD3<Double>, frame: Int
        var magnitude: Double { simd_length(vector) }
    }
    struct Finger {
        let samplePeak: SamplePeak?
        let scores: TowelTrialMetrics
        let force: TowelLoadTrace
        let worstForceFrame: Int, worstPositionFrame: Int
        let forceError: Double, positionError: Double
        let positionErrors: [Double]
    }
    let name: String, source: String
    let limits: TowelTrialMetrics
    let fingers: [Finger]
    let timing: TowelBenchTiming?
    var timingStatus: String { timing?.summary ?? "Bench timing unmeasured" }

    var bilateralStatus: String {
        let outside = TowelFinger.allCases.filter { finger in
            zip(fingers[finger.rawValue].scores.values, limits.values).contains { $0.0 > $0.1 }
        }
        if outside.isEmpty { return "Both fingertips within limits" }
        if outside.count == 1 { return outside[0].name + " fingertip outside limits" }
        return "Both fingertips outside limits"
    }

    init(data: Data, recording: ClothRecording, history: TowelForceHistory) throws {
        func reportError(_ text: String) -> NSError { NSError(domain: "NumiTowelTrial", code: 1,
                                                        userInfo: [NSLocalizedDescriptionKey: text]) }
        let file: TrialTraceFile
        do { file = try JSONDecoder().decode(TrialTraceFile.self, from: data) }
        catch { throw reportError("Choose a fingertip report exported by the trial comparator.") }
        guard file.format == "numi.fingertip-trial.v1", !file.trial_id.isEmpty,
              ["hardware","synthetic_fixture","unspecified"].contains(file.trial_kind) else {
            throw reportError("This fingertip report has an unsupported format or trial source.")
        }
        guard file.reference_sha256 == history.recordingHash else {
            throw reportError("This report belongs to a different recording. Open its original fold and try again.")
        }
        let frames = recording.frames
        guard recording.scene == "panda-fold", frames.count == 1401,
              frames.enumerated().allSatisfy({ $0.element.steps == $0.offset && $0.element.status == 0 && $0.element.pads.count == 2 }) else {
            throw reportError("A comparison requires a complete Panda fold with both recorded fingertips.")
        }
        func vector(_ values: [Double]) throws -> SIMD3<Double> {
            guard values.count == 3, values.allSatisfy(\.isFinite) else { throw reportError("Invalid three-axis trial sample.") }
            return SIMD3(values[0], values[1], values[2])
        }
        guard file.limits.values.allSatisfy({ $0.isFinite && $0>0 }) else { throw reportError("Invalid trial limits.") }
        guard file.timing_check?.valid != false,
              file.trial_kind != "hardware" || file.timing_check?.source != "generated" else { throw reportError("The bench timing result is inconsistent.") }
        timing = file.timing_check
        self.limits = file.limits
        self.name = file.trial_id
        self.source = file.trial_kind == "hardware" ? "Reported hardware trial" :
                      file.trial_kind == "synthetic_fixture" ? "Synthetic fixture" : "Unspecified trial source"
        self.fingers = try TowelFinger.allCases.map { side in
            guard let jaw=file.fingers[side.name.lowercased()],jaw.scores.values.allSatisfy({ $0.isFinite && $0>=0 }),
                  let trace = file.traces[side.name.lowercased()], trace.pad_positions_m.count == frames.count,
                  trace.interval_forces_N.count == frames.count - 1 else {
                throw reportError("The \(side.name.lowercased()) trace does not cover the entire fold.")
            }
            let scores = jaw.scores
            let samplePeak = try jaw.samplePeak.map { raw -> SamplePeak in
                let direction = try vector(raw.vector_N)
                let magnitude = simd_length(direction)
                guard let stop = history.times.last, (0...stop).contains(raw.time_s),
                      magnitude.isFinite, raw.magnitude_N >= 0,
                      abs(raw.magnitude_N - magnitude) <= 1e-12 + 1e-9 * magnitude else {
                    throw reportError("Invalid sample peak for the \(side.name.lowercased()) fingertip.")
                }
                return SamplePeak(time: raw.time_s, vector: direction, frame: history.forceFrame(at: raw.time_s))
            }
            var vectors: [SIMD3<Double>?] = [nil]
            var positionErrors=[Double]()
            var sumSquared=0.0, impulse=SIMD3<Double>.zero, peakSim=0.0
            var maxForce = -1.0, maxPosition = -1.0, forceFrame = 1, posFrame = 0
            for i in frames.indices {
                let p = frames[i].pads[side.rawValue]
                let measured = try vector(trace.pad_positions_m[i])
                let positionError = simd_distance(measured, SIMD3(Double(p[0]),Double(p[1]),Double(p[2])))
                guard positionError.isFinite else { throw reportError("Invalid pad position.") }
                positionErrors.append(positionError)
                if positionError > maxPosition { maxPosition = positionError; posFrame = i }
                if i == 0 { continue }
                let force = try vector(trace.interval_forces_N[i-1])
                let predicted=SIMD3(p[4],p[5],p[6]), delta=predicted-force
                let difference=simd_length(delta)
                peakSim=max(peakSim,simd_length(predicted));sumSquared+=simd_dot(delta,delta)
                impulse += delta*recording.dt
                guard difference.isFinite && simd_length(force).isFinite else { throw reportError("Invalid fingertip force.") }
                if difference > maxForce { maxForce = difference; forceFrame = i }
                vectors.append(force)
            }
            let forceTrace=TowelLoadTrace(vectors,times:history.times,intervals:true)
            let observed=[maxPosition,sqrt(sumSquared/Double(frames.count-1)),abs(peakSim-forceTrace.peak),simd_length(impulse)]
            guard zip(scores.values,observed).allSatisfy({ expected, actual in
                actual.isFinite && abs(expected-actual) <= 1e-12+1e-9*max(abs(expected),abs(actual))
            }) else { throw reportError("The reported errors disagree with the synchronized force or position trace.") }
            return Finger(samplePeak:samplePeak, scores:scores,force:forceTrace, worstForceFrame:forceFrame,
                          worstPositionFrame:posFrame, forceError:maxForce, positionError:maxPosition,positionErrors:positionErrors)
        }
    }
}

struct TowelFingerInspector: View {
    @ObservedObject var session: ClothSession
    let history: TowelForceHistory
    @State private var limitsVisible=false
    @State private var scaleToSamplePeak=false
    var body: some View {
        let side = session.finger.rawValue, predicted = history.loads[side]
        let trial = session.comparison?.fingers[side]
        let curveCeiling = max(predicted.peak, trial?.force.peak ?? 0, 0.001)
        let sampleMagnitude = trial?.samplePeak?.magnitude ?? 0
        let ceiling = scaleToSamplePeak && sampleMagnitude > curveCeiling ? sampleMagnitude * 1.1 : curveCeiling
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Picker(history.namedFingers ? "Fingertip" : "Contact",selection:Binding(get:{session.finger},set:{session.finger=$0;session.focusFinger=true;session.highlight=false})) {
                    ForEach(TowelFinger.allCases) { finger in
                        Text(history.namedFingers ? finger.name : "Pad \(finger.rawValue+1)").tag(finger)
                            .disabled(history.loads[finger.rawValue].peakFrame == nil)
                    }
                }.pickerStyle(.segmented).frame(width:180)
                Button(trial == nil ? "Peak load" : "Simulated peak") { if let index = predicted.peakFrame { session.inspectFinger(at:index) } }
                    .disabled(predicted.peakFrame == nil)
                Spacer()
                Button("Export CSV…") { session.exportForces() }
                if let r = session.recording, r.scene == "panda-fold" {
                    Menu("Measurement") {
                        Button("Prepare measurement folder…") { session.prepareMeasurement() }
                            .disabled(session.preparingMeasurement || r.frames.count != 1401)
                        Button("Compare raw trial…") { session.chooseRawTrial() }
                            .disabled(r.frames.count != 1401)
                        Button("Import comparison…") { session.openComparison() }
                        if let folder = session.rawTrialFolder {
                            Button("Show results in Finder") {
                                NSWorkspace.shared.activateFileViewerSelecting([folder])
                            }
                        }
                    }.disabled(session.running || session.preparingMeasurement)
                }
            }
            if let report = session.comparison, let trial {
                HStack {
                    Text(report.source + " · " + report.name).lineLimit(1).truncationMode(.middle)
                    Button(report.bilateralStatus) { limitsVisible=true }
                        .popover(isPresented:$limitsVisible) {
                            Grid(alignment:.leading,horizontalSpacing:18,verticalSpacing:7) {
                                GridRow { Text("Error");Text("Left");Text("Right");Text("Limit") }.bold()
                                ForEach(0..<4) { i in
                                    let factor=i==0 ? 1000.0:1.0
                                    let unit=["mm","N","N","N·s"][i]
                                    GridRow {
                                        Text(["Pad position","Force vector RMS","Interval peak force","Net impulse"][i])
                                        ForEach(TowelFinger.allCases) { finger in
                                            let value=report.fingers[finger.rawValue].scores.values[i]
                                            let exceeds=value > report.limits.values[i]
                                            Text(String(format:"%.4g %@",value*factor,unit) + (exceeds ? " ↑" : ""))
                                                .accessibilityLabel(finger.name + String(format:" %.4g %@",value*factor,unit) + (exceeds ? ", outside limit" : ", within limit"))
                                        }
                                        Text(String(format:"%.4g %@",report.limits.values[i]*factor,unit))
                                    }
                                }
                            }.monospacedDigit().padding()
                        }
                    Spacer()
                    Button(String(format:"Largest force error · %.3f N",trial.forceError)) {
                        session.inspectFinger(at:trial.worstForceFrame)
                    }
                    Button(String(format:"Largest pad error · %.2f mm",trial.positionError*1000)) {
                        session.inspectFinger(at:trial.worstPositionFrame)
                    }
                }.font(.caption)
                HStack {
                    Text(report.timingStatus).fontWeight(.medium)
                    if let timing = report.timing {
                        Text(timing.detail)
                    }
                }.font(.caption).textSelection(.enabled)
            }
            if let event = trial?.samplePeak, let trial {
                HStack(spacing: 10) {
                    Button {
                        session.inspectFinger(at: event.frame)
                    } label: {
                        Label {
                            Text(String(format: "Sample peak %.3f N at %.5f s", event.magnitude, event.time))
                        } icon: {
                            Image(systemName: "diamond.fill").foregroundStyle(.purple)
                        }
                    }
                    .help("Show the frame containing this sensor sample. " + reading(event.vector))
                    if let interval = trial.force.peakFrame {
                        Button(String(format: "Interval peak %.3f N", trial.force.peak)) {
                            session.inspectFinger(at: interval)
                        }
                    }
                    if sampleMagnitude > curveCeiling {
                        Spacer()
                        Toggle("Include sample peak in scale", isOn: $scaleToSamplePeak)
                            .toggleStyle(.checkbox)
                    }
                }.font(.caption).monospacedDigit()
            }
            GeometryReader { geo in
                Canvas { ctx, size in
                    let transform = CGAffineTransform(a:size.width,b:0,c:0,d:-size.height/ceiling,tx:0,ty:size.height)
                    ctx.stroke(predicted.path.applying(transform), with:.color(.teal),lineWidth:2)
                    if let trial {
                        ctx.stroke(trial.force.path.applying(transform), with:.color(.orange),
                                   style:StrokeStyle(lineWidth:1.8,dash:[5,3]))
                    }
                    let duration = history.times.last! - history.times[0]
                    let x = duration > 0 ? (history.times[session.frame]-history.times[0])/duration*size.width : 0
                    var cursor=Path(); cursor.move(to:CGPoint(x:x,y:0)); cursor.addLine(to:CGPoint(x:x,y:size.height))
                    ctx.stroke(cursor,with:.color(.primary.opacity(0.8)),lineWidth:1)
                    if let peak = trial?.samplePeak, duration > 0 {
                        let x = (peak.time - history.times[0]) / duration * size.width
                        let y = (1 - peak.magnitude / ceiling) * size.height
                        var marker = Path()
                        if peak.magnitude > ceiling {
                            marker.move(to: CGPoint(x: x, y: 0))
                            marker.addLine(to: CGPoint(x: x + 5, y: 7))
                            marker.addLine(to: CGPoint(x: x - 5, y: 7))
                        } else {
                            marker.move(to: CGPoint(x: x, y: y - 4))
                            marker.addLine(to: CGPoint(x: x + 4, y: y))
                            marker.addLine(to: CGPoint(x: x, y: y + 4))
                            marker.addLine(to: CGPoint(x: x - 4, y: y))
                        }
                        marker.closeSubpath()
                        ctx.fill(marker, with: .color(.purple))
                    }
                }
                .background(Color.secondary.opacity(0.09)).contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance:0).onChanged { value in
                    let ratio = min(1,max(0,value.location.x/max(1,geo.size.width)))
                    session.inspectFinger(at:history.forceFrame(at:history.times[0] + ratio*(history.times.last!-history.times[0])))
                })
            }.frame(height:52)
            .accessibilityLabel("\(session.finger.name) fingertip load over time")
            .accessibilityValue(String(format:"%.3f seconds",history.times[session.frame]))
            .accessibilityAdjustableAction { direction in
                switch direction {
                case .increment: session.inspectFinger(at:min(history.times.count-1, session.frame+1))
                case .decrement: session.inspectFinger(at:max(0, session.frame-1))
                @unknown default: break
                }
            }
            HStack {
                Text(String(format:"%.2f s",history.times[0]))
                Spacer();Text(String(format:"Frame %d · %.3f s",session.frame,history.times[session.frame]));Spacer()
                Text(String(format:"%.2f s",history.times.last!))
            }.font(.caption2).foregroundStyle(.secondary).monospacedDigit()
            HStack {
                Image(systemName:"line.diagonal").foregroundStyle(.teal).accessibilityHidden(true)
                Text("Simulated")
                Text(reading(predicted.vectors[session.frame]))
                if let trial {
                    Text("┄").foregroundStyle(.orange).accessibilityHidden(true)
                    Text("Trial interval mean")
                    Text(reading(trial.force.vectors[session.frame]))
                }
                Spacer()
                Text(String(format:"0–%.3f N",ceiling)).foregroundStyle(.secondary)
            }.font(.caption).monospacedDigit().help("Force magnitude in newtons, followed by signed world X, Y and Z components.")
        }
    }
    private func reading(_ value: SIMD3<Double>?) -> String {
        guard let v=value else {return "—"}
        return String(format:"%.3f N  (%.3f, %.3f, %.3f)",simd_length(v),v.x,v.y,v.z)
    }
}

enum PandaMeasurementKit {
    private struct Reference: Decodable {
        struct Frame: Decodable {
            let steps: Int, status: Int
            let q: [Double], action: [Float], pads: [[Double]]
        }
        let format: String, scene: String, controlSubsteps: Int, dt: Double
        let frames: [Frame]
    }

    static func compare(fold: URL, plan: URL, resources: URL, destination: URL) throws -> Data {
        let helper = resources.appendingPathComponent("NeuralCloth/Measurement/finish_daq_fold.py")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.currentDirectoryURL = helper.deletingLastPathComponent()
        process.arguments = ["-E", "-s", "-B", helper.path, fold.path, plan.path, destination.path]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = output
        let completion = try NumiChildProcess(launching: process)
        let message = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        completion.wait()
        guard process.terminationReason == .exit, [0, 2].contains(process.terminationStatus),
              let receipt = try? JSONDecoder().decode(TrialReceipt.self, from: Data(message.utf8)),
              receipt.within_limits == (process.terminationStatus == 0) else {
            throw NetworkError(message.isEmpty ? "The raw trial could not be compared." : String(message.suffix(1000)))
        }
        return try Data(contentsOf: destination.appendingPathComponent("Fingertip comparison.json"))
    }

    private struct TrialReceipt: Decodable { let within_limits: Bool }

    @discardableResult
    static func write(recording: Data, resources: URL, to destination: URL) throws -> String {
        let files = FileManager.default
        let reference = try JSONDecoder().decode(Reference.self, from: recording)
        guard ["numi.cloth.v1", "numi.cloth.v2"].contains(reference.format), reference.scene == "panda-fold",
              reference.controlSubsteps == 4, abs(reference.dt - 0.005) < 1e-8,
              reference.frames.count == 1401 else { throw CocoaError(.fileReadCorruptFile) }
        var controls = Data()
        var motion = "t_s,q1,q2,q3,q4,q5,q6,q7,q8,q9,left_x_m,left_y_m,left_z_m,right_x_m,right_y_m,right_z_m\n"
        var action = [Float]()
        let ratedSpeed = 0.05 // Franka Hand product manual, travel speed per finger in m/s.
        var peakSpeed = [0.0, 0.0], overLimit = [0, 0]
        for (index, frame) in reference.frames.enumerated() {
            guard frame.steps == index, frame.status == 0, frame.q.count == 9, frame.q.allSatisfy(\.isFinite),
                  frame.pads.count == 2, frame.pads.allSatisfy({ $0.count == 7 && $0[3] > 0 && $0.allSatisfy(\.isFinite) })
            else { throw CocoaError(.fileReadCorruptFile) }
            if index > 0 {
                for side in 0..<2 {
                    let speed = abs(frame.q[7 + side] - reference.frames[index - 1].q[7 + side]) / reference.dt
                    peakSpeed[side] = max(peakSpeed[side], speed)
                    if speed > ratedSpeed { overLimit[side] += 1 }
                }
                if (index - 1).isMultiple(of: reference.controlSubsteps) {
                    action = frame.action
                    guard action.count == 9, action.allSatisfy(\.isFinite) else { throw CocoaError(.fileReadCorruptFile) }
                    for value in action {
                        var bits = value.bitPattern.littleEndian
                        withUnsafeBytes(of: &bits) { controls.append(contentsOf: $0) }
                    }
                } else if frame.action != action { throw CocoaError(.fileReadCorruptFile) }
            }
            let values = [Double(index) * reference.dt] + frame.q + frame.pads.flatMap { $0.prefix(3) }
            motion += values.map { String($0) }.joined(separator: ",") + "\n"
        }
        func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format:"%02x", $0) }.joined() }
        let manifest: [String:Any] = [
            "recording_sha256":hash(recording), "normalized_controls_sha256":hash(controls), "control_count":350,
            "substeps":4, "duration_s":1400 * reference.dt, "reference_motion":"Numi simulation",
            "specimen_width_m":0.4, "specimen_length_m":0.4, "initial_upright_hem_m":0.08,
            "pad_radius_m":reference.frames[0].pads[0][3],
            "stock_hand_travel": [
                "rated_per_finger_m_s":ratedSpeed,
                "left":["peak_m_s":peakSpeed[0], "intervals_above_rating":overLimit[0]],
                "right":["peak_m_s":peakSpeed[1], "intervals_above_rating":overLimit[1]],
                "within_travel_speed":overLimit == [0, 0]
            ] as [String:Any]
        ]
        let staging = destination.deletingLastPathComponent().appendingPathComponent(".numi-trial-" + UUID().uuidString)
        defer { try? files.removeItem(at: staging) }
        try files.copyItem(at: resources.appendingPathComponent("NeuralCloth/Measurement"), to: staging)
        let planURL = staging.appendingPathComponent("fold-trial.template.json")
        guard var plan = try JSONSerialization.jsonObject(with: Data(contentsOf: planURL)) as? [String:Any] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        plan["reference_recording_sha256"] = manifest["recording_sha256"]
        try JSONSerialization.data(withJSONObject: plan, options: [.sortedKeys, .prettyPrinted]).write(to: planURL)
        try recording.write(to: staging.appendingPathComponent("fold.numicloth"))
        let folder = staging.appendingPathComponent("reference")
        try files.createDirectory(at: folder, withIntermediateDirectories: false)
        try controls.write(to: folder.appendingPathComponent("reference-actions.f32"))
        try motion.write(to: folder.appendingPathComponent("reference-motion.csv"), atomically: false, encoding: .utf8)
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys,.prettyPrinted])
            .write(to: folder.appendingPathComponent("reference.json"))
        try files.moveItem(at: staging, to: destination)
        let verdict = overLimit == [0, 0] ? "within the stock hand’s travel speed" : "above the stock hand’s travel speed"
        return String(format:"Simulated finger peaks %.1f mm/s left and %.1f mm/s right, %@.",
                      peakSpeed[0] * 1000, peakSpeed[1] * 1000, verdict)
    }
}

// Exercise the same import, selection and timeline paths used by the workbench.
@MainActor func checkTowelForces(_ recordingURL:URL,_ reportURL:URL,_ image:URL) throws {
    let session = ClothSession(Bundle.main.resourceURL ?? recordingURL.deletingLastPathComponent())
    let loaded = try ClothSession.Loaded(Data(contentsOf:recordingURL))
    session.install(loaded)
    try session.importComparison(Data(contentsOf:reportURL))
    guard let report=session.comparison else { throw CocoaError(.fileReadCorruptFile) }
    var rows=[String:[String:Any]]()
    for side in TowelFinger.allCases {
        session.finger=side
        let index=side.rawValue, trace=report.fingers[index]
        guard let peak=loaded.history.loads[index].peakFrame else { throw CocoaError(.fileReadCorruptFile) }
        session.inspectFinger(at:peak)
        let peakTime=loaded.history.times[session.frame]
        guard loaded.history.nearestFrame(to:peakTime)==session.frame else { throw CocoaError(.fileReadCorruptFile) }
        session.inspectFinger(at:trace.worstPositionFrame)
        let positionFrame=session.frame
        session.inspectFinger(at:trace.worstForceFrame)
        rows[side.name]=["peakFrame":peak,"peakTimeS":peakTime,"peakForceN":loaded.history.loads[index].peak,
                         "worstForceFrame":session.frame,"worstPositionFrame":positionFrame,
                         "vectorErrorN":trace.forceError,"positionErrorM":trace.positionError]
        if let event = trace.samplePeak {
            session.inspectFinger(at: event.frame)
            rows[side.name]?["samplePeak"] = ["time_s":event.time, "frame":session.frame,
                                               "vector_N":[event.vector.x,event.vector.y,event.vector.z],
                                               "magnitude_N":event.magnitude]
            rows[side.name]?["intervalPeakN"] = trace.force.peak
        }
    }
    let view=TowelFingerInspector(session:session,history:loaded.history)
        .padding(16).frame(width:900).background(Color(nsColor:.windowBackgroundColor))
    let host=NSHostingView(rootView:view)
    let size=host.fittingSize
    let window=NSWindow(contentRect:NSRect(origin:.zero,size:size),styleMask:[.borderless],backing:.buffered,defer:false)
    window.contentView=host
    host.frame=NSRect(origin:.zero,size:size);host.layoutSubtreeIfNeeded();window.display()
    guard let rep=host.bitmapImageRepForCachingDisplay(in:host.bounds) else { throw CocoaError(.fileWriteUnknown) }
    host.cacheDisplay(in:host.bounds,to:rep)
    guard let png=rep.representation(using:.png,properties:[:]) else { throw CocoaError(.fileWriteUnknown) }
    try png.write(to:image,options:.atomic)
    let csv = loaded.history.csv(recording:loaded.recording, comparison:report)
    let lines = csv.split(separator:"\n")
    guard lines.count == loaded.recording.frames.count + 1,
          let header = lines.first else { throw CocoaError(.fileWriteUnknown) }
    let columnCount = header.split(separator:",").count
    guard lines.dropFirst().allSatisfy({ $0.split(separator:",", omittingEmptySubsequences:false).count == columnCount }) else {
        throw CocoaError(.fileWriteUnknown)
    }
    try csv.write(to:image.deletingPathExtension().appendingPathExtension("csv"), atomically:true, encoding:.utf8)
    session.install(loaded)
    guard session.comparison == nil && !session.focusFinger && session.frame==0 else { throw CocoaError(.fileReadCorruptFile) }
    let output:[String:Any]=["trial":report.name,"source":report.source,"bilateralStatus":report.bilateralStatus,"benchTiming":report.timingStatus,"frames":loaded.recording.frames.count,
                              "fingers":rows,"clearedOnNewRecording":true]
    print(String(decoding:try JSONSerialization.data(withJSONObject:output),as:UTF8.self))
}
