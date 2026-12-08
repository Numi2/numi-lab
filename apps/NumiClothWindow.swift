import AppKit
import MetalRoboC
import ImageIO
import SceneKit
import SwiftUI
import UniformTypeIdentifiers

extension UTType {
    static let numiCloth = UTType(exportedAs: "com.numilab.cloth-recording", conformingTo: .json)
}

@MainActor
final class ClothSession: ObservableObject {
    @Published private(set) var liveFrame: ClothRecording?
    @Published var recording: ClothRecording?
    @Published var frame=0
    @Published var running=false
    @Published var playing=false
    @Published var highlight=false
    @Published var finger = TowelFinger.left
    @Published private(set) var comparison: TowelTrialComparison?
    @Published private(set) var rawTrialFolder: URL?
    @Published var focusFinger = false
    private(set) var history: TowelForceHistory?
    @Published private(set) var preparingMeasurement = false
    @Published var mode="Panda fold trial" {
        didSet {
            if mode != oldValue, recipe != nil {
                recipe = nil
                substeps = 4; frictionLaw = .fixedDistance
                pandaMeshSide = 11
                stiffness = 1
                friction = 0.7
            }
        }
    }
    private var completedRecipe: ClothRunRecipe?
    @Published private(set) var recipe: ClothRunRecipe?
    static let inspectionMode = "Saved recording"
    func usePreset() {
        recipe = nil
        substeps = 4; frictionLaw = .fixedDistance
        pandaMeshSide = 11
        stiffness = 1
        friction = 0.7
        if mode == Self.inspectionMode { mode = "Panda fold trial" }
        message = "Ready to run the " + mode + " preset."
    }
    @Published var substeps = 4
    @Published var frictionLaw = TowelFrictionLaw.fixedDistance
    @Published private(set) var stepComparison: TowelStepComparison?
    private var stepWork: Task<TowelStepComparison, Error>?
    var stepChoices: [Int] { Array(Set([1, 2, 4, 8, 12, 16, 24, 32, substeps])).sorted() }

    @Published var pandaMeshSide=11
    static let pandaMeshSides = [11, 21, 31, 48]
    var meshMenuSizes: [Int] {
        Self.pandaMeshSides.contains(pandaMeshSide) ? Self.pandaMeshSides : (Self.pandaMeshSides + [pandaMeshSide]).sorted()
    }
    @Published var stiffness=1.0
    @Published var friction=0.7
    @Published var message="Choose a scene, then run the simulation."
    let modes=["Pinned towel","Two-layer drape","Fingertip pressure","Panda fold trial","Panda with open fingers"]
    private var data: Data?
    let resources: URL
    private var documentDirectory: URL?

    private func makeWorkingDirectory() throws -> URL {
        let files = FileManager.default
        var parents: [URL] = []
        if let path = ProcessInfo.processInfo.environment["TMPDIR"], path.hasPrefix("/") {
            parents.append(URL(fileURLWithPath: path, isDirectory: true))
        }
        parents.append(files.temporaryDirectory)
        if let documentDirectory { parents.append(documentDirectory) }

        var tried = Set<URL>()
        var lastError: Error = CocoaError(.fileWriteUnknown)
        for parent in parents.map(\.standardizedFileURL) where tried.insert(parent).inserted {
            let work = parent.appendingPathComponent(".numi-cloth-" + UUID().uuidString, isDirectory: true)
            do {
                try files.createDirectory(at: work, withIntermediateDirectories: false,
                                          attributes: [.posixPermissions: 0o700])
                return work
            } catch { lastError = error }
        }
        throw lastError
    }

    private var process: Process?
    private var previewTask: Task<Void, Never>?
    private var playback: Timer?
    private var operation = UUID()
    init(_ resources: URL){ self.resources=resources }
    struct Loaded {
        let recording: ClothRecording
        let history: TowelForceHistory
        let data: Data
        let recipe: ClothRunRecipe?
        init(_ bytes: Data) throws {
            recording = try ClothRecording.read(bytes)
            history = TowelForceHistory(recording, bytes: bytes)
            recipe = ClothRunRecipe(recording)
            data = bytes
        }
        static func refined(_ bytes: Data, baseline: ClothRecording?, source: Data?, resources: URL,
                            work: URL, status: Int32) throws -> (Loaded, TowelStepComparison?) {
            let loaded = try Loaded(bytes)
            guard let baseline else { return (loaded, nil) }
            guard status == 0 else {
                let count = loaded.recording.frames.last?.steps ?? 0
                throw NSError(domain: "NumiTowelComparison", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "Refinement stopped after \(count) accepted steps. The previous recording is still open."
                ])
            }
            var reference = baseline
            if baseline.parameters?.runtimeIdentity != loaded.recording.parameters?.runtimeIdentity {
                // A cross-build comparison needs a fresh baseline verified against every saved state.
                guard let source else { throw CocoaError(.fileReadUnknown) }
                let input = work.appendingPathComponent("prior.numicloth")
                let output = work.appendingPathComponent("verified.numicloth")
                try source.write(to: input)
                let replay = Process()
                replay.executableURL = resources.deletingLastPathComponent().appendingPathComponent("Helpers/numi-panda-cloth")
                replay.arguments = [resources.path, resources.appendingPathComponent("Examples/Panda Tabletop.numiproject").path,
                                    "--replay", input.path, output.path]
                replay.standardOutput = FileHandle.nullDevice
                try NumiChildProcess.run(replay)
                guard replay.terminationStatus == 0 else {
                    throw NSError(domain: "NumiTowelComparison", code: 2, userInfo: [
                        NSLocalizedDescriptionKey: "This build could not reproduce the saved baseline. Its recording is still open."
                    ])
                }
                reference = try TowelStepComparison.read(output)
                guard reference.frames == baseline.frames else { throw CocoaError(.fileReadCorruptFile) }
            }
            return (loaded, try TowelStepComparison.compare(loaded.recording, reference))
        }
    }
    func install(_ loaded: Loaded) {
        pause()
        frame = 0; highlight = false; focusFinger = false; comparison = nil; finger = .left
        stepComparison = nil; completedRecipe = loaded.recipe
        history = loaded.history; data = loaded.data; recording = loaded.recording; rawTrialFolder = nil
    }
    func importComparison(_ bytes: Data) throws {
        guard let recording, let history else { throw CocoaError(.fileReadUnknown) }
        let result = try TowelTrialComparison(data: bytes, recording: recording, history: history)
        pause(); rawTrialFolder = nil; comparison = result; focusFinger = true; highlight = false
    }
    func prepareMeasurement() {
        guard let data, !preparingMeasurement else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = "Prepare measurement folder"
        panel.message = "Choose where to save the fold, reference motion and acquisition tools."
        guard panel.runModal() == .OK, let parent = panel.url else { return }
        let token = operation, resources = self.resources
        preparingMeasurement = true
        Task {
            defer { preparingMeasurement = false }
            do {
                let (folder, travel) = try await Task.detached {
                    var folder = parent.appendingPathComponent("Panda fingertip measurement")
                    var suffix = 2
                    while FileManager.default.fileExists(atPath: folder.path) {
                        folder = parent.appendingPathComponent("Panda fingertip measurement " + String(suffix))
                        suffix += 1
                    }
                    let travel = try PandaMeasurementKit.write(recording: data, resources: resources, to: folder)
                    return (folder, travel)
                }.value
                NSWorkspace.shared.activateFileViewerSelecting([folder])
                if operation == token { message = "Prepared " + folder.lastPathComponent + ". " + travel }
            } catch { if operation == token { message = error.localizedDescription } }
        }
    }
    func chooseRawTrial() {
        guard let data, !running, !preparingMeasurement else { return }
        let source = NSOpenPanel()
        source.allowedContentTypes = [.json]
        source.title = "Open the completed fingertip trial plan"
        guard source.runModal() == .OK, let plan = source.url else { return }
        let output = NSOpenPanel()
        output.canChooseDirectories = true
        output.canChooseFiles = false
        output.canCreateDirectories = true
        output.directoryURL = plan.deletingLastPathComponent()
        output.message = "A new folder will hold both force traces, the calibration checks and the comparison report."
        output.prompt = "Save results here"
        guard output.runModal() == .OK, let parent = output.url else { return }
        let work: URL
        do { work = try makeWorkingDirectory() } catch { message = error.localizedDescription; return }
        let token = operation, resources = self.resources
        preparingMeasurement = true
        message = "Checking the mounted sensors, empty runs and loaded fold…"
        Task {
            defer { preparingMeasurement = false }
            do {
                let (folder, bytes) = try await Task.detached(priority: .userInitiated) {
                    defer { try? FileManager.default.removeItem(at: work) }
                    let fold = work.appendingPathComponent("fold.numicloth")
                    try data.write(to: fold)
                    var name = "Fingertip comparison", index = 1
                    while FileManager.default.fileExists(atPath: parent.appendingPathComponent(name).path) {
                        index += 1
                        name = "Fingertip comparison " + String(index)
                    }
                    let folder = parent.appendingPathComponent(name)
                    return (folder, try PandaMeasurementKit.compare(fold: fold, plan: plan,
                                                                   resources: resources, destination: folder))
                }.value
                guard operation == token else { return }
                try importComparison(bytes)
                rawTrialFolder = folder
                if let comparison {
                    message = "Saved " + folder.lastPathComponent + " · " + comparison.bilateralStatus + " · " + comparison.timingStatus
                }
            } catch { if operation == token { message = error.localizedDescription } }
        }
    }

    func openComparison() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.title = "Open a fingertip comparison report"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            guard let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize, size <= 8*1024*1024 else {
                throw CocoaError(.fileReadTooLarge)
            }
            try importComparison(Data(contentsOf:url))
            message = "Opened " + url.lastPathComponent
        } catch { message = error.localizedDescription }
    }
    func exportForces() {
        guard let history,let recording else { return }
        let panel=NSSavePanel()
        panel.allowedContentTypes=[.commaSeparatedText]
        panel.nameFieldStringValue=recording.scene+"-forces.csv"
        guard panel.runModal() == .OK,let destination=panel.url else { return }
        do {
            try history.csv(recording:recording,comparison:comparison).write(to:destination,atomically:true,encoding:.utf8)
            message="Exported "+destination.lastPathComponent
        } catch { message=error.localizedDescription }
    }
    func inspectFinger(at index: Int) {
        guard recording?.frames.indices.contains(index) == true else { return }
        pause(); frame = index; highlight = false; focusFinger = true
    }
    func pause(){playback?.invalidate();playback=nil;playing=false}
    func step(){guard let r=recording else{return};frame=min(frame+1,r.frames.count-1)}
    func play(){
        guard let r=recording,let history,r.frames.count>1 else{return}
        if playing {pause();return}
        if frame>=r.frames.count-1{frame=0}
        let start=ProcessInfo.processInfo.systemUptime, firstTime=history.times[frame];playing=true
        playback=Timer.scheduledTimer(withTimeInterval:1.0/60,repeats:true){[weak self] _ in
            Task { @MainActor in guard let self,self.playing else{return}
                let time=firstTime + (ProcessInfo.processInfo.systemUptime-start)
                self.frame=time >= history.times.last! ? r.frames.count-1 : history.nearestFrame(to:time)
                if self.frame==r.frames.count-1{self.pause()}
            }
        }
    }
    func selectStepComparison() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.numiCloth, .json]
        panel.prompt = "Compare"
        panel.message = "Choose the same Panda motion saved with a different number of physics steps."
        if panel.runModal() == .OK, let url = panel.url { compareSteps(with: url) }
    }

    func compareSteps(with url: URL) {
        guard !running, let recording else { return }
        pause(); running = true; stepComparison = nil
        message = "Comparing positions and both fingertip forces…"
        let token = UUID(); operation = token
        let work = Task.detached { try TowelStepComparison.compare(recording, TowelStepComparison.read(url)) }
        stepWork = work
        Task {
            defer { if operation == token { running = false; stepWork = nil } }
            do {
                let result = try await work.value
                guard operation == token else { return }
                stepComparison = result
                message = "Compared all " + String(result.controls) + " control intervals."
            } catch { if operation == token { message = error.localizedDescription } }
        }
    }

    func inspectDifference(_ peak: TowelStepComparison.Maximum, finger side: TowelFinger? = nil) {
        guard let result = stepComparison else { return }
        pause(); highlight = false; focusFinger = side != nil
        if let side { finger = side }
        frame = peak.control * result.firstSubsteps
    }

    func inspectWorst(){
        guard let frames=recording?.frames,let worst=frames.indices.max(by:{frames[$0].worstForceResidualN<frames[$1].worstForceResidualN}) else{return}
        pause();frame=worst;highlight=true;focusFinger=false
    }
    func verifyReplay(){
        guard !running,let data,recording?.scene.hasPrefix("panda-")==true else{return}
        pause()
        let token=UUID();operation=token
        let work: URL
        do { work = try makeWorkingDirectory() }
        catch { message = error.localizedDescription; return }
        let input=work.appendingPathComponent("original.json"),output=work.appendingPathComponent("replay.json")
        let process=Process()
        do {
            try data.write(to:input,options:.atomic)
            process.executableURL=resources.deletingLastPathComponent().appendingPathComponent("Helpers/numi-panda-cloth")
            process.arguments=[resources.path,resources.appendingPathComponent("Examples/Panda Tabletop.numiproject").path,
                               "--replay",input.path,output.path]
            let log=work.appendingPathComponent("verification.log")
            FileManager.default.createFile(atPath:log.path,contents:nil)
            let file=try FileHandle(forWritingTo:log);process.standardOutput=file;process.standardError=file
            process.terminationHandler={ [weak self] task in
                try? file.close()
                let detail=(try? String(contentsOf:log,encoding:.utf8)) ?? ""
                let last=detail.split(separator:"\n").last.map(String.init) ?? ""
                let summary=(try? JSONSerialization.jsonObject(with:Data(last.utf8))) as? [String:Any]
                let worst=summary?["worstFrameRmsM"] as? Double,impulse=summary?["impulseRelativeDifference"] as? Double
                try? FileManager.default.removeItem(at:work)
                Task { @MainActor in guard let self,self.operation == token else{return}
                    self.running=false;self.process=nil
                    if let worst,let impulse {
                        let status=task.terminationStatus==0 ? "Replay verified":"Replay outside tolerance"
                        let left=summary?["leftPeakVectorErrorN"] as? Double, right=summary?["rightPeakVectorErrorN"] as? Double
                        var text=String(format:"%@ · worst frame %.4f mm RMS · finger impulse error %.3f%%",status,worst*1000,impulse*100)
                        if let left,let right { text += String(format:" · peak vector error L %.5f N, R %.5f N",left,right) }
                        if let angle=summary?["peakArmJointErrorRad"] as? Double,
                           let travel=summary?["peakFingerTravelErrorM"] as? Double,
                           let pad=summary?["peakPadCenterErrorM"] as? Double {
                            text += String(format:" · arm %.3f° · finger travel %.3f mm · pad %.3f mm",
                                           angle*180/Double.pi,travel*1000,pad*1000)
                            if let radius=summary?["peakPadRadiusErrorM"] as? Double, radius > 0 {
                                text += String(format:" · pad radius %.4f mm",radius*1000)
                            }
                            if summary?["trackingWithinLimits"] as? Bool == false,
                               let index=summary?["worstTrackingFrame"] as? Int,
                               let channel=summary?["worstTrackingChannel"] as? String,
                               self.recording?.frames.indices.contains(index) == true {
                                self.pause(); self.frame=index
                                text += " · " + channel + ", frame " + String(index)
                            }
                        }
                        self.message=text
                    }else{self.message=last.isEmpty ? "Replay stopped before verification.":String(last.prefix(350))}
                }
            }
            self.process=process;running=true;message="Re-running the recorded controls…";try process.run()
        } catch {running=false;self.process=nil;message=error.localizedDescription;try? FileManager.default.removeItem(at:work)}
    }
    func open(){
        let panel=NSOpenPanel();panel.allowedContentTypes=[.numiCloth,.json]
        guard panel.runModal() == .OK,let url=panel.url else{return}
        openRecording(url)
    }
    func openRecording(_ url: URL, didOpen: (() -> Void)? = nil){
        if running { stop() }
        let token=UUID();operation=token
        pause();running=true;message="Opening recording…"
        Task {
            defer { if operation == token { running=false } }
            do {
                let decoded = try await Task.detached {
                    guard let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize,
                          size<=256*1024*1024 else { throw CocoaError(.fileReadTooLarge) }
                    return try Loaded(Data(contentsOf:url))
                }.value
                guard operation == token else { return }
                documentDirectory = url.deletingLastPathComponent()
                install(decoded)
                if let saved = decoded.recipe {
                    restore(saved)
                    message = "Opened " + url.lastPathComponent + " · restored the recorded run settings."
                } else {
                    mode = Self.inspectionMode
                    recipe = nil
                    pandaMeshSide = 11
                    stiffness = 1
                    friction = 0.7
                    message = "Opened " + url.lastPathComponent + " for inspection. Choose a scene to start a new experiment."
                }
                didOpen?()
            } catch { if operation == token { message=error.localizedDescription } }
        }
    }
    func save(){
        guard let data else{return};let panel=NSSavePanel();panel.allowedContentTypes=[.numiCloth,.json];panel.nameFieldStringValue="Towel recording.numicloth"
        if panel.runModal() == .OK,let url=panel.url{do{try data.write(to:url,options:.atomic);documentDirectory = url.deletingLastPathComponent();if url.pathExtension.lowercased()=="numicloth" { NumiRecentDocuments.remember(url) };message="Saved "+url.lastPathComponent}
            catch{message=error.localizedDescription}}
    }
    private func followRecording(_ file: FileHandle, token: UUID) {
        previewTask = Task.detached(priority: .userInitiated) { [weak self] in
            let source = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: file.fileDescriptor, eventMask: .write, queue: .global(qos: .userInitiated))
            let (changes, events) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
            source.setEventHandler { events.yield(()) }
            source.setCancelHandler { try? file.close() }
            // An early write may predate registration. Read once as soon as the watch is installed.
            source.setRegistrationHandler { events.yield(()) }
            source.activate()
            defer { source.cancel(); events.finish() }
            var reader = ClothPreviewReader()
            do {
                for await _ in changes {
                    var latest: ClothRecording?
                    // Bound each pass so a fast writer cannot postpone display indefinitely.
                    for chunk in 0..<4 where !Task.isCancelled {
                        guard let bytes = try file.read(upToCount: 512 * 1024), !bytes.isEmpty else { break }
                        if let frame = try reader.consume(bytes) { latest = frame }
                        if chunk == 3 { events.yield(()) }
                    }
                    guard !Task.isCancelled else { return }
                    if let latest {
                        await self?.showPreview(latest, token: token)
                        // Publish at most one scene update per display frame and coalesce later writes.
                        try await Task.sleep(nanoseconds: 16_666_667)
                    }
                }
            } catch { return }
        }
    }
    private func showPreview(_ snapshot: ClothRecording, token: UUID) {
        guard operation == token, running, process != nil else { return }
        liveFrame = snapshot
    }
    private func finishPreview() {
        previewTask?.cancel()
        previewTask = nil
        liveFrame = nil
    }
    private func restore(_ saved: ClothRunRecipe) {
        mode = saved.name
        recipe = saved
        pandaMeshSide = saved.commands == nil ? 11 : saved.side
        substeps = saved.parameters.controlSubsteps
        frictionLaw = saved.parameters.frictionLaw ?? .fixedDistance
        stiffness = saved.stiffness
        friction = saved.parameters.friction
    }

    var finerStepCount: Int? {
        guard let saved = completedRecipe, saved.commands != nil else { return nil }
        let current = saved.parameters.controlSubsteps
        guard current > 0, current < 32 else { return nil }
        return min(2 * current, 32)
    }

    func refineSteps() {
        guard !running, let baseline = recording, let steps = finerStepCount,
              let saved = completedRecipe else { return }
        if let data, Double(data.count) * Double(steps) / Double(saved.parameters.controlSubsteps) > 256 * 1024 * 1024 {
            message = "The finer recording is estimated to exceed 256 MB. Choose a smaller mesh or a smaller step-count increase."
            return
        }
        restore(saved)
        substeps = steps
        run(comparingWith: baseline)
    }

    func run(comparingWith baseline: ClothRecording? = nil){
        guard !running, mode != Self.inspectionMode else{return};pause();running=true;message="Simulating…"
        let token=UUID();operation=token
        let work: URL
        do { work = try makeWorkingDirectory() }
        catch { running = false; message = error.localizedDescription; return }
        let panda=mode.hasPrefix("Panda"),name=mode
        let source = baseline == nil ? nil : data
        let runResources = resources
        let output=work.appendingPathComponent("recording.json"),log=work.appendingPathComponent("run.log")
        let p=Process();let helpers=resources.deletingLastPathComponent().appendingPathComponent("Helpers")
        do {
            if let recipe {
                try recipe.configure(p, resources: resources, work: work, output: output,
                                     mesh: pandaMeshSide, stiffness: stiffness, friction: friction)
            } else {
                p.executableURL=helpers.appendingPathComponent(panda ? "numi-panda-cloth":"numi-cloth")
                let physics=resources.appendingPathComponent("NeuralCloth")
                if panda {p.arguments=[resources.path,resources.appendingPathComponent("Examples/Panda Tabletop.numiproject").path,
                    mode=="Panda with open fingers" ? "open":"fold","350",output.path,String(pandaMeshSide),"4",String(stiffness),String(friction)]}
                else {p.arguments=[physics.appendingPathComponent("NumiNeuralCloth.metallib").path,physics.appendingPathComponent("nedo-fp32.bin").path,
                    mode=="Pinned towel" ? "drape":(mode=="Two-layer drape" ? "layers":"press"),"neural","11","150","12",output.path,String(stiffness),String(friction)]}
            }
            if panda {
                var environment = p.environment ?? ProcessInfo.processInfo.environment
                environment["NUMI_TOWEL_SUBSTEPS"] = String(substeps)
                environment["NUMI_TOWEL_FRICTION_LAW"] = frictionLaw.rawValue
                p.environment = environment
            }
            FileManager.default.createFile(atPath:log.path,contents:nil)
            let file=try FileHandle(forWritingTo:log);p.standardOutput=file;p.standardError=file
            p.terminationHandler={ [weak self] task in
                let contents=try? Data(contentsOf:output),detail=(try? String(contentsOf:log,encoding:.utf8)) ?? ""
                try? file.close()
                Task { @MainActor in
                    defer { try? FileManager.default.removeItem(at: work) }
                    guard let self,self.operation == token else{return};self.process=nil
                    defer { if self.operation == token { self.finishPreview(); self.running=false } }
                    do {guard let contents else{throw CocoaError(.fileReadNoSuchFile)}
                        let status = task.terminationStatus
                        let (loaded, result) = try await Task.detached {
                            try Loaded.refined(contents, baseline: baseline, source: source, resources: runResources, work: work, status: status)
                        }.value
                        guard self.operation == token else { return }
                        self.install(loaded)
                        let count=self.recording?.frames.last?.steps ?? 0
                        self.message=task.terminationStatus==0 ? "\(name) · \(count) accepted substeps" :
                            "Solver stopped after \(count) accepted substeps. The recording ends at the last accepted state."
                        if let result {
                            self.stepComparison = result
                            self.message = "Compared all \(result.controls) control intervals."
                        } else { self.play() }
                    } catch {
                        if self.operation == token {
                            if baseline != nil {
                                if let saved = self.recipe { self.restore(saved) }
                                self.message = error.localizedDescription
                            } else {
                                self.message = detail.isEmpty ? error.localizedDescription : String(detail.prefix(350))
                            }
                        }
                    }
                }
            }
            guard FileManager.default.createFile(atPath: output.path, contents: nil) else {
                throw CocoaError(.fileWriteUnknown)
            }
            let previewFile = try FileHandle(forReadingFrom: output)
            process=p;try p.run()
            followRecording(previewFile, token:token)
        } catch {running=false;process=nil;message=error.localizedDescription;try? FileManager.default.removeItem(at:work)}
    }
    func stop(){
        pause(); operation=UUID(); finishPreview()
        stepWork?.cancel(); stepWork = nil
        if let process,process.isRunning { process.terminate() }
        process=nil
        if running { running=false;message="Stopped." }
    }
}

private struct TowelView: NSViewRepresentable {
    let recording: ClothRecording?, index: Int, highlight: Bool
    var resources:URL?=nil
    var focusedPad:Int?=nil
    final class Model {
        let scene=SCNScene(), towel=SCNNode(),pads=SCNNode(),arm=SCNNode(),marker=SCNNode(),camera=SCNNode()
        var lastScene="",lastCount=0
        var recordedTriangles=[[Int]](),element:SCNGeometryElement?,texcoords:SCNGeometrySource?
        var meshes=[UInt32:SCNNode]()
        var loadedMeshes=false
        let robot=SCNNode(), fingerMarker=SCNNode()
        let material=SCNMaterial()
        static func cotton()->NSImage {
            let size=256
            let img=NSImage(size:NSSize(width:size,height:size))
            img.lockFocus()
            NSColor(srgbRed:0.12,green:0.49,blue:0.55,alpha:1).setFill()
            NSRect(x:0,y:0,width:size,height:size).fill()
            for y in [12,17,235,240]{
                NSColor(srgbRed:0.91,green:0.87,blue:0.72,alpha:1).setFill()
                NSRect(x:0,y:y,width:size,height:y==17 || y==235 ? 2:4).fill()
            }
            NSColor(white:1,alpha:0.09).setFill()
            for x in stride(from:0,to:size,by:3){NSRect(x:x,y:0,width:1,height:size).fill()}
            NSColor(white:0,alpha:0.09).setFill()
            for y in stride(from:0,to:size,by:3){NSRect(x:0,y:y,width:size,height:1).fill()}
            img.unlockFocus();return img
        }
        init(){
            towel.name="cloth-mesh"
            material.isDoubleSided=true;material.diffuse.contents=Self.cotton();material.lightingModel = .lambert
            scene.background.contents=NSColor(srgbRed:0.13,green:0.16,blue:0.19,alpha:1)
            let light=SCNLight();light.type = .ambient;light.intensity=260;light.color=NSColor(white:0.85,alpha:1)
            let ambient=SCNNode();ambient.light=light;scene.rootNode.addChildNode(ambient)
            for node in [towel,pads,arm,marker,camera,robot]{scene.rootNode.addChildNode(node)}
            camera.camera=SCNCamera();camera.camera?.zNear=0.005;camera.camera?.zFar=10
            let bed=SCNBox(width:1.6,height:0.006,length:1.4,chamferRadius:0.003)
            bed.firstMaterial?.diffuse.contents=NSColor(calibratedWhite:0.25,alpha:1)
            let table=SCNNode(geometry:bed);table.position=SCNVector3(0.25,-0.003,0);scene.rootNode.addChildNode(table)
            let ring = SCNTorus(ringRadius:0.009, pipeRadius:0.001)
            ring.firstMaterial?.diffuse.contents=NSColor.systemTeal
            fingerMarker.geometry=ring; fingerMarker.isHidden=true;scene.rootNode.addChildNode(fingerMarker)
        }
    }
    func makeCoordinator()->Model{Model()}
    func makeNSView(context: Context)->SCNView {
        let v=SCNView();v.scene=context.coordinator.scene;v.backgroundColor=NSColor(calibratedWhite:0.12,alpha:1)
        v.autoenablesDefaultLighting=true;v.allowsCameraControl=true;v.pointOfView=context.coordinator.camera
        v.setAccessibilityElement(true); v.setAccessibilityRole(.image)
        v.setAccessibilityLabel("Cloth simulation")
        v.antialiasingMode = .multisampling2X;return v
    }
    func updateNSView(_ v:SCNView,context:Context){
        draw(v,model:context.coordinator)
    }
    func draw(_ v:SCNView,model m:Model){
        guard let r=recording,r.frames.indices.contains(index) else {
            v.setAccessibilityValue(nil)
            m.towel.geometry=nil; m.marker.geometry=nil; m.robot.isHidden=true
            m.pads.childNodes.forEach { $0.removeFromParentNode() }
            m.arm.childNodes.forEach { $0.removeFromParentNode() }
            return
        }
        let f=r.frames[index],panda=r.scene.hasPrefix("panda")
        func point<T:BinaryFloatingPoint>(_ p:[T])->SCNVector3{SCNVector3(CGFloat(p[0]),CGFloat(p[2]),CGFloat(-p[1]))}
        if m.lastScene != r.scene || m.lastCount != r.frames.count {
            m.lastScene=r.scene;m.lastCount=r.frames.count
            let center=SCNVector3(panda ? 0.29:0,panda ? 0.16:0.06,panda ? -0.08:0)
            m.camera.position=SCNVector3(center.x+0.68,0.50,center.z+0.69);m.camera.look(at:center)
            v.defaultCameraController.target=center
        }
        if m.recordedTriangles != r.triangles {
            m.recordedTriangles=r.triangles
            let n=f.positions.count
            let side=Int(Double(r.scene=="layers" ? n/2:n).squareRoot())
            if side>1 && (side*side==n || (r.scene=="layers" && side*side*2==n)){
                let uv=(0..<n).map{i in CGPoint(x:Double(i%side)/Double(side-1),y:Double((i/side)%side)/Double(side-1))}
                m.texcoords=SCNGeometrySource(textureCoordinates:uv)
            }else{m.texcoords=nil}
            m.element=SCNGeometryElement(indices:r.triangles.flatMap{$0}.map(Int32.init),primitiveType:.triangles)
        }
        if let element=m.element {
            let xyz=f.positions.map{SIMD3<Float>($0[0],$0[2],-$0[1])}
            var sums=Array(repeating:SIMD3<Float>.zero,count:xyz.count)
            for t in r.triangles{
                let normal=simd_cross(xyz[t[1]]-xyz[t[0]],xyz[t[2]]-xyz[t[0]])
                for i in t{sums[i]+=normal}
            }
            func scn(_ p:SIMD3<Float>)->SCNVector3{SCNVector3(CGFloat(p.x),CGFloat(p.y),CGFloat(p.z))}
            let normals=sums.map{simd_length_squared($0)>1e-16 ? scn(simd_normalize($0)):SCNVector3(0,1,0)}
            var sources=[SCNGeometrySource(vertices:xyz.map(scn)),SCNGeometrySource(normals:normals)]
            if let uv=m.texcoords{sources.append(uv)}
            let geom=SCNGeometry(sources:sources,elements:[element])
            geom.materials=[m.material];m.towel.geometry=geom
        }
        func sphere(_ p:SCNVector3,_ radius:CGFloat,_ color:NSColor)->SCNNode{
            let g=SCNSphere(radius:radius);g.firstMaterial?.diffuse.contents=color;let n=SCNNode(geometry:g);n.position=p;return n
        }
        while m.pads.childNodes.count>f.pads.count {m.pads.childNodes.last?.removeFromParentNode()}
        for (i,pad) in f.pads.enumerated() {
            if i==m.pads.childNodes.count {m.pads.addChildNode(sphere(point(pad),CGFloat(pad[3]),.lightGray))}
            let node=m.pads.childNodes[i],load=sqrt(pad[4]*pad[4]+pad[5]*pad[5]+pad[6]*pad[6])
            node.position=point(pad);(node.geometry as? SCNSphere)?.radius=CGFloat(pad[3])
            node.geometry?.firstMaterial?.diffuse.contents=load>0.001 ? NSColor.systemOrange:NSColor.lightGray
        }
        m.fingerMarker.isHidden=true
        if let index=focusedPad,f.pads.indices.contains(index) {
            let pad=f.pads[index];m.fingerMarker.position=point(pad)
            (m.fingerMarker.geometry as? SCNTorus)?.ringRadius=CGFloat(pad[3])*1.5
            m.fingerMarker.isHidden=false
        }
        let pts=(f.arm ?? []).map(point)
        if panda,let resources,!m.loadedMeshes {
            m.loadedMeshes=true
            let dir=resources.appendingPathComponent("Examples/Panda Tabletop.numiproject/visual")
            let urls=(try? FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:nil)) ?? []
            for url in urls.sorted(by:{$0.path<$1.path}) where url.lastPathComponent.hasPrefix("panda-tabletop_panda_") {
                _ = mr_visit_visual_mesh(url.path,Unmanaged.passUnretained(m).toOpaque()){raw,body,tf,color,vertex,n,indices,count in
                    guard let raw,let tf,let color,let vertex,let indices,n>0,count>0 else{return}
                    let model=Unmanaged<Model>.fromOpaque(raw).takeUnretainedValue()
                    let bytes=Data(bytes:vertex,count:Int(n)*24)
                    func source(_ semantic:SCNGeometrySource.Semantic,_ offset:Int)->SCNGeometrySource {
                        SCNGeometrySource(data:bytes,semantic:semantic,vectorCount:Int(n),usesFloatComponents:true,
                            componentsPerVector:3,bytesPerComponent:4,dataOffset:offset,dataStride:24)
                    }
                    let faces=SCNGeometryElement(data:Data(bytes:indices,count:Int(count)*4),primitiveType:.triangles,
                        primitiveCount:Int(count)/3,bytesPerIndex:4)
                    let geometry=SCNGeometry(sources:[source(.vertex,0),source(.normal,12)],elements:[faces])
                    let mat=SCNMaterial();mat.diffuse.contents=NSColor(srgbRed:CGFloat(color[0]),green:CGFloat(color[1]),
                            blue:CGFloat(color[2]),alpha:1);mat.lightingModel = .blinn;geometry.materials=[mat]
                    let node=SCNNode(geometry:geometry)
                    node.simdPosition=SIMD3(tf[0],tf[1],tf[2]);node.simdScale=SIMD3(repeating:tf[3])
                    node.simdOrientation=simd_quatf(ix:tf[4],iy:tf[5],iz:tf[6],r:tf[7])
                    let parent=model.meshes[body] ?? SCNNode()
                    if model.meshes[body]==nil{model.meshes[body]=parent;model.robot.addChildNode(parent)}
                    parent.addChildNode(node)
                }
            }
            m.robot.simdOrientation=simd_quatf(angle:-Float.pi/2,axis:SIMD3(1,0,0))
        }
        let rotations=f.armQuaternions ?? []
        let real=panda && !m.meshes.isEmpty && rotations.count==pts.count && !pts.isEmpty
        m.robot.isHidden = !real
        if real,let poses=f.arm {
            for (body,node) in m.meshes {
                let k=Int(body);node.isHidden=k>=poses.count
                if k<poses.count {
                    let p=poses[k],q=rotations[k]
                    node.simdPosition=SIMD3(p[0],p[1],p[2]);node.simdOrientation=simd_quatf(ix:q[0],iy:q[1],iz:q[2],r:q[3])
                }
            }
        }
        if pts.count>1 && !real {
            if m.arm.childNodes.count != pts.count+1 {
                m.arm.childNodes.forEach{$0.removeFromParentNode()};m.arm.addChildNode(SCNNode())
                for p in pts{m.arm.addChildNode(sphere(p,0.009,.lightGray))}
            }
            let lines=(1..<pts.count).flatMap{[Int32($0-1),Int32($0)]}
            let g=SCNGeometry(sources:[SCNGeometrySource(vertices:pts)],elements:[SCNGeometryElement(indices:lines,primitiveType:.line)])
            g.firstMaterial?.diffuse.contents=NSColor.white;m.arm.childNodes[0].geometry=g
            for i in pts.indices{m.arm.childNodes[i+1].position=pts[i]}
        }else{m.arm.childNodes.forEach{$0.removeFromParentNode()}}
        let worst=f.positions[f.worstNode]
        let marker=SCNVector3(CGFloat(worst.x),CGFloat(worst.z),CGFloat(-worst.y))
        m.marker.geometry=highlight ? sphere(marker,0.006,.systemPink).geometry:nil
        m.marker.position=marker
        v.setAccessibilityValue(r.frameDescription(f))
    }
}
private struct TerryCompressionView: View {
    struct Reading: Sendable {
        let thicknessMM: Double
        let appliedN: Double
        let predictedN: Double
    }
    struct LoadReport: Decodable { let loadsN: [Double] }
    let resources: URL
    @Environment(\.dismiss) private var dismiss
    @State private var rows: [Reading] = []
    @State private var error: String?

    nonisolated static func compare(_ resources: URL) throws -> [Reading] {
        let folder = resources.appendingPathComponent("NeuralCloth")
        let table = try String(contentsOf: folder.appendingPathComponent("terry-6883-check.tsv"), encoding: .utf8)
        let samples = try table.split(whereSeparator: \.isNewline).filter { !$0.hasPrefix("#") }.map { line in
            let values = line.split(whereSeparator: \.isWhitespace).compactMap { Double($0) }
            guard values.count == 2, values.allSatisfy({ $0.isFinite && $0 > 0 }) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            return (values[0] * 0.0254, values[1] * 6894.757293168)
        }
        let tool = Process(), output = Pipe()
        tool.executableURL = resources.deletingLastPathComponent().appendingPathComponent("Helpers/numi-cloth")
        tool.arguments = ["--platen", folder.appendingPathComponent("NumiNeuralCloth.metallib").path,
                          folder.appendingPathComponent("terry-6883.tsv").path, "0.0254"] + samples.map { String($0.0) }
        tool.standardOutput = output
        let child = try NumiChildProcess(launching: tool)
        let data = output.fileHandleForReading.readDataToEndOfFile()
        child.wait()
        guard tool.terminationStatus == 0 else { throw CocoaError(.executableRuntimeMismatch) }
        let loads = try JSONDecoder().decode(LoadReport.self, from: data).loadsN
        guard loads.count == samples.count, !loads.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
        let area = Double.pi * pow(0.0254 / 2, 2)
        return zip(samples, loads).map { sample, load in
            Reading(thicknessMM: sample.0 * 1000, appliedN: sample.1 * area, predictedN: load)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Terry-cloth compression").font(.title2)
            Text("A 25.4 mm platen compressed unsheared terry cloth. The model predicts the applied load from the thickness measured after five seconds. These five readings were held out of calibration.")
                .fixedSize(horizontal: false, vertical: true)
            if let error { Text(error) }
            else if rows.isEmpty { ProgressView("Computing loads…") }
            else {
                Grid(alignment: .trailing, horizontalSpacing: 20, verticalSpacing: 6) {
                    GridRow { Text("Thickness"); Text("Applied"); Text("Simulated"); Text("Error") }.bold()
                    ForEach(rows.indices, id: \.self) { i in
                        let r = rows[i]
                        GridRow {
                            Text(String(format: "%.3f mm", r.thicknessMM))
                            Text(String(format: "%.3f N", r.appliedN))
                            Text(String(format: "%.3f N", r.predictedN))
                            Text(String(format: "%+.2f%%", 100 * (r.predictedN / r.appliedN - 1)))
                        }
                    }
                }.monospacedDigit()
            }
            HStack {
                Link("Georgia Tech measurements · Table B13", destination: URL(string: "https://repository.gatech.edu/server/api/core/bitstreams/26c3d6cf-6b3d-4cef-bc6b-7387854b8bc6/content")!)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }.padding(22).frame(width: 520)
        .task {
            let location = resources
            do { rows = try await Task.detached { try Self.compare(location) }.value }
            catch { self.error = error.localizedDescription }
        }
    }
}


private struct ClothPanel:View{
    @State private var showCompression = false
    @ObservedObject var s:ClothSession
    var body:some View { VStack(alignment:.leading,spacing:12) {
        HStack { Picker("Scene",selection:$s.mode){
            if s.mode == ClothSession.inspectionMode { Text(s.recording?.scene ?? s.mode).tag(ClothSession.inspectionMode) }
            ForEach(s.modes,id:\.self){Text($0)}
        }.disabled(s.running)
            if s.recipe != nil { Button("Use preset"){s.usePreset()}.disabled(s.running)
                .help("Start a new experiment with the scene’s original settings and controls") }
            Spacer()
            Button("Fabric compression…"){showCompression=true}.disabled(s.running)
            Button("Open recording…"){s.open()}.disabled(s.running);Button("Save…"){s.save()}.disabled(s.recording==nil || s.running) }
        if s.mode.hasPrefix("Panda") {
            HStack {
                Picker("Steps per control", selection: $s.substeps) {
                    ForEach(s.stepChoices, id: \.self) { Text(String($0)).tag($0) }
                }.fixedSize()
                Picker("Friction smoothing", selection: $s.frictionLaw) {
                    ForEach(TowelFrictionLaw.allCases, id: \.self) { Text($0.title).tag($0) }
                }.fixedSize()
                .help("Fixed slip speed keeps the friction transition at 0.02 m/s as the step size changes.")
                Spacer()
                if s.recording?.scene.hasPrefix("panda-") == true {
                    Menu("Compare step sizes") {
                        if let finer = s.finerStepCount {
                            Button("Refine recording to \(finer) steps") { s.refineSteps() }
                        }
                        Button("Open another recording…") { s.selectStepComparison() }
                    }
                }
            }.disabled(s.running)
        }
        HStack {
            if s.mode.hasPrefix("Panda") {
                Picker("Mesh", selection: $s.pandaMeshSide) {
                    ForEach(s.meshMenuSizes, id: \.self) { side in
                        Text("\(side) × \(side)").tag(side)
                    }
                }.fixedSize().disabled(s.running)
                .help("Vertices across and along the towel for the next Panda run")
            }
            Text("Towel stiffness");Slider(value:$s.stiffness,in:min(0.25,s.recipe?.stiffness ?? 0.25)...max(3,s.recipe?.stiffness ?? 3),step:0.05).disabled(s.running);Text(String(format:"%.2f×",s.stiffness)).monospacedDigit()
            if s.mode != "Pinned towel" && s.mode != "Two-layer drape"{ Text("Finger friction");Slider(value:$s.friction,in:0...max(1.2,s.recipe?.parameters.friction ?? 1.2),step:0.05).disabled(s.running);Text(String(format:"%.2f",s.friction)).monospacedDigit() }
            Button(s.running ? "Stop" : (s.recipe?.commands != nil ? "Run recorded motion" : "Run")) {
                s.running ? s.stop() : s.run()
            }.keyboardShortcut(.return)
        }.disabled(s.mode == ClothSession.inspectionMode && !s.running)
        ZStack {
            TowelView(recording:s.liveFrame ?? s.recording,index:s.liveFrame == nil ? s.frame : 0,
                      highlight:s.liveFrame == nil && s.highlight,resources:s.resources,
                      focusedPad:s.liveFrame == nil && s.focusFinger ? s.finger.rawValue : nil)
            if let live=s.liveFrame, let frame=live.frames.first {
                VStack { Spacer(); HStack { Text(String(format:"Live · %.3f s",Double(frame.steps)*live.dt))
                    .monospacedDigit().padding(6).background(.regularMaterial,in:RoundedRectangle(cornerRadius:6));Spacer() } }
                    .padding(8).allowsHitTesting(false)
            } else if s.recording == nil {
                if s.running { ProgressView("Preparing recording…").padding().background(.regularMaterial,in:RoundedRectangle(cornerRadius:8)) }
                else { Text("Run a scene or open a recording to inspect the towel.")
                        .padding().background(.regularMaterial,in:RoundedRectangle(cornerRadius:8)) }
            }
        }.frame(minWidth:560,minHeight:260)
        if s.liveFrame == nil, let r=s.recording {
            HStack { Button(s.playing ? "Pause":"Play"){s.play()}.disabled(r.frames.count<2);Button("Step"){s.pause();s.step()}
                Slider(value:Binding(get:{Double(s.frame)},set:{s.pause();s.frame=Int($0)}),in:0...Double(max(1,r.frames.count-1)),step:1).disabled(r.frames.count<2)
                Text(String(format:"%.3f s",Double(r.frames[s.frame].steps)*r.dt)).monospacedDigit() }
            if let result = s.stepComparison {
                HStack {
                    Text("\(result.firstSubsteps) vs \(result.secondSubsteps) steps")
                    Button(String(format: "Cloth RMS %.2f mm", result.clothRmsMm.value)) { s.inspectDifference(result.clothRmsMm) }
                    Button(String(format: "Left Δ %.3f N", result.leftForceN.value)) { s.inspectDifference(result.leftForceN, finger: .left) }
                    Button(String(format: "Right Δ %.3f N", result.rightForceN.value)) { s.inspectDifference(result.rightForceN, finger: .right) }
                }.help("Select a maximum difference to inspect that control. Each force is averaged over the full control interval.")
            }
            let f=r.frames[s.frame]
            HStack{Button("Worst residual"){s.inspectWorst()}
                if r.scene.hasPrefix("panda-"){Button("Verify replay"){s.verifyReplay()}.disabled(s.running)}
                Text(String(format:"Vertex %d · %.4g N",f.worstNode,f.worstForceResidualN))
                Spacer();Text(r.scene).foregroundStyle(.secondary) }
            if let history=s.history,history.loads.contains(where:{ $0.peakFrame != nil }) {
                TowelFingerInspector(session:s,history:history)
            }
        }
        Text(s.message).font(.callout).foregroundColor(.secondary).textSelection(.enabled)
    }.padding(16).frame(minWidth:800,minHeight:580)
        .sheet(isPresented:$showCompression){TerryCompressionView(resources:s.resources)} }
}
@MainActor final class NumiClothWindow:NSObject,NSWindowDelegate {
    var onClose: (() -> Void)?
    let window:NSWindow,session:ClothSession
    init(resources:URL){session=ClothSession(resources);window=NSWindow(contentRect:NSRect(x:0,y:0,width:940,height:690),
        styleMask:[.titled,.closable,.resizable,.miniaturizable],backing:.buffered,defer:false)
        super.init();window.title="Towel physics · Experimental";window.contentView=NSHostingView(rootView:ClothPanel(s:session))
        window.isReleasedWhenClosed=false;window.delegate=self;window.center()}
    func present(){window.makeKeyAndOrderFront(nil)}
    func windowWillClose(_ notification:Notification){session.stop();onClose?()}
}

@MainActor
func checkTowelViewer(_ input:URL,_ image:URL,_ animation:URL?=nil) throws {
    let r=try ClothRecording.read(Data(contentsOf:input))
    let model=TowelView.Model(),view=SCNView(frame:NSRect(x:0,y:0,width:800,height:450))
    let renderer=SCNRenderer(device:MTLCreateSystemDefaultDevice(),options:nil)
    renderer.scene=model.scene;renderer.pointOfView=model.camera;renderer.autoenablesDefaultLighting=true
    let movie=animation.flatMap{CGImageDestinationCreateWithURL($0 as CFURL,UTType.gif.identifier as CFString,61,nil)}
    if let movie {CGImageDestinationSetProperties(movie,[kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFLoopCount:0]] as CFDictionary)}
    var elapsed=[Double]()
    for i in 0...60 {
        try autoreleasepool {
            let f=(r.frames.count-1)*i/60
            let start=ProcessInfo.processInfo.systemUptime
            TowelView(recording:r,index:f,highlight:false,resources:Bundle.main.resourceURL).draw(view,model:model)
            let snapshot=renderer.snapshot(atTime:Double(f)*r.dt,with:CGSize(width:800,height:450),antialiasingMode:.multisampling2X)
            guard snapshot.size.width==800 else{throw CocoaError(.fileReadCorruptFile)}
            if i>0{elapsed.append((ProcessInfo.processInfo.systemUptime-start)*1000)}
            if let movie,let frame=snapshot.cgImage(forProposedRect:nil,context:nil,hints:nil){
                let delay=r.dt*Double(r.frames.last?.steps ?? 1)/60.0
                CGImageDestinationAddImage(movie,frame,[kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFDelayTime:delay]] as CFDictionary)
            }
            if i==25,let tiff=snapshot.tiffRepresentation,let rep=NSBitmapImageRep(data:tiff),
               let png=rep.representation(using:.png,properties:[:]){try png.write(to:image,options:.atomic)}
        }
    }
    if let movie,!CGImageDestinationFinalize(movie){throw CocoaError(.fileWriteUnknown)}
    guard FileManager.default.fileExists(atPath:image.path) else{throw CocoaError(.fileWriteUnknown)}
    var summary:[String:Any]=["pandaMeshSides":ClothSession.pandaMeshSides,"renderedFrames":elapsed.count,"offscreenWidth":800,"offscreenHeight":450,
        "p95ViewerFrameMs":elapsed.sorted()[Int(ceil(0.95*Double(elapsed.count)))-1]]
    if let resources = Bundle.main.resourceURL,
       FileManager.default.fileExists(atPath: resources.appendingPathComponent("NeuralCloth/terry-6883.tsv").path) {
        let readings = try TerryCompressionView.compare(resources)
        summary["measuredPlatenLoads"] = readings.count
        summary["worstPlatenRelativeError"] = readings.map { abs($0.predictedN / $0.appliedN - 1) }.max() ?? 0
    }
    print(String(decoding:try JSONSerialization.data(withJSONObject:summary),as:UTF8.self))
}
