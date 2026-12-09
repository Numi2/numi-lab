import Foundation
import CryptoKit

struct StudyCurve: Codable {
    let time: [Double]
    let value: [Double]

    func validate(minimumSamples: Int = 2) throws {
        guard (minimumSamples...10001).contains(time.count), time.count == value.count,
              time.allSatisfy({ $0.isFinite && $0 >= 0 }), value.allSatisfy(\.isFinite),
              zip(time, time.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw NetworkError("A trace needs 2–10,001 finite samples in increasing time order.")
        }
    }

    func difference(from observation: Self) throws -> StudyErrorSummary {
        try aligned(to: observation) { _ in }
    }

    static func measured(_ url: URL, unit: String) throws -> Self {
        let csv = try StudyCSV(url)
        guard csv.headers == ["time (s)", "value (\(unit))"] else {
            throw NetworkError("Use headers time (s),value (\(unit)) or select the time and signal columns in the app.")
        }
        return try csv.curve(time:csv.headers[0],signal:csv.headers[1])
    }
}

struct StudyRun: Codable {
    let setting: Double
    let curve: StudyCurve
    let refined: StudyCurve?
    let reference: StudyCurve?
    let solver: String
    var signals: [RecordedSignal]?
    var diagnostics: SolveDiagnostics?
}

struct DesignStudy: Codable {
    var version: Int
    var question: String
    var network: NetworkProject?
    var robot: StudyRobot?
    let link: Int?
    var channel: String
    var unit: String
    var parameter: String
    var baseline: Double
    var variants: [Double]
    var ceiling: Double
    var usePeak: Bool
    var runs: [StudyRun] = []
    var measurement: StudyCurve?
    var measurementName: String?
    var thermalFit: ThermalFitRecord?
    var evaluateLimit: Bool?
    var externalReference: StudyCurve?
    var referenceName: String?
    var applicationBuild: String?
    var sourceRevision: String?
    var sweep: SweepParameter?
    var selectedSignals: [String]?
    var observations: [String:StudyCurve]?
    var observationSources: [String:StudyTraceSource]?
    var errorTolerances: [String:StudyTolerance]?
    var recordingFitEnd: Double?
    var measurementSource: StudyTraceSource?
    var referenceSource: StudyTraceSource?
    var commands: [String:TimedInput]?
    var settings: [Double] { [baseline] + variants }

    static func make(_ p: NetworkProject, link chosen: Int? = nil, channel chosenID: String? = nil) throws -> Self {
        try p.validate()
        let k = chosen ?? (p.links.count - 1)
        guard let n = chosenID.flatMap({ id in p.nodes.first { $0.id == id } }) ??
              (chosenID == nil ? p.nodes.first(where: { $0.capacity != nil }) ?? p.nodes.first : nil) else {
            throw NetworkError("Choose an existing output node.")
        }
        if p.links.isEmpty, chosen == nil, let param=SweepParameter.choices(p).first {
            let meta=try param.networkInfo(p)
            return Self(version:3,question:"How does \(meta.0) affect \(n.name)?",network:p,robot:nil,link:nil,
                channel:n.id,unit:(n.domain ?? p.domain).unit,parameter:meta.0,baseline:meta.1,
                variants:SweepParameter.defaults(meta.1),ceiling:(n.domain ?? p.domain) == .thermal ? 35:4.95,
                usePeak:false,sweep:param,selectedSignals:[])
        }
        guard p.links.indices.contains(k) else { throw NetworkError("Choose an existing link.") }
        let l = p.links[k], base = l.resistance
        let kind = p.nodes.first(where: { $0.id == l.from })!.domain ?? p.domain
        let unit = (n.domain ?? p.domain).unit
        return Self(version: 1, question: "Which resistance keeps \(n.name) below the limit at \(p.duration) s?",
                    network: p, robot: nil, link: k, channel: n.id, unit: unit,
                    parameter: "\(l.from)–\(l.to) resistance (\(kind.resistanceUnit))", baseline: base,
                    variants: [base * 0.875, base * 0.75, base * 0.5], ceiling: unit == "°C" ? 35 : 4.95, usePeak: false)
    }

    func validate() throws {
        let legacyVersion = (sweep != nil || selectedSignals != nil || commands != nil) ? 3 : (thermalFit == nil ? 1 : 2)
        guard (version == legacyVersion || (version == 4 && robot != nil)), (network != nil) != (robot != nil), !question.isEmpty, !channel.isEmpty,
              !unit.isEmpty, ceiling.isFinite, (1...8).contains(variants.count),
              settings.allSatisfy(\.isFinite), Set(settings).count == settings.count else {
            throw NetworkError("Enter a question, a finite limit and 1–8 distinct alternatives to the baseline.")
        }
        if let p = network {
            try p.validate()
            guard let node=p.nodes.first(where: { $0.id==channel }), (node.domain ?? p.domain).unit==unit, commands==nil else { throw NetworkError("Invalid primary network output.") }
            let param=sweep ?? SweepParameter(kind:.resistance,target:String(link ?? -1))
            guard try param.networkInfo(p).1==baseline else { throw NetworkError("Saved baseline differs from the authored setting.") }
            for value in settings { var candidate=p;try param.apply(value,to:&candidate) }
        } else if let robot {
            try robot.validate()
            let param=sweep ?? SweepParameter(kind:.commandScale,target:"")
            guard try robot.info(param).1==baseline,["m","rad"].contains(unit) else { throw NetworkError("Invalid mechanical baseline or position unit.") }
            for value in settings { _=try robot.configured(param,value) }
            for (joint,wave) in commands ?? [:] {
                guard robot.settings.action_channels?.contains(where:{ $0.joint==joint })==true else { throw NetworkError("Unknown actuator \(joint).") }
                try wave.validate()
                guard wave.value.allSatisfy({ abs($0*wave.gain)<=1 }), wave.time.last!<=199.98+1e-10,
                      wave.mode != .hold || wave.events.allSatisfy({ abs($0/0.02-($0/0.02).rounded())<1e-8 }) else {
                    throw NetworkError("Use normalized commands in [−1, 1], up to 10,000 controls; held changes must land on a 20 ms control tick.")
                }
            }
        }
        if let end = recordingFitEnd {
            guard end.isFinite, end >= 0, let model = network, end < model.duration, hasRecordingSweep else {
                throw NetworkError("A fit interval needs a shared network recording and a time inside the run.")
            }
        }
        if let limits = errorTolerances {
            let signals = availableSignals()
            for (id, rule) in limits {
                guard rule.maximum.isFinite, rule.maximum >= 0,
                      signals.contains(where: { $0.id == id && $0.unit == rule.unit }) else {
                    throw NetworkError("Invalid error limit or unit for " + id + ".")
                }
            }
        }
        let requested=selectedSignals ?? []
        guard Set(requested).count==requested.count,requested.count<=64 else { throw NetworkError("Select up to 64 unique output channels.") }
        if network != nil {
            guard Set(requested).isSubset(of:Set(availableSignals().map(\.id))) else { throw NetworkError("Unknown network signal.") }
        }
        for (id, source) in observationSources ?? [:] {
            guard let curve = observations?[id] else { throw NetworkError("Missing recorded channel for its source.") }
            try source.validate(for: curve)
        }
        if let measurementSource {
            guard let measurement else { throw NetworkError("Measured source metadata needs a baseline trace.") }
            try measurementSource.validate(for: measurement)
        }
        if let referenceSource {
            guard let externalReference else { throw NetworkError("Reference metadata needs a reference trace.") }
            try referenceSource.validate(for: externalReference)
        }
        for (id,curve) in observations ?? [:] {
            guard version>=3,availableSignals().contains(where:{ $0.id==id }) else { throw NetworkError("Unknown measured output "+id) }
            try curve.validate()
            if let run=runs.first {
                let values=run.signals?.first(where:{ $0.signal.id==id })?.values
                if let values { _=try StudyCurve(time:run.curve.time,value:values).difference(from:curve) }
            }
        }
        for run in runs where version>=3 {
            guard (run.signals ?? []).map({ $0.signal.id })==requested,run.diagnostics != nil else { throw NetworkError("Missing signal traces or solver diagnostics.") }
            for signal in run.signals ?? [] {
                guard signal.values.count==run.curve.time.count,signal.values.allSatisfy(\.isFinite),
                      signal.refined?.count==run.refined?.time.count, signal.refined?.allSatisfy(\.isFinite) ?? true else { throw NetworkError("Incomplete signal trace.") }
            }
        }
        guard runs.isEmpty || runs.map(\.setting) == settings else { throw NetworkError("Saved runs do not match the sweep.") }
        for run in runs { try run.curve.validate(); try run.refined?.validate(); try run.reference?.validate() }
        try thermalFit?.validate(network)
        if let reference = externalReference {
            try reference.validate()
            if let first = runs.first { _ = try first.curve.difference(from: reference) }
        }
        if let measurement {
            try measurement.validate()
            if let first = runs.first { _ = try first.curve.difference(from: measurement) }
        }
    }

    func execute(replaying:Bool = false) throws -> Self {
        var copy = self
        copy.runs = []
        if copy.robot != nil && !replaying { copy.version = 4 }
        copy.applicationBuild = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String
        copy.sourceRevision = Bundle.main.object(forInfoDictionaryKey: "NumiSourceRevision") as? String
        try copy.validate()
        if let robot { copy.runs = try robot.simulate(copy) }
        else if let model=network, let column=model.nodes.firstIndex(where:{ $0.id==channel }) {
            let param=sweep ?? SweepParameter(kind:.resistance,target:String(link ?? -1))
            for setting in settings {
                var p=model;try param.apply(setting,to:&p)
                let trace=try p.simulate()
                let coarse=StudyCurve(time:trace.rows.indices.map(trace.time),value:trace.rows.map { $0[column] })
                var finer=p;finer.steps *= 2
                let fine=finer.steps<=10000 ? try finer.simulate():nil
                let selected=try (selectedSignals ?? []).map { id -> RecordedSignal in
                    guard let i=p.nodes.firstIndex(where:{ $0.id==id }) else { throw NetworkError("Unknown output.") }
                    let n=p.nodes[i], spec=SignalSpec(id:id,label:n.name,unit:(n.domain ?? p.domain).unit)
                    return RecordedSignal(signal:spec,values:trace.rows.map { $0[i] },refined:fine?.rows.map { $0[i] })
                }
                copy.runs.append(StudyRun(setting:setting,curve:coarse,
                    refined:fine.map { t in StudyCurve(time:t.rows.indices.map(t.time),value:t.rows.map { $0[column] }) },
                    reference:p.studyReference(column,coarse.time),solver:"Backward Euler",
                    signals:version>=3 ? selected:nil,diagnostics:trace.diagnostics))
            }
        }
        try copy.validate()
        return copy
    }

    static func read(_ url: URL, workingDocument: URL? = nil) throws -> Self {
        guard (try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max) <= 128 * 1024 * 1024 else {
            throw NetworkError("Study exceeds the 128 MiB document limit.")
        }
        var s = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        s.robot?.workingDocument = workingDocument ?? url
        try s.validate()
        return s
    }
    func save(_ url: URL) throws {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(self)
        guard data.count <= 128 * 1024 * 1024 else { throw NetworkError("Study exceeds the 128 MiB document limit.") }
        try data.write(to: url, options: .atomic)
    }
    func verify() throws {
        guard !runs.isEmpty else { throw NetworkError("Run the sweep before verifying this study.") }
        if let fit = thermalFit, let run = runs.first { try fit.verifyCalibration(baseline:run.curve) }
        let fresh = try execute(replaying:true)
        let tolerance = robot == nil ? 1e-10 : 0.0001
        for (old, new) in zip(runs, fresh.runs) {
            if let saved = old.diagnostics, saved.stepMatrixBuilds != nil || saved.cachedSplitStepSizes != nil {
                guard let current = new.diagnostics, saved.stepMatrixBuilds == current.stepMatrixBuilds,
                      saved.cachedSplitStepSizes == current.cachedSplitStepSizes else {
                    throw NetworkError("Replay differs in solver diagnostics for "+parameter+".")
                }
            }
            if version>=3 {
                guard let a=old.diagnostics,let b=new.diagnostics,a.solver==b.solver,a.steps==b.steps,
                      a.minimumStep==b.minimumStep,a.maximumStep==b.maximumStep,a.inputEvents==b.inputEvents,
                      a.iterations==b.iterations,a.finalIterations==b.finalIterations,a.failedSteps==b.failedSteps,
                      a.maximumEpisodeSteps==b.maximumEpisodeSteps,a.terminations==b.terminations,
                      (a.maximumRelativeResidual == nil)==(b.maximumRelativeResidual == nil),
                      abs((a.maximumRelativeResidual ?? 0)-(b.maximumRelativeResidual ?? 0))<=1e-13 else {
                    throw NetworkError("Replay differs in solver diagnostics for "+parameter+".")
                }
            }
            for (a,b) in zip(old.signals ?? [],new.signals ?? []) {
                guard a.signal==b.signal, a.values.count==b.values.count,
                      zip(a.values,b.values).allSatisfy({ abs($0-$1)<=tolerance }),
                      zip(a.refined ?? [],b.refined ?? []).allSatisfy({ abs($0-$1)<=tolerance }) else {
                    throw NetworkError("Replay differs for signal \(a.signal.label) (\(a.signal.unit)).")
                }
            }
            for (a,b) in [(Optional(old.curve), Optional(new.curve)), (old.refined,new.refined), (old.reference,new.reference)] {
                if let a, let b, a.time == b.time, zip(a.value,b.value).allSatisfy({ abs($0 - $1) <= tolerance }) { continue }
                if a == nil && b == nil { continue }
                throw NetworkError("Reproduction differs for \(parameter) = \(old.setting) beyond \(tolerance) \(unit).")
            }
        }
    }
}

// Exact solution for a single storage node connected to fixed boundaries. Joule
// heating is constant only when both resistor terminals have fixed potentials.
extension NetworkProject {
    func studyReference(_ column: Int, _ time: [Double]) -> StudyCurve? {
        guard nodes.allSatisfy({ $0.input == nil }) else { return nil }
        let n = nodes[column]
        guard let capacity = n.capacity, capacity > 0 else { return nil }
        let byID = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) })
        var input = n.source, conductance = 0.0
        for l in links {
            if l.heatNode == n.id {
                guard let a = byID[l.from], let b = byID[l.to], a.capacity == nil, b.capacity == nil else { return nil }
                input += pow(a.initial - b.initial, 2) / l.resistance
            }
            if l.from == n.id || l.to == n.id {
                guard let boundary = byID[l.from == n.id ? l.to : l.from], boundary.capacity == nil else { return nil }
                conductance += 1 / l.resistance
                input += boundary.initial / l.resistance
            }
        }
        let values = time.map { t -> Double in
            if conductance == 0 { return n.initial + t * input / capacity }
            let steady = input / conductance
            return steady + (n.initial - steady) * exp(-t * conductance / capacity)
        }
        return StudyCurve(time: time, value: values)
    }
}

struct StudyRobot: Codable {
    var settings: NumiRobotProject
    let files: [String: Data]
    let actions: Data
    // A relocated document chooses its own volume. Never trust or export a machine-local path.
    var workingDocument: URL?
    private enum CodingKeys: String, CodingKey { case settings, files, actions }

    var entry: String {
        if let name = settings.authored_entry { return "authored/" + name }
        return settings.source_format == "mjcf" ? "model.xml" : "model.urdf"
    }
    static func safePath(_ key: String) -> Bool {
        !key.isEmpty && !key.contains("\\") && !key.contains("\0") &&
        key.split(separator: "/", omittingEmptySubsequences: false).allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }
    func validate() throws {
        guard settings.isValid, files.count <= 1024, files.keys.allSatisfy(Self.safePath), files[entry] != nil,
              files.values.reduce(0, { $0 + $1.count }) <= 80 << 20,
              let width = settings.action_count, (1...256).contains(width), actions.count % (width*4) == 0,
              (2...10000).contains(actions.count / (width*4)) else {
            throw NetworkError("Unsupported mechanical source bundle or command clip.")
        }
    }
    init(_ project: URL, workingDocument: URL? = nil) throws {
        self.workingDocument = workingDocument ?? project
        settings = try NumiRobotProject.read(from: project)
        let root = project.appending(path: "source", directoryHint: .isDirectory).standardizedFileURL
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.isSymbolicLinkKey,.isRegularFileKey,.fileSizeKey]
        guard let items = fm.enumerator(at: root, includingPropertiesForKeys: keys, options: [.producesRelativePathURLs]) else { throw NetworkError("Missing authored model.") }
        var assets = [String: Data](), total = 0
        for case let url as URL in items {
            let relative = url.relativePath
            // Authored MJCF already carries its mesh dependencies. Cooked mesh and
            // conversion outputs are rebuilt by the importer on the receiving Mac.
            if settings.authored_entry != nil && relative != "authored" && !relative.hasPrefix("authored/") {
                items.skipDescendants()
                continue
            }
            let info = try url.resourceValues(forKeys: Set(keys))
            guard info.isSymbolicLink != true else { throw NetworkError("Resolve source symlinks before sharing this study.") }
            if info.isRegularFile == true {
                total += info.fileSize ?? 0
                guard total <= 80 << 20, assets.count < 1024 else { throw NetworkError("Authored source exceeds the portable study limit.") }
                assets[relative] = try Data(contentsOf: url)
            }
        }
        files = assets
        let clip = project.appending(path: settings.profile == "panda_tabletop" ? "tabletop.actions.f32" : "robot.actions.f32")
        guard fm.fileExists(atPath: clip.path) else { throw NetworkError("This project needs an authored command clip for a command sweep.") }
        actions = try Data(contentsOf: clip)
        try validate()
    }
    private func withModel<T>(using override:NumiRobotProject?=nil, studyControlSteps:Int?=nil, _ work: (NumiWindowSceneChoice, NumiRobotProject, URL) throws -> T) throws -> T {
        try validate()
        guard let resources = numiWindowAppResources() else { throw NetworkError("Run mechanical studies in the Numi Lab app bundle.") }
        let root = try numiDocumentWorkspace(near: workingDocument)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(path: "source")
        for (path,data) in files {
            let dest = source.appending(path: path)
            try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: dest)
        }
        let model = try importRobotProject(source: source.appending(path: entry),
            srdf: files["model.srdf"] == nil ? nil : source.appending(path: "model.srdf"), settings: override ?? settings,
            name: settings.name, library: root.appending(path: "library"), resources: resources, studyControlSteps:studyControlSteps)
        guard let folder = model.projectFolder else { throw NetworkError("Missing compiled project.") }
        return try work(model, NumiRobotProject.read(from: folder), root)
    }
    func makeStudy(channel: String? = nil) throws -> DesignStudy {
        func study(_ s: NumiRobotProject) throws -> DesignStudy {
            let ch = s.action_channels?.first(where: { channel == nil || $0.joint == channel })
            guard let ch, let unit = ch.position_unit, ch.position_coordinate != nil else { throw NetworkError("Choose a supported actuated joint with a position output.") }
            var embedded=self;embedded.settings=s
            var design = DesignStudy(version: 1, question: "Which command scale keeps \(ch.joint) below its upper travel limit?",
                network: nil, robot: embedded, link: nil, channel: ch.joint, unit: unit, parameter: "Command scale (×)",
                baseline: 1, variants: [0.875,0.75,0.5], ceiling: unit == "m" ? 0.05 : 0.5, usePeak: true)
            struct MatchedReference: Decodable {
                let sourceSHA256: String, clipSHA256: String, gravity: Double, label: String, curve: StudyCurve
            }
            if ch.joint == "pivot", unit == "rad", let source = files["model.urdf"],
               let url = Bundle.main.url(forResource:"bench-pendulum-reference",withExtension:"json"),
               let data = try? Data(contentsOf:url), let ref = try? JSONDecoder().decode(MatchedReference.self,from:data),
               ref.gravity == settings.gravity,
               SHA256.hash(data: source).map({ String(format:"%02x",$0) }).joined() == ref.sourceSHA256,
               SHA256.hash(data: actions).map({ String(format:"%02x",$0) }).joined() == ref.clipSHA256 {
                design.externalReference = ref.curve; design.referenceName = ref.label
            }
            return design
        }
        if settings.action_channels?.first?.position_unit != nil { return try study(settings) }
        return try withModel { _, s, _ in try study(s) }
    }

    func simulate(_ s: DesignStudy) throws -> [StudyRun] {
        let parameter=s.sweep ?? SweepParameter(kind:.commandScale,target:"")
        guard let width=settings.action_count,width>0 else { throw NetworkError("Missing actuator count.") }
        let authoredTicks=actions.count/(width*4)
        let last=s.commands?.values.compactMap { $0.time.last }.max()
        let ticks=last.map { max(2,Int(ceil($0/0.02-1e-9))+1) } ?? authoredTicks
        let continuous=s.version==4
        func simulateSettings(_ settingsToRun:[Double], _ modified:NumiRobotProject?) throws -> [StudyRun] {
          try withModel(using:modified,studyControlSteps:continuous ? ticks:nil) { model, cooked, root in
            guard let ch = cooked.action_channels?.first(where: { $0.joint == s.channel }),
                  let column = ch.position_coordinate, column >= 0, ch.position_unit == s.unit,
                  let width = cooked.action_count, width == settings.action_count,
                  let executable = Bundle.main.executableURL else { throw NetworkError("Mechanical channel or unit changed on import.") }
            let channels=cooked.action_channels ?? []
            guard channels.count==width else { throw NetworkError("Incorrect actuator channel count.") }
            let specs=try (s.selectedSignals ?? []).map { id -> SignalSpec in
                guard let spec=signals(cooked).first(where:{ $0.id==id }) else { throw NetworkError("Unsupported mechanical output \(id).") }
                return spec
            }
            var commands=[[Double]]()
            let driveFile=root.appending(path:"drive.f32"), contactFile=root.appending(path:"contact.tsv")
            let clip = root.appending(path: "scaled.f32")
            func solve(_ substeps: Int?) throws -> (StudyCurve, Int, SolveDiagnostics, [RecordedSignal]) {
                let trace = root.appending(path: "state.tsv"), output = root.appending(path: "run.json"), diagnostics = root.appending(path: "log")
                let proc = Process()
                try Data().write(to: output); try Data().write(to: diagnostics)
                let out = try FileHandle(forWritingTo: output), err = try FileHandle(forWritingTo: diagnostics)
                defer { try? out.close(); try? err.close() }
                proc.executableURL = executable
                proc.arguments = ["--headless","--scene-file",model.fileURL.path,"--steps",String(ticks),"--chunk","1",
                                  "--action-clip",clip.path,"--state-trace",trace.path] +
                                 (substeps.map { ["--physics-substeps",String($0)] } ?? [])
                if specs.contains(where:{ $0.id.hasPrefix("drive:") }) { proc.arguments! += ["--drive-effort-trace",driveFile.path] }
                if specs.contains(where:{ $0.id=="contact:peak" }) { proc.arguments! += ["--contact-trace",contactFile.path] }
                proc.standardOutput = out; proc.standardError = err
                try NumiChildProcess.run(proc)
                guard proc.terminationStatus == 0 else {
                    throw NetworkError(String((try String(contentsOf: diagnostics, encoding: .utf8)).suffix(1000)))
                }
                let report = try JSONSerialization.jsonObject(with: Data(contentsOf: output)) as? [String: Any]
                guard report?["failed_environment_steps"] as? Int == 0, let steps = report?["physics_substeps"] as? Int,
                      let backend = report?["physics_backend"] as? String, substeps == nil || substeps == steps else {
                    throw NetworkError("Native mechanical integration failed or used an unexpected substep count.")
                }
                let horizon=report?["maximum_episode_steps"] as? Int
                let terminations=report?["termination_count"] as? Int
                if continuous {
                    guard let horizon,horizon>ticks,terminations==0,report?["host_requested_resets"] as? Int==0 else {
                        throw NetworkError("The trajectory was interrupted by an episode termination or reset.")
                    }
                }
                let lines = try String(contentsOf: trace, encoding: .utf8).split(whereSeparator: \.isNewline)
                let header = lines.first?.split(separator: " ") ?? []
                func field(_ name: String) -> Double? {
                    header.first(where: { $0.hasPrefix(name + "=") }).flatMap { Double($0.dropFirst(name.count + 1)) }
                }
                guard lines.count == ticks + 1, let nq = field("nq"), Double(column) < nq,
                      let dt = field("timestep"), dt > 0 else { throw NetworkError("Incomplete native position trace.") }
                var time = [Double](), values = [Double](), positions=[[Double]]()
                for (index,line) in lines.dropFirst().enumerated() {
                    let fields = line.split(separator: "\t")
                    guard fields.count > column + 1, Int(fields[0]) == index + 1, let q = Double(fields[column+1]) else {
                        throw NetworkError("Native state trace is missing a joint sample.")
                    }
                    time.append(Double(index+1)*dt); values.append(q)
                    if specs.contains(where:{ $0.id.hasPrefix("q:") }) {
                        let row=fields.dropFirst().prefix(Int(nq)).compactMap { Double($0) }
                        guard row.count==Int(nq) else { throw NetworkError("Invalid joint-position output.") }
                        positions.append(row)
                    }
                }
                let recorded=try specs.map { spec -> RecordedSignal in
                    if spec.id=="contact:peak" {
                        let lines=try String(contentsOf:contactFile,encoding:.utf8).split(whereSeparator:\.isNewline).dropFirst()
                        let forces=try lines.enumerated().map { i,line -> Double in
                            let f=line.split(separator:"\t",omittingEmptySubsequences:false)
                            guard f.count>=3,Int(f[0])==i+1,let v=Double(f[2]) else { throw NetworkError("Invalid contact trace.") };return v
                        }
                        guard forces.count==ticks else { throw NetworkError("Incomplete contact-force trace.") }
                        return RecordedSignal(signal:spec,values:forces)
                    }
                    let parts=spec.id.split(separator:":",maxSplits:1)
                    guard parts.count==2,let j=channels.firstIndex(where: { $0.joint==parts[1] }) else { throw NetworkError("Unknown joint output.") }
                    if parts[0]=="u" { return RecordedSignal(signal:spec,values:commands.map { $0[j] }) }
                    if parts[0]=="q",let k=channels[j].position_coordinate,k>=0,k<Int(nq) { return RecordedSignal(signal:spec,values:positions.map { $0[k] }) }
                    guard parts[0]=="drive",let k=channels[j].drive_coordinate,let stride=report?["drive_effort_count"] as? Int,k>=0,k<stride else { throw NetworkError("Native drive readback unavailable.") }
                    let data=try Data(contentsOf:driveFile)
                    guard data.count==ticks*stride*4 else { throw NetworkError("Incomplete native drive trace.") }
                    return RecordedSignal(signal:spec,values:data.withUnsafeBytes { bytes in
                        (0..<ticks).map { Double(Float(bitPattern:UInt32(littleEndian:bytes.loadUnaligned(fromByteOffset:($0*stride+k)*4,as:UInt32.self)))) }
                    })
                }
                let diag=SolveDiagnostics(solver:backend,steps:ticks*steps,minimumStep:dt/Double(steps),maximumStep:dt/Double(steps),
                    inputEvents:Set((s.commands ?? [:]).values.flatMap(\.events)).count,
                    iterations:report?["velocity_iterations"] as? Int,finalIterations:report?["final_velocity_iterations"] as? Int,
                    maximumEpisodeSteps:continuous ? horizon:nil,terminations:continuous ? terminations:nil)
                return (StudyCurve(time:time,value:values),steps,diag,recorded)
            }
            return try settingsToRun.map { setting in
                commands=[]; var packed=Data()
                try actions.withUnsafeBytes { bytes in
                    for i in 0..<ticks {
                        var row=[Double]()
                        for j in 0..<width {
                            let pos=(min(i,authoredTicks-1)*width+j)*4
                            let authored=Double(Float(bitPattern:UInt32(littleEndian:bytes.loadUnaligned(fromByteOffset:pos,as:UInt32.self))))
                            let wave=s.commands?[channels[j].joint]
                            let v=wave?.sample(Double(i)*0.02,fallback:authored) ?? authored
                            let scale=parameter.kind == .commandScale || (parameter.kind == .jointScale && channels[j].joint==parameter.target) ? setting:1
                            let actual=Float(v)*Float(scale)
                            guard actual.isFinite,abs(actual)<=1 else { throw NetworkError("Invalid normalized actuator command.") }
                            var bits=actual.bitPattern.littleEndian
                            withUnsafeBytes(of:&bits) { packed.append(contentsOf:$0) };row.append(Double(actual))
                        }
                        commands.append(row)
                    }
                }
                try packed.write(to:clip)
                let (curve,count,diag,recorded)=try solve(nil)
                let finer=count<=32 ? try solve(count*2):nil
                let extras=recorded.enumerated().map { i,signal in RecordedSignal(signal:signal.signal,values:signal.values,refined:finer?.3[i].values) }
                return StudyRun(setting:setting,curve:curve,refined:finer?.0,reference:nil,solver:"\(diag.solver), \(count) substeps",
                    signals:s.version>=3 ? extras:nil,diagnostics:diag)
            }
          }
        }
        if parameter.kind == .jointScale || parameter.kind == .commandScale { return try simulateSettings(s.settings,nil) }
        return try s.settings.flatMap { try simulateSettings([$0],configured(parameter,$0)) }
    }
}

extension DesignStudy {
    static func command(_ args: [String]) throws -> Bool {
        if try configuredCommand(args) { return true }
        if args.first == "--fit-thermal-step" {
            guard args.count == 7, let power = Double(args[4]), let cutoff = Double(args[5]),
                  URL(fileURLWithPath:args[6]).pathExtension.lowercased() == "numistudy" else {
                throw NetworkError("--fit-thermal-step CSV TIME_COLUMN TEMPERATURE_COLUMN WATTS FIT_END_SECONDS OUTPUT.numistudy")
            }
            let url = URL(fileURLWithPath:args[1]), dest = URL(fileURLWithPath:args[6])
            guard url.resolvingSymlinksInPath() != dest.resolvingSymlinksInPath() else { throw NetworkError("Choose a separate output study.") }
            let mapped = try StudyCSV(url).mapped(time:args[2],signal:args[3],zero:.firstReading,file:url.lastPathComponent,allowMissing:true)
            let study = try ThermalStepFit.make(raw:mapped.curve,file:url.lastPathComponent,signal:args[3],power:power,cutoff:cutoff,originSource:mapped.source)
            try study.save(dest)
            return true
        }
        if args.first == "--make-recording-study" {
            var args = args
            let setupFile = args.contains("--mapping") ? args.last.map { URL(fileURLWithPath: $0) } : nil
            let mapping = try NetworkMeasurement.Mapping.takingOption(from: &args)
            guard (5...6).contains(args.count) else { throw NetworkError("--make-recording-study PROJECT RECORDING.csv NODE OUTPUT.numistudy [FIT_END_SECONDS]") }
            let model = URL(fileURLWithPath: args[1]), csv = URL(fileURLWithPath: args[2]), dest = URL(fileURLWithPath: args[4])
            guard dest.pathExtension.lowercased() == "numistudy",
                  ![model,csv,setupFile].compactMap({ $0 }).contains(where: { $0.resolvingSymlinksInPath().standardizedFileURL == dest.resolvingSymlinksInPath().standardizedFileURL }) else {
                throw NetworkError("Choose a separate study output.")
            }
            let trace = try NetworkProject.read(model).simulate()
            let measurement = try NetworkMeasurement(trace: trace, url: csv, mapping: mapping)
            var study = try measurement.makeStudy(primary: args[3])
            if args.count == 6 {
                guard let end = Double(args[5]) else { throw NetworkError("Enter a numeric fit end time in seconds.") }
                study.recordingFitEnd = end
            }
            try study.execute().save(dest)
            return true
        }
        if args.first == "--score-recording-study" {
            guard args.count == 2 else { throw NetworkError("--score-recording-study STUDY") }
            let study = try read(URL(fileURLWithPath: args[1]))
            let targets = study.recordingTargets()
            guard !targets.isEmpty else { throw NetworkError("Run a study with a recording shared across settings.") }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(targets.recordingScores(fitThrough: study.recordingFitEnd)), as: UTF8.self))
            return true
        }
        if args.first == "--set-error-limit" {
            guard args.count == 5 else { throw NetworkError("--set-error-limit DOCUMENT SIGNAL MAXIMUM|clear OUTPUT") }
            let input = URL(fileURLWithPath: args[1]), output = URL(fileURLWithPath: args[4])
            let kind = input.pathExtension.lowercased()
            guard ["numinet", "numistudy"].contains(kind), output.pathExtension.lowercased() == kind else {
                throw NetworkError("Choose a .numinet or .numistudy output of the same document type.")
            }
            func updated(_ rules: [String:StudyTolerance]?, unit: String) throws -> [String:StudyTolerance]? {
                var values = rules ?? [:]
                if args[3] == "clear" { values.removeValue(forKey: args[2]) }
                else {
                    guard let value = Double(args[3]), value.isFinite, value >= 0 else {
                        throw NetworkError("Enter a finite, nonnegative error limit in " + unit + ".")
                    }
                    values[args[2]] = StudyTolerance(maximum: value, unit: unit)
                }
                return values.isEmpty ? nil : values
            }
            if kind == "numinet" {
                let doc = try NetworkDocument.read(input)
                guard var recording = doc.recording, recording.mapping.signals[args[2]] != nil,
                      let node = doc.model.nodes.first(where: { $0.id == args[2] }) else { throw NetworkError("Choose a measured network signal.") }
                recording.errorTolerances = try updated(recording.errorTolerances, unit: (node.domain ?? doc.model.domain).unit)
                try recording.validateIdentity()
                try NetworkDocument(model: doc.model, recording: recording).save(output)
            } else {
                var study = try DesignStudy.read(input)
                guard let signal = study.availableSignals().first(where: { $0.id == args[2] }) else {
                    throw NetworkError("Choose an existing study signal.")
                }
                study.errorTolerances = try updated(study.errorTolerances, unit: signal.unit)
                try study.save(output)
            }
            return true
        }
        if args.first == "--check-error-limits" {
            let options = Set(args.dropFirst(2))
            guard args.count >= 2, options.count == args.count - 2,
                  options.isSubset(of: ["--recordings-only", "--require-within"]) else {
                throw NetworkError("--check-error-limits DOCUMENT [--recordings-only] [--require-within]")
            }
            let input = URL(fileURLWithPath: args[1])
            let rows: [StudyToleranceResult]
            if input.pathExtension.lowercased() == "numinet" {
                let doc = try NetworkDocument.read(input)
                guard let recording = doc.recording, let rules = recording.errorTolerances, !rules.isEmpty else {
                    throw NetworkError("Set an error limit for a recorded network signal.")
                }
                rows = try NetworkMeasurement(trace: doc.model.simulate(), input: recording.input(), errorLimits: rules).limitResults
                guard rows.count == rules.count else { throw NetworkError("A limited signal has no recorded comparison.") }
            } else {
                rows = try DesignStudy.read(input).toleranceResults(recordingsOnly: options.contains("--recordings-only"))
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(rows), as: UTF8.self))
            if options.contains("--require-within") && rows.contains(where: { $0.status != "within" }) {
                throw NetworkError("One or more comparisons exceeded the limit or lacked sufficient readings.")
            }
            return true
        }
        if args.first == "--export-study-errors" {
            guard args.count == 3 else { throw NetworkError("--export-study-errors STUDY OUTPUT.csv") }
            let study = try DesignStudy.read(URL(fileURLWithPath: args[1]))
            try NumiResultsCSV.exportComparisons(study.comparisons(), to: URL(fileURLWithPath: args[2]))
            return true
        }
        guard let op = args.first, ["--make-study","--verify-study","--study-measurement","--study-reference"].contains(op) else { return false }
        func url(_ i: Int) -> URL { URL(fileURLWithPath: args[i]) }
        switch op {
        case "--make-study":
            guard (3...4).contains(args.count) else { throw NetworkError("--make-study MODEL STUDY [CHANNEL]") }
            guard url(2).pathExtension.lowercased() == "numistudy",
                  url(1).resolvingSymlinksInPath() != url(2).resolvingSymlinksInPath() else {
                throw NetworkError("Choose a separate .numistudy output.")
            }
            let channel = args.count == 4 ? args[3] : nil
            let s = url(1).pathExtension.lowercased() == "numiproject" ? try StudyRobot(url(1), workingDocument: url(2)).makeStudy(channel: channel) :
                    try DesignStudy.make(NetworkProject.read(url(1)), channel: channel)
            try s.execute().save(url(2))
        case "--verify-study":
            guard args.count == 2 else { throw NetworkError("--verify-study STUDY") }
            try read(url(1)).verify()
        default:
            guard args.count == 4 || args.count == 6 else { throw NetworkError("\(op) STUDY CSV OUTPUT [TIME_COLUMN SIGNAL_COLUMN]") }
            guard url(3).pathExtension.lowercased() == "numistudy",
                  url(3).resolvingSymlinksInPath() != url(2).resolvingSymlinksInPath() else {
                throw NetworkError("Choose a .numistudy output separate from the CSV.")
            }
            var s = try read(url(1))
            let csv = try StudyCSV(url(2))
            if args.count == 4, csv.headers != ["time (s)", "value (\(s.unit))"] {
                throw NetworkError("Supply time and signal column names for this CSV.")
            }
            let mapped = try csv.mapped(time: args.count == 6 ? args[4] : csv.headers[0],
                                        signal: args.count == 6 ? args[5] : csv.headers[1],
                                        zero: .recorded, file: url(2).lastPathComponent, allowMissing: true)
            if op == "--study-reference" {
                s.externalReference = mapped.curve; s.referenceName = url(2).lastPathComponent; s.referenceSource = mapped.source
            } else {
                s.measurement = mapped.curve; s.measurementName = url(2).lastPathComponent; s.measurementSource = mapped.source
            }
            try s.save(url(3))
        }
        print("Study check passed.")
        return true
    }
}

func numiDocumentWorkspace(near document: URL?) throws -> URL {
    let manager = FileManager.default
    if let document {
        let parent = document.deletingLastPathComponent()
        if let folder = try? manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                        appropriateFor: parent, create: true) {
            return folder
        }
        // Some writable external volumes do not provide a replacement directory.
        let sibling = parent.appendingPathComponent(".numi-study-" + UUID().uuidString, isDirectory: true)
        do {
            try manager.createDirectory(at: sibling, withIntermediateDirectories: false,
                                        attributes: [.posixPermissions: 0o700])
            return sibling
        } catch {
            // Read-only study media can still run using the user's temporary directory.
        }
    }
    // Foundation can cache the login temp directory on macOS. Respect the
    // process scratch volume when a launcher explicitly supplies TMPDIR.
    let root = ProcessInfo.processInfo.environment["TMPDIR"].flatMap { path in
        path.hasPrefix("/") && manager.isWritableFile(atPath: path)
            ? URL(fileURLWithPath: path, isDirectory: true) : nil
    } ?? manager.temporaryDirectory
    let folder = root.appendingPathComponent("numi-study-" + UUID().uuidString, isDirectory: true)
    try manager.createDirectory(at: folder, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    return folder
}
