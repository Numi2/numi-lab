import Foundation

/// Absolute values in the target channel's units. A held sample takes effect
/// on its timestamp; the interval ending at that timestamp uses the old value.
struct TimedInput: Codable, Equatable {
    enum Mode: String, Codable, CaseIterable { case hold, linear }
    var time: [Double]
    var value: [Double]
    var mode: Mode
    var gain: Double = 1
    var name: String
    var left: [Double]? = nil  // left limits for discontinuous piecewise-linear sources

    var source: StudyTraceSource? = nil

    func validate() throws {
        try source?.validate(for: .init(time:time, value:value))
        guard (1...10001).contains(time.count), time.count == value.count, gain.isFinite,
              time.allSatisfy({ $0.isFinite && $0 >= 0 }), value.allSatisfy({ ($0*gain).isFinite }),
              zip(time,time.dropFirst()).allSatisfy({ $0 < $1 }),
              left.map({ $0.count == time.count && $0.allSatisfy { ($0*gain).isFinite } }) ?? true
        else { throw NetworkError("Input times must increase from zero or later, with finite sample values and gain.") }
    }
    func sample(_ t: Double, before: Bool = false, fallback: Double) -> Double {
        var lo=0, hi=time.count
        while lo<hi {
            let m = (lo+hi)/2
            if time[m] <= t { lo=m+1 } else { hi=m }
        }
        guard lo>0 else { return fallback }
        let i=lo-1
        if before && time[i] == t {
            if let left { return gain*left[i] }
            if i == 0 { return fallback }
            if mode == .hold { return gain*value[i-1] }
        }
        guard mode == .linear, lo<time.count else { return gain*value[i] }
        let w=(t-time[i])/(time[lo]-time[i])
        return gain*(value[i]+w*((left?[lo] ?? value[lo])-value[i]))
    }
    var events: [Double] {
        time.indices.compactMap { i in
            if mode == .hold && i>0 && value[i] == value[i-1] { return nil }
            return time[i]
        }
    }
}

struct SolveDiagnostics: Codable {
    var solver: String
    var steps: Int
    var minimumStep: Double
    var maximumStep: Double
    var inputEvents: Int = 0
    var maximumRelativeResidual: Double?
    var stepMatrixBuilds: Int?
    var cachedSplitStepSizes: Int?
    var iterations: Int?
    var finalIterations: Int?
    var failedSteps: Int = 0
    var maximumEpisodeSteps: Int?
    var terminations: Int?
    var summary: String {
        let dt = minimumStep == maximumStep ? String(format:"%.6g s",maximumStep) :
            String(format:"%.6g–%.6g s",minimumStep,maximumStep)
        var parts = [solver,"\(steps) integration steps","dt \(dt)"]
        if inputEvents > 0 { parts.append("\(inputEvents) input knots") }
        if inputEvents > 0, let stepMatrixBuilds { parts.append("\(stepMatrixBuilds) step matrix builds") }
        if let residual = maximumRelativeResidual { parts.append(String(format:"max relative linear residual %.3g",residual)) }
        if let iterations { parts.append("\(iterations) configured velocity iterations") }
        if let finalIterations { parts.append("\(finalIterations) final iterations") }
        if let terminations { parts.append("\(terminations) episode terminations") }
        parts.append("\(failedSteps) failed steps")
        return parts.joined(separator:" · ")
    }
}

struct SweepParameter: Codable, Hashable {
    enum Kind: String, Codable, CaseIterable { case resistance, capacity, initial, source, inputGain, commandScale, jointScale, gravity, friction, cubeMass, cubeFriction }
    var kind: Kind
    var target: String
    func networkInfo(_ p: NetworkProject) throws -> (String,Double) {
        if kind == .resistance, let k = Int(target), p.links.indices.contains(k),
           let n = p.nodes.first(where: { $0.id == p.links[k].from }) {
            let l=p.links[k]
            return ("\(l.from)–\(l.to) resistance (\((n.domain ?? p.domain).resistanceUnit))",l.resistance)
        }
        guard let n=p.nodes.first(where: { $0.id==target }) else { throw NetworkError("Unknown sweep target \(target).") }
        let domain=n.domain ?? p.domain
        switch kind {
        case .capacity where (n.capacity ?? 0)>0: return ("\(n.name) capacity (\(domain.capacityUnit))",n.capacity!)
        case .initial where n.capacity != 0 && !(n.capacity == nil && n.input != nil): return ("\(n.name) initial/boundary (\(domain.unit))",n.initial)
        case .source where n.capacity != nil && n.input == nil: return ("\(n.name) input (\(domain.sourceUnit))",n.source)
        case .inputGain where n.input != nil: return ("\(n.name) input gain (×)",n.input!.gain)
        default: throw NetworkError("That parameter is unavailable for \(n.name).")
        }
    }
    func apply(_ value: Double, to p: inout NetworkProject) throws {
        _ = try networkInfo(p)
        if kind == .resistance { p.links[Int(target)!].resistance=value }
        else if let i=p.nodes.firstIndex(where: { $0.id==target }) {
            switch kind {
            case .capacity: guard value>0 else { throw NetworkError("Storage capacity must stay positive.") }; p.nodes[i].capacity=value
            case .initial: p.nodes[i].initial=value
            case .source: p.nodes[i].source=value
            case .inputGain: p.nodes[i].input?.gain=value
            default: throw NetworkError("Unsupported sweep.")
            }
        }
        try p.validate()
    }
    static func choices(_ p: NetworkProject) -> [Self] {
        p.links.indices.map { Self(kind:.resistance,target:String($0)) } +
        p.nodes.flatMap { n in [Kind.capacity,.initial,.source,.inputGain].compactMap { kind in
            let param=Self(kind:kind,target:n.id)
            return (try? param.networkInfo(p)) == nil ? nil : param
        } }
    }
    static func defaults(_ v:Double) -> [Double] { v == 0 ? [0.25,0.5,1] : [v*0.875,v*0.75,v*0.5] }
}

struct SignalSpec: Codable, Equatable, Identifiable {
    let id: String
    let label: String
    let unit: String
}
struct RecordedSignal: Codable {
    let signal: SignalSpec
    let values: [Double]
    var refined: [Double]?
}

extension StudyRobot {
    func sweepChoices() -> [SweepParameter] {
        var result=[SweepParameter(kind:.commandScale,target:"")]
        result += (settings.action_channels ?? []).map { SweepParameter(kind:.jointScale,target:$0.joint) }
        if settings.profile == "panda_tabletop" { result += [.init(kind:.cubeMass,target:""),.init(kind:.cubeFriction,target:"")] }
        else { result.append(.init(kind:.gravity,target:"")); if settings.uses_authored_friction != true { result.append(.init(kind:.friction,target:"")) } }
        return result
    }
    func info(_ p:SweepParameter) throws -> (String,Double) {
        guard sweepChoices().contains(p) else { throw NetworkError("Unsupported robot sweep parameter.") }
        switch p.kind {
        case .commandScale: return ("Command scale (×)",1)
        case .jointScale: return ("\(p.target) command scale (×)",1)
        case .gravity: return ("Gravity (m/s²)",settings.gravity)
        case .friction: return ("Friction coefficient",settings.friction)
        case .cubeMass: return ("Cube mass (kg)",Double(settings.panda_cube_mass_kg ?? 0.1))
        case .cubeFriction: return ("Cube static friction",Double(settings.panda_cube_static_friction ?? 0.7))
        default: throw NetworkError("Unsupported robot parameter.")
        }
    }
    func configured(_ p:SweepParameter,_ value:Double) throws -> NumiRobotProject {
        var copy=settings
        switch p.kind {
        case .commandScale,.jointScale:
            guard (0...1).contains(value) else { throw NetworkError("Use a normalized command scale between zero and one.") }
        case .gravity: copy.gravity=value
        case .friction: copy.friction=value
        case .cubeMass: copy.panda_cube_mass_kg=Float(value)
        case .cubeFriction: copy.panda_cube_static_friction=Float(value)
        default: throw NetworkError("Unsupported robot parameter.")
        }
        guard copy.isValid else { throw NetworkError("The requested physical parameter is outside the importer's supported range.") }
        return copy
    }
    func signals(_ cooked:NumiRobotProject) -> [SignalSpec] {
        var result=[SignalSpec(id:"contact:peak",label:"Peak normal contact force",unit:"N")]
        for ch in cooked.action_channels ?? [] {
            if let unit=ch.position_unit {
                result.append(.init(id:"q:"+ch.joint,label:ch.joint+" position",unit:unit))
                if ch.drive_coordinate != nil { result.append(.init(id:"drive:"+ch.joint,label:ch.joint+" drive effort",unit:unit=="m" ? "N":"N·m")) }
            }
            result.append(.init(id:"u:"+ch.joint,label:ch.joint+" command",unit:"normalized"))
        }
        return result
    }
}

extension DesignStudy {
    func preparedForConfiguration() throws -> Self {
        guard let robot,robot.settings.action_channels?.first?.position_unit == nil else { return self }
        var copy=self
        copy.robot=try robot.makeStudy(channel:channel).robot
        return copy
    }
    mutating func selectPrimary(_ id:String) throws {
        guard id != channel else { return }
        let spec=availableSignals().first(where:{ $0.id==(network==nil ? "q:"+id:id) })
        guard let spec else { throw NetworkError("Unknown primary output.") }
        channel=id;unit=spec.unit
        externalReference=nil;referenceName=nil;referenceSource=nil;measurement=nil;measurementName=nil;measurementSource=nil;thermalFit=nil;runs=[]
        question="How does \(parameter) affect \(spec.label)?"
    }
    func availableParameters() -> [SweepParameter] {
        network.map(SweepParameter.choices) ?? robot?.sweepChoices() ?? []
    }
    func availableSignals() -> [SignalSpec] {
        if let p=network { return p.nodes.map { SignalSpec(id:$0.id,label:$0.name,unit:($0.domain ?? p.domain).unit) } }
        if let robot { return robot.signals(robot.settings) }
        return []
    }
    func configured(parameter p:SweepParameter, signals:[String], alternatives:[Double]?=nil) throws -> Self {
        let meta: (String,Double)
        if let network { meta=try p.networkInfo(network) }
        else if let robot { meta=try robot.info(p) }
        else { throw NetworkError("Missing model.") }
        var copy=self
        copy.version=3;copy.sweep=p;copy.parameter=meta.0;copy.baseline=meta.1
        if p != sweep, question.hasPrefix("How does ") || question.hasPrefix("Which resistance ") || question.hasPrefix("Which command scale ") {
            copy.question="How does \(meta.0) affect \(channel)?"
        }
        copy.selectedSignals=signals
        copy.variants=alternatives ?? (sweep==p ? variants:SweepParameter.defaults(meta.1))
        copy.runs=[]
        return copy
    }
    func upgrading() throws -> Self {
        let p=sweep ?? (network != nil ? SweepParameter(kind:.resistance,target:String(link ?? 0)) : .init(kind:.commandScale,target:""))
        return try configured(parameter:p,signals:selectedSignals ?? [],alternatives:variants)
    }
}

struct InputMapping: Codable {
    var timeZero: StudyTimeZero? = nil
    let target: String
    let csv: String
    let time: String
    let signal: String
    let mode: TimedInput.Mode
    let gain: Double?
}
struct ObservationMapping: Codable {
    var timeZero: StudyTimeZero? = nil
    let target: String
    let csv: String
    let time: String
    let signal: String
    let fromTime: Double?
}
struct ExperimentRecipe: Codable {
    var parameter: SweepParameter
    var alternatives: [Double]
    var outputs: [String]
    var primary: String?
    var observations: [ObservationMapping]?
    var inputs: [InputMapping]?
}

extension NetworkProject {
    mutating func setInput(_ input:TimedInput?, target:String) throws {
        guard let i=nodes.firstIndex(where:{ $0.id==target }) else { throw NetworkError("Unknown network input target \(target).") }
        try input?.validate()
        nodes[i].input=input
        version=nodes.contains(where:{ $0.input != nil }) ? 2:1
    }
}

extension DesignStudy {
    mutating func setInput(_ wave:TimedInput?,target:String) throws {
        var copy=self
        if var p=network {
            try p.setInput(wave,target:target)
            copy.network=p
        } else {
            guard robot?.settings.action_channels?.contains(where:{ $0.joint==target })==true else { throw NetworkError("Unknown actuator "+target) }
            try wave?.validate()
            var map=commands ?? [:]
            map[target]=wave
            copy.commands=map.isEmpty ? nil:map
        }
        copy.externalReference=nil;copy.referenceName=nil;copy.thermalFit=nil
        copy.measurement=nil;copy.measurementName=nil;copy.measurementSource=nil;copy.referenceSource=nil;copy.observations=nil;copy.observationSources=nil;copy.recordingFitEnd=nil
        if let selected=copy.sweep, !copy.availableParameters().contains(selected) {
            let compatible=copy.availableParameters().filter { $0.target==selected.target }
            guard let next=compatible.first(where:{ $0.kind == (wave == nil ? .source:.inputGain) }) ?? compatible.first else {
                throw NetworkError("Choose another sweep parameter before changing this input.")
            }
            self=try copy.configured(parameter:next,signals:selectedSignals ?? [])
        } else { self=try copy.upgrading() }
    }
    static func configuredCommand(_ args:[String]) throws -> Bool {
        guard args.first=="--configure-study" else { return false }
        guard args.count==4 else { throw NetworkError("--configure-study MODEL RECIPE.json OUTPUT.numistudy") }
        let source=URL(fileURLWithPath:args[1]), recipeURL=URL(fileURLWithPath:args[2]), out=URL(fileURLWithPath:args[3])
        guard out.pathExtension.lowercased()=="numistudy",
              ![source,recipeURL].contains(where:{ $0.resolvingSymlinksInPath()==out.resolvingSymlinksInPath() }) else { throw NetworkError("Provide a separate .numistudy output.") }
        let recipe=try JSONDecoder().decode(ExperimentRecipe.self,from:Data(contentsOf:recipeURL))
        var study:Self
        switch source.pathExtension.lowercased() {
        case "numistudy": study=try read(source, workingDocument: out).preparedForConfiguration()
        case "numiproject": study=try StudyRobot(source, workingDocument: out).makeStudy(channel:recipe.primary)
        default: study=try make(NetworkProject.read(source),channel:recipe.primary)
        }
        for item in recipe.inputs ?? [] {
            let url=URL(fileURLWithPath:item.csv,relativeTo:recipeURL.deletingLastPathComponent()).standardizedFileURL
            let mapped=try StudyCSV(url).mapped(time:item.time,signal:item.signal,zero:item.timeZero ?? .recorded,file:url.lastPathComponent)
            let c=mapped.curve
            try study.setInput(TimedInput(time:c.time,value:c.value,mode:item.mode,gain:item.gain ?? 1,name:url.lastPathComponent+" · "+item.signal, source:mapped.source),target:item.target)
        }
        study=try study.configured(parameter:recipe.parameter,signals:recipe.outputs,alternatives:recipe.alternatives)
        if let primary=recipe.primary { try study.selectPrimary(primary) }
        for mapping in recipe.observations ?? [] {
            let file=URL(fileURLWithPath:mapping.csv,relativeTo:recipeURL.deletingLastPathComponent()).standardizedFileURL
            let mapped=try StudyCSV(file).mapped(time:mapping.time,signal:mapping.signal,zero:mapping.timeZero ?? .recorded,file:file.lastPathComponent,allowMissing:true)
            let source=mapped.curve
            let indices=source.time.indices.filter { source.time[$0] >= (mapping.fromTime ?? 0) }
            let curve=StudyCurve(time:indices.map{ source.time[$0] },value:indices.map{ source.value[$0] })
            try curve.validate()
            if study.observations==nil { study.observations=[:] }
            study.observations?[mapping.target]=curve
            var origin=mapped.source; origin.setLoggerReadings(indices.map { mapped.source.loggerReading(at: $0) })
            if study.observationSources == nil { study.observationSources=[:] }
            study.observationSources?[mapping.target]=origin
        }
        try study.execute().save(out)
        return true
    }
}
