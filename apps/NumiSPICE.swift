import Foundation

// Import passive RC transient decks into the same editable network the GUI runs.
enum NumiSPICE {
    static let extensions = ["cir","sp","net"]
    static func read(_ url: URL) throws -> NetworkProject {
        let lines = try String(contentsOf: url, encoding: .utf8).split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        var names = Set<String>()
        var order = ["0"]
        var fixed = ["0": 0.0], capacity = [String:Double](), initial = [String:Double]()
        var sources = [String:Double](), links = [NetworkProject.Link]()
        var waves: [(id:String, voltage:Bool, sign:Double, pulse:Bool, numbers:[Double], name:String)] = []
        var stop = 0.0, steps = 0, uic = false, ended = false
        for (offset, text) in lines.enumerated().dropFirst() { // The first line is the SPICE title.
            let line = text.prefix(while: { $0 != "$" && $0 != ";" }).lowercased()
            let words = line.split(whereSeparator: \.isWhitespace).map(String.init)
            guard let op = words.first, !op.hasPrefix("*") else { continue }
            func error(_ text: String) -> NetworkError { NetworkError("SPICE line \(offset+1) · \(text)") }
            func number(_ token: String) throws -> Double {
                if let value = Double(token), value.isFinite { return value }
                let scales: [(String,Double)] = [("meg",1e6),("t",1e12),("g",1e9),("k",1e3),("m",1e-3),
                                                  ("u",1e-6),("n",1e-9),("p",1e-12),("f",1e-15)]
                for (suffix, scale) in scales where token.hasSuffix(suffix) {
                    if let v = Double(token.dropLast(suffix.count)), (v*scale).isFinite { return v*scale }
                }
                throw error("Expected a finite number or engineering suffix, found \(token).")
            }
            guard !ended else { throw error("Found content after .end.") }
            if op == ".end", words.count == 1 { ended = true; continue }
            if op == ".tran" {
                guard steps == 0, words.count == 3 || (words.count == 4 && words[3] == "uic") else {
                    throw error("Use one .tran STEP STOP directive, optionally followed by UIC.")
                }
                let step = try number(words[1])
                stop = try number(words[2])
                let count = stop/step
                guard stop > 0, step > 0, count.isFinite, count > 0, count <= 10000 else {
                    throw error("Choose positive times and at most 10,000 timesteps.")
                }
                steps = Int(ceil(count))
                uic = words.count == 4
                continue
            }
            guard let type = op.first, "rcvi".contains(type), words.count >= 4 else {
                throw error("Unsupported statement \(op). Use resistors, grounded capacitors, and independent DC sources.")
            }
            guard names.insert(op).inserted else { throw error("Duplicate element \(op).") }
            let a = words[1] == "gnd" ? "0" : words[1]
            let b = words[2] == "gnd" ? "0" : words[2]
            guard a != b else { throw error("The element needs two different nodes.") }
            for id in [a,b] where !order.contains(id) {
                guard order.count < 64 else { throw error("The network exceeds 64 nodes.") }
                order.append(id)
            }
            switch type {
            case "r":
                guard words.count == 4 else { throw error("Use Rname A B RESISTANCE.") }
                links.append(try .init(from: a, to: b, resistance: number(words[3])))
            case "c":
                guard a == "0" || b == "0", words.count == 4 || (words.count == 5 && words[4].hasPrefix("ic=")) else {
                    throw error("Use Cname NODE 0 CAPACITANCE with optional IC=VOLTAGE.")
                }
                let id = a == "0" ? b : a
                let c = try number(words[3])
                guard c > 0 else { throw error("Capacitance must be positive.") }
                capacity[id, default: 0] += c
                let voltage = words.count == 5 ? try number(String(words[4].dropFirst(3))) * (a == "0" ? -1 : 1) : 0
                if let old = initial[id], old != voltage { throw error("Parallel capacitors specify conflicting initial voltages.") }
                initial[id] = voltage
            default:
                let expr=words.dropFirst(3).joined(separator:" ")
                if expr.hasPrefix("pulse(") || expr.hasPrefix("pwl(") {
                    guard expr.last == ")", let bracket=expr.firstIndex(of:"(") else { throw error("Incomplete source waveform.") }
                    let numbers=try expr[expr.index(after:bracket)..<expr.index(before:expr.endIndex)].split { $0.isWhitespace || $0 == "," }.map { try number(String($0)) }
                    let pulse=expr.hasPrefix("pulse(")
                    guard let first=numbers.first, pulse ? numbers.count==7 : numbers.count>=4 && numbers.count%2==0 else { throw error("Use PULSE(V1 V2 TD TR TF PW PER) or PWL(time value ...).") }
                    if type == "v" {
                        guard a == "0" || b == "0" else { throw error("Voltage sources need a grounded terminal.") }
                        let id=a=="0" ? b:a, sign=a=="0" ? -1.0:1.0
                        guard fixed[id]==nil else { throw error("Multiple voltage sources at \(id).") }
                        fixed[id]=sign*(pulse ? first:numbers[1])
                        waves.append((id,true,sign,pulse,numbers,op))
                    } else {
                        for (id,sign) in [(a,-1.0),(b,1.0)] where id != "0" { waves.append((id,false,sign,pulse,numbers,op)) }
                    }
                    continue
                }
                guard words.count == 4 || (words.count == 5 && words[3] == "dc") else {
                    throw error("Only independent constant DC sources are supported.")
                }
                let value = try number(words.last!)
                if type == "i" {
                    sources[a,default: 0] -= value
                    sources[b,default: 0] += value
                } else {
                    guard a == "0" || b == "0" else { throw error("Voltage sources need one terminal at ground (0).") }
                    let id = a == "0" ? b : a
                    guard fixed[id] == nil else { throw error("Multiple ideal voltage sources at \(id).") }
                    fixed[id] = a == "0" ? -value : value
                }
            }
        }
        guard ended, steps > 0 else { throw NetworkError("The netlist needs a title, .tran analysis, and .end.") }
        let nodes = try order.map { id -> NetworkProject.Node in
            if let v = fixed[id] {
                guard capacity[id] == nil else { throw NetworkError("A capacitor directly across an ideal voltage source is unsupported.") }
                return .init(id: id, name: id, initial: v, source: 0)
            }
            return .init(id: id, name: id, initial: initial[id] ?? 0, capacity: capacity[id] ?? 0, source: sources[id] ?? 0)
        }
        var model = NetworkProject(domain: .electrical, duration: stop, steps: steps, nodes: nodes, links: links)
        for (id, group) in Dictionary(grouping:waves,by: { $0.id }) {
            let voltages=group.filter { $0.voltage }
            // An ideal voltage source fixes this node. Current sources there
            // change supply current, which is outside this nodal voltage model.
            let used=fixed[id] == nil ? group : voltages
            guard !used.isEmpty else { continue }
            let components=try used.map { try waveform($0.numbers,pulse:$0.pulse,stop:stop,scale:$0.sign,name:$0.name) }
            let knots=Set(components.flatMap { $0.time }).sorted()
            guard knots.count<=10001 else { throw NetworkError("Too many waveform knots on "+id) }
            let bias=fixed[id] == nil ? sources[id,default:0]:0
            func value(_ time:Double, left:Bool)->Double {
                components.reduce(bias) { sum,wave in
                    sum+wave.sample(time,before:left,fallback:wave.left?.first ?? wave.value[0])
                }
            }
            try model.setInput(TimedInput(time:knots,value:knots.map { value($0,left:false) },mode:.linear,
                name:used.map { $0.name }.joined(separator:" + "),left:knots.map { value($0,left:true) }),target:id)
        }
        try model.validate()
        if !uic {
            var dc = model
            for i in dc.nodes.indices {
                if let input=dc.nodes[i].input {
                    let v=input.left?.first ?? input.value[0]
                    if dc.nodes[i].capacity == nil { dc.nodes[i].initial=v } else { dc.nodes[i].source=v }
                    dc.nodes[i].input=nil
                }
            }
            dc.version = 1
            dc.steps = 1
            dc.duration = 1
            for i in dc.nodes.indices where dc.nodes[i].capacity != nil { dc.nodes[i].capacity = 0 }
            let equilibrium = try dc.simulate().rows[0]
            for i in model.nodes.indices { model.nodes[i].initial = equilibrium[i] }
        }
        return model
    }
    private static func waveform(_ n:[Double],pulse:Bool,stop:Double,scale:Double,name:String) throws -> TimedInput {
        var times=[Double](), right=[Double](), left=[Double]()
        func point(_ time:Double,_ value:Double) throws {
            let last=times.last
            if pulse,let last,time<last,last-time<=4*last.ulp {
                right[right.count-1]=scale*value
                return
            }
            guard time.isFinite, time>=0, last.map({ $0<=time }) ?? true else { throw NetworkError("Invalid waveform timing for \(name).") }
            if time==times.last { right[right.count-1]=scale*value;return }
            guard times.count<10001 else { throw NetworkError("Waveform \(name) exceeds 10,001 knots.") }
            times.append(time);right.append(value*scale);left.append(value*scale)
        }
        if pulse {
            let (v1,v2,delay,rise,fall,width,period)=(n[0],n[1],n[2],n[3],n[4],n[5],n[6])
            guard delay>=0,rise>=0,fall>=0,width>=0,period>0,rise+width+fall<=period,
                  (stop-delay)/period<10001 else { throw NetworkError("Invalid or excessively long PULSE schedule for \(name).") }
            try point(0,v1)
            var cycle=0
            while true {
                let start=delay+Double(cycle)*period
                if start>stop { break }
                try point(start,v1);try point(start+rise,v2);try point(start+(rise+width),v2);try point(start+(rise+width+fall),v1)
                cycle+=1
            }
        } else {
            if n[0]>0 { try point(0,n[1]) }
            for i in stride(from:0,to:n.count,by:2) { try point(n[i],n[i+1]) }
        }
        let result=TimedInput(time:times,value:right,mode:.linear,name:name,left:left)
        try result.validate();return result
    }

}
