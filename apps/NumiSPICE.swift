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
        try model.validate()
        if !uic {
            var dc = model
            dc.steps = 1
            dc.duration = 1
            for i in dc.nodes.indices where dc.nodes[i].capacity != nil { dc.nodes[i].capacity = 0 }
            let equilibrium = try dc.simulate().rows[0]
            for i in model.nodes.indices { model.nodes[i].initial = equilibrium[i] }
        }
        return model
    }
}
