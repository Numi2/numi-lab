import Foundation

struct NetworkError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

enum NetworkDomain: String, Codable, CaseIterable {
    case thermal, electrical, electrothermal
    var title: String {
        switch self {
        case .thermal: return "Heat transfer"
        case .electrical: return "RC circuit"
        case .electrothermal: return "Circuit with heating"
        }
    }
    var quantity: String { self == .thermal ? "Temperature" : "Voltage" }
    var unit: String { self == .thermal ? "°C" : "V" }
    var capacityUnit: String { self == .thermal ? "J/K" : "F" }
    var sourceUnit: String { self == .thermal ? "W" : "A" }
    var resistanceUnit: String { self == .thermal ? "K/W" : "Ω" }
}

struct NetworkProject: Codable, Equatable {
    struct Node: Codable, Equatable, Identifiable {
        var id: String
        var name: String
        var initial: Double
        // A missing capacity denotes an ideal fixed-temperature or fixed-voltage boundary.
        var capacity: Double?
        var source: Double
        var domain: NetworkDomain? = nil
        var input: TimedInput? = nil
    }
    struct Link: Codable, Equatable {
        var from: String
        var to: String
        var resistance: Double
        var heatNode: String? = nil
    }
    var version = 1
    var domain: NetworkDomain
    var duration: Double
    var steps: Int
    var nodes: [Node]
    var links: [Link]

    static func example(_ domain: NetworkDomain) -> Self {
        if domain == .electrothermal {
            return Self(domain: domain, duration: 200, steps: 1000,
                        nodes: [Node(id: "supply", name: "Supply", initial: 12, source: 0, domain: .electrical),
                                Node(id: "return", name: "Ground", initial: 0, source: 0, domain: .electrical),
                                Node(id: "heater", name: "Heater", initial: 20, capacity: 20, source: 0, domain: .thermal),
                                Node(id: "air", name: "Ambient", initial: 20, source: 0, domain: .thermal)],
                        links: [Link(from: "supply", to: "return", resistance: 12, heatNode: "heater"),
                                Link(from: "heater", to: "air", resistance: 2)])
        }
        let heat = domain == .thermal
        return Self(domain: domain, duration: heat ? 300 : 0.5, steps: 500,
                    nodes: [Node(id: "load", name: heat ? "Aluminium block" : "Capacitor", initial: heat ? 80 : 0,
                                 capacity: heat ? 100 : 0.0001, source: 0),
                            Node(id: "boundary", name: heat ? "Ambient" : "Supply", initial: heat ? 20 : 5,
                                 capacity: nil, source: 0)],
                    links: [Link(from: "load", to: "boundary", resistance: heat ? 1 : 1000)])
    }

    func validate() throws {
        guard version == (nodes.contains(where:{ $0.input != nil }) ? 2:1) else { throw NetworkError("This project needs a different network format version.") }
        guard (1...64).contains(nodes.count), links.count <= 512 else {
            throw NetworkError("Use 1–64 nodes and up to 512 connections.")
        }
        guard duration.isFinite, duration > 0, (1...10000).contains(steps),
              duration / Double(steps) > 0 else { throw NetworkError("Use a positive duration and 1–10,000 steps.") }
        let ids = Set(nodes.map(\.id))
        guard ids.count == nodes.count else { throw NetworkError("Each node needs a unique ID.") }
        for node in nodes {
            try node.input?.validate()
            let name = node.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !node.id.isEmpty, !name.isEmpty, !node.name.contains(where: \.isNewline),
                  node.initial.isFinite, node.source.isFinite else {
                throw NetworkError("Each node needs a name and finite initial and source values.")
            }
            guard (domain == .electrothermal ? node.domain == .thermal || node.domain == .electrical :
                   node.domain == nil || node.domain == domain) else { throw NetworkError("Choose a valid domain for each node.") }
            if let capacity = node.capacity {
                guard capacity.isFinite && capacity >= 0 else { throw NetworkError("Capacity at \(node.name) must be zero or positive.") }
            } else if node.source != 0 { throw NetworkError("A fixed node cannot also inject a source.") }
        }
        guard Set(nodes.map(\.name)).count == nodes.count else { throw NetworkError("Give each node a distinct name.") }
        let byID = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) })
        for link in links {
            guard ids.contains(link.from), ids.contains(link.to), link.from != link.to,
                  link.resistance.isFinite, link.resistance > 0 else {
                throw NetworkError("Each resistance must be positive and connect two different existing nodes.")
            }
            guard byID[link.from]?.domain == byID[link.to]?.domain ||
                  domain != .electrothermal else { throw NetworkError("A resistance connects nodes of the same domain.") }
            if let target = link.heatNode {
                guard domain == .electrothermal, byID[link.from]?.domain == .electrical,
                      let body = byID[target], body.domain == .thermal, body.capacity != nil else {
                    throw NetworkError("Route resistor heating to a thermal storage node or junction.")
                }
            }
        }
        // A purely algebraic island has no absolute potential unless anchored.
        var anchored = Set(nodes.filter { $0.capacity != 0 }.map(\.id))
        while true {
            let before = anchored.count
            for link in links where anchored.contains(link.from) || anchored.contains(link.to) {
                anchored.insert(link.from); anchored.insert(link.to)
            }
            if before == anchored.count { break }
        }
        guard anchored.count == nodes.count else { throw NetworkError("Connect every zero-capacity junction to storage or a fixed boundary.") }
    }

    static func read(_ url: URL) throws -> Self {
        try NetworkDocument.read(url).model
    }

    func save(_ url: URL) throws {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: url, options: .atomic)
    }

    // Backward Euler for C dx/dt = source - Lx. Eliminate fixed boundaries and
    // factor the symmetric positive-definite dynamic block once per experiment.
    func simulate() throws -> NetworkTrace {
        try validate()
        let byID = Dictionary(uniqueKeysWithValues: nodes.enumerated().map { ($1.id, $0) })
        let dt = duration / Double(steps)
        let heaters = links.compactMap { link -> (a: Int, b: Int, target: Int, resistance: Double)? in
            guard let target = link.heatNode else { return nil }
            return (byID[link.from]!, byID[link.to]!, byID[target]!, link.resistance)
        }
        func blocks(_ h: Double, junctionsOnly: Bool = false) throws -> [NetworkBlock] {
            try [NetworkDomain.electrical, .thermal].map { kind in
                let variables = nodes.indices.filter { i in
                    (nodes[i].domain ?? domain) == kind && nodes[i].capacity != nil &&
                    (!junctionsOnly || nodes[i].capacity == 0)
                }
                return try NetworkBlock(self,variables,byID,h)
            }
        }
        let advance = try blocks(dt)
        // A fixed model's left-hand matrix depends only on the exact substep length.
        // Keep the usual grid factor and a bounded set for splits at input events.
        var splitFactors: [(interval: Double, blocks: [NetworkBlock])] = []
        var nextSlot = 0, matrixBuilds = 1
        func factors(for h: Double) throws -> [NetworkBlock] {
            if h == dt { return advance }
            if let hit = splitFactors.first(where: { $0.interval == h }) { return hit.blocks }
            let result = try blocks(h)
            matrixBuilds += 1
            if splitFactors.count < 8 {
                splitFactors.append((h, result))
            } else {
                splitFactors[nextSlot] = (h, result)
                nextSlot = (nextSlot + 1) % splitFactors.count
            }
            return result
        }
        let scheduled = nodes.indices.filter { nodes[$0].input != nil }
        let events = Set(scheduled.flatMap { nodes[$0].input!.events }.filter { $0 > 0 && $0 <= duration }).sorted()
        guard events.count <= 100000 else { throw NetworkError("Use up to 100,000 distinct input knots per experiment.") }
        var diagnostics = SolveDiagnostics(solver:"Backward Euler / Cholesky",steps:0,minimumStep:.infinity,maximumStep:0,
                                           inputEvents:events.count,maximumRelativeResidual:0)
        var residual = 0.0, state = nodes.map(\.initial), sources = nodes.map(\.source)
        var added = Array(repeating:0.0,count:nodes.count)
        func inputs(_ time:Double, before:Bool) {
            for i in scheduled {
                let n=nodes[i], fixed=n.capacity == nil
                let v=n.input!.sample(time,before:before,fallback:fixed ? n.initial : n.source)
                if fixed { state[i]=v } else { sources[i]=v }
            }
        }
        func step(_ blocks:[NetworkBlock]) throws {
            try blocks[0].solve(state:&state,sources:sources,added:added,residual:&residual)
            for (_,_,target,_) in heaters { added[target]=0 }
            for (a,b,target,r) in heaters {
                let voltage=state[a]-state[b]; added[target] += (voltage/r)*voltage
            }
            try blocks[1].solve(state:&state,sources:sources,added:added,residual:&residual)
        }
        let algebraic = nodes.contains { $0.capacity == 0 } ? try blocks(dt,junctionsOnly:true) : []
        inputs(0,before:false)
        if !algebraic.isEmpty { try step(algebraic) }
        var rows = [state], cursor=0
        rows.reserveCapacity(steps+1)
        for i in 0..<steps {
            let start=duration*(Double(i)/Double(steps)), end=duration*(Double(i+1)/Double(steps))
            var from=start
            func advanceTo(_ to:Double, whole:Bool) throws {
                let h=whole ? dt : to-from
                guard h>0 else { return }
                inputs(to,before:true)
                try step(factors(for: h))
                diagnostics.steps += 1
                diagnostics.minimumStep=min(diagnostics.minimumStep,h); diagnostics.maximumStep=max(diagnostics.maximumStep,h)
                from=to
            }
            while cursor<events.count && events[cursor]<=end {
                let event=events[cursor];cursor += 1
                try advanceTo(event,whole:from==start && event==end)
                inputs(event,before:false)
                if !algebraic.isEmpty { try step(algebraic) }
            }
            if from<end { try advanceTo(end,whole:from==start) }
            rows.append(state)
        }
        diagnostics.stepMatrixBuilds = matrixBuilds
        diagnostics.cachedSplitStepSizes = splitFactors.count
        diagnostics.maximumRelativeResidual=residual
        return NetworkTrace(project:self,rows:rows,diagnostics:diagnostics)
    }
}

private struct NetworkBlock {
    let indices: [Int]
    let capacity: [Double]
    let factor: [Double]
    let coefficients: [Double]
    private struct Entry {
        let column: Int
        let weight: Double
    }
    private struct SparseRows {
        let lower: [[Entry]]
        let upper: [[Entry]]
        let residual: [[Entry]]

        init?(factor: [Double], original: [Double], size: Int) {
            guard size >= 8 else { return nil }
            var terms = 0
            for i in 0..<size {
                for j in 0..<i where factor[i*size+j] != 0 { terms += 1 }
            }
            let sparseFactor = terms * 4 < size * (size-1)
            let sparseResidual = original.reduce(0) { $0 + ($1 == 0 ? 0 : 1) } * 2 < size * size
            guard sparseFactor || sparseResidual else { return nil }
            var lower = Array(repeating: [Entry](), count: sparseFactor ? size : 0)
            var upper = lower
            var residual = Array(repeating: [Entry](), count: sparseResidual ? size : 0)
            // Use actual factor entries, including fill-in. Preserve the dense summation order.
            for i in 0..<size {
                if sparseFactor {
                    for j in 0..<i where factor[i*size+j] != 0 {
                        let weight = factor[i*size+j]
                        lower[i].append(Entry(column: j, weight: weight))
                        upper[j].append(Entry(column: i, weight: weight))
                    }
                }
                if sparseResidual {
                    for j in 0..<size where original[i*size+j] != 0 {
                        residual[i].append(Entry(column: j, weight: original[i*size+j]))
                    }
                }
            }
            self.lower = lower; self.upper = upper; self.residual = residual
        }
    }
    private let sparse: SparseRows?
    let boundaries: [(row: Int, node: Int, weight: Double)]
    let dt: Double

    init(_ model: NetworkProject, _ indices: [Int], _ byID: [String:Int], _ dt: Double) throws {
        self.indices = indices
        self.dt = dt
        let n = indices.count
        capacity = indices.map { model.nodes[$0].capacity! }

        let variable = Dictionary(uniqueKeysWithValues: indices.enumerated().map { ($1, $0) })
        var matrix = Array(repeating: 0.0, count: n*n)
        var fixed: [(Int, Int, Double)] = []
        for i in 0..<n { matrix[i*n+i] = capacity[i] }
        for link in model.links {
            let a = byID[link.from]!, b = byID[link.to]!
            let weight = dt / link.resistance
            for (here,there) in [(a,b),(b,a)] {
                guard let i = variable[here] else { continue }
                matrix[i*n+i] += weight
                if let j = variable[there] { matrix[i*n+j] -= weight }
                else { fixed.append((i,there,weight)) }
            }
        }
        coefficients=matrix
        for i in 0..<n {
            for j in 0...i {
                var value = matrix[i*n+j]
                for k in 0..<j { value -= matrix[i*n+k] * matrix[j*n+k] }
                if i == j {
                    guard value > 0 && value.isFinite else { throw NetworkError("These parameters exceed numerical precision. Check capacities, resistances, and timestep.") }
                    matrix[i*n+i] = value.squareRoot()
                } else { matrix[i*n+j] = value / matrix[j*n+j] }
            }
        }
        factor = matrix
        sparse = SparseRows(factor: matrix, original: coefficients, size: n)
        boundaries = fixed
    }

    func solve(state: inout [Double], sources: [Double], added: [Double], residual: inout Double) throws {
        let n = indices.count
        guard n > 0 else { return }
        var rhs = indices.enumerated().map { i, node in capacity[i] * state[node] + dt * (sources[node] + added[node]) }
        for (row,node,weight) in boundaries { rhs[row] += weight * state[node] }
        let original=rhs
        for i in 0..<n {
            if let sparse, !sparse.lower.isEmpty {
                for entry in sparse.lower[i] { rhs[i] -= entry.weight * rhs[entry.column] }
            } else {
                for j in 0..<i { rhs[i] -= factor[i*n+j] * rhs[j] }
            }
            rhs[i] /= factor[i*n+i]
        }
        for i in (0..<n).reversed() {
            if let sparse, !sparse.upper.isEmpty {
                for entry in sparse.upper[i] { rhs[i] -= entry.weight * rhs[entry.column] }
            } else {
                for j in (i+1)..<n { rhs[i] -= factor[j*n+i] * rhs[j] }
            }
            rhs[i] /= factor[i*n+i]
            guard rhs[i].isFinite else { throw NetworkError("The calculated state exceeded numerical range.") }
            state[indices[i]] = rhs[i]
        }
        for i in 0..<n {
            var delta = -original[i], scale = abs(original[i])
            if let sparse, !sparse.residual.isEmpty {
                for entry in sparse.residual[i] {
                    let term = entry.weight * rhs[entry.column]
                    delta += term; scale += abs(term)
                }
            } else {
                for j in 0..<n { let term=coefficients[i*n+j]*rhs[j]; delta+=term;scale+=abs(term) }
            }
            if scale>0 { residual=max(residual,abs(delta)/scale) }
        }
    }
}

struct NetworkTrace {
    let project: NetworkProject
    let rows: [[Double]]
    let diagnostics: SolveDiagnostics
    func time(_ index: Int) -> Double { project.duration * (Double(index) / Double(project.steps)) }
    var csv: String {
        let labels = project.nodes.map { node in
            "\"" + node.name.replacingOccurrences(of: "\"", with: "\"\"") + " (" + (node.domain ?? project.domain).unit + ")\""
        }
        var data = (["time (s)"] + labels).joined(separator: ",") + "\n"
        for (i,row) in rows.enumerated() {
            data += ([String(time(i))] + row.map { String($0) }).joined(separator: ",") + "\n"
        }
        return data
    }
    func verify(_ url: URL) throws {
        let actual = csv.split(separator: "\n", omittingEmptySubsequences: false)
        let saved = try String(contentsOf: url, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false)
        guard actual.count == saved.count else { throw NetworkError("Replay row count differs.") }
        if let i = actual.indices.first(where: { actual[$0] != saved[$0] }) {
            throw NetworkError(i == 0 ? "Replay channel names or units differ." : "Replay differs at sample \(i-1).")
        }
    }

    static func command(_ args: [String]) throws -> Bool {
        if args.first == "--export-network-recording" {
            guard args.count == 3 else { throw NetworkError("--export-network-recording PROJECT OUTPUT.csv") }
            let project = URL(fileURLWithPath: args[1]), dest = URL(fileURLWithPath: args[2])
            guard dest.pathExtension.lowercased() == "csv",
                  dest.resolvingSymlinksInPath().standardizedFileURL != project.resolvingSymlinksInPath().standardizedFileURL else {
                throw NetworkError("Choose a separate CSV output.")
            }
            guard let recording = try NetworkDocument.read(project).recording else { throw NetworkError("This network has no saved recording.") }
            try recording.export(to: dest)
            return true
        }
        if args.first == "--attach-network-recording" {
            let setupFile = args.firstIndex(of: "--mapping").flatMap { args.indices.contains($0+1) ? URL(fileURLWithPath: args[$0+1]) : nil }
            var args = args
            let mapping = try NetworkMeasurement.Mapping.takingOption(from: &args)
            guard args.count == 4 else { throw NetworkError("--attach-network-recording PROJECT CSV OUTPUT.numinet [--mapping SETUP]") }
            let paths = args.dropFirst().map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().standardizedFileURL }
            let dest = paths[2]
            guard dest.pathExtension.lowercased() == "numinet", !paths.prefix(2).contains(dest),
                  dest != setupFile?.resolvingSymlinksInPath().standardizedFileURL else {
                throw NetworkError("Choose a separate .numinet output for the measured experiment.")
            }
            let model = try NetworkProject.read(paths[0])
            let input = try NetworkMeasurement.Input(paths[1], mapping: mapping)
            let measured = try NetworkMeasurement(trace: model.simulate(), input: input)
            try NetworkDocument(model: model, recording: .init(input, mapping: measured.report.mapping)).save(dest)
            return true
        }
        if args.first == "--compare-network", args.count == 2 {
            let doc = try NetworkDocument.read(URL(fileURLWithPath: args[1]))
            guard let recording = doc.recording else { throw NetworkError("Select a sensor CSV or open a network with a saved recording.") }
            let measured = try NetworkMeasurement(trace: doc.model.simulate(), input: recording.input())
            print(String(decoding: try measured.report.json(), as: UTF8.self))
            return true
        }
        if args.first == "--network-diagnostics" {
            guard args.count == 2 else { throw NetworkError("--network-diagnostics PROJECT") }
            let model = try NetworkProject.read(URL(fileURLWithPath: args[1]))
            let diagnostics = try model.simulate().diagnostics
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(diagnostics), as: UTF8.self))
            return true
        }
        guard let kind = args.first, ["--new-network","--run-network","--verify-network","--compare-network"].contains(kind) else { return false }
        var args = args
        let mapping = kind == "--compare-network" ? try NetworkMeasurement.Mapping.takingOption(from: &args) : nil
        guard args.count == 3 else { throw NetworkError("Use --new-network thermal|electrical|electrothermal PROJECT or --run-network/--verify-network/--compare-network PROJECT CSV.") }
        let output = URL(fileURLWithPath: args[2])
        if kind == "--new-network" {
            guard let domain = NetworkDomain(rawValue: args[1]) else { throw NetworkError("Choose thermal, electrical, or electrothermal.") }
            try NetworkProject.example(domain).save(output)
        } else {
            let input = URL(fileURLWithPath: args[1])
            guard input.resolvingSymlinksInPath().standardizedFileURL != output.resolvingSymlinksInPath().standardizedFileURL else {
                throw NetworkError("Choose separate project and trace paths.")
            }
            let trace = try NetworkProject.read(input).simulate()
            if kind == "--compare-network" {
                let result = try NetworkMeasurement(trace: trace, url: output, mapping: mapping)
                print(String(decoding: try result.report.json(), as: UTF8.self))
                return true
            }
            if kind == "--run-network" { try trace.csv.write(to: output, atomically: true, encoding: .utf8) }
            else { try trace.verify(output) }
            print("\(kind == "--run-network" ? "Simulated" : "Verified") \(trace.rows.count) samples, \(trace.project.nodes.count) nodes.")
        }
        return true
    }
}
