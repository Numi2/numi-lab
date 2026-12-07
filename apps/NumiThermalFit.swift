import Foundation
import CryptoKit

enum StudyTimeZero: String, Codable {
    case recorded, firstReading
}

struct StudyTraceSource: Codable, Equatable {
    let file: String
    let sha256: String
    let timeColumn: String
    let signalColumn: String
    var timeOffset: Double
    var skippedReadings: Int
    /// Present for a recording explicitly selected as the target for every candidate setting.
    var sweepRecordingReadings: Int?
    var timeUnit: String?
    var signalUnit: String?
    var timeZero: StudyTimeZero?
    /// One-based acquisition rows when this sensor did not report on a contiguous set of rows.
    var loggerReadings: [Int]?

    func loggerReading(at index: Int) -> Int {
        loggerReadings?[index] ?? (skippedReadings + index + 1)
    }

    mutating func setLoggerReadings(_ readings: [Int]) {
        skippedReadings = (readings.first ?? 1) - 1
        loggerReadings = readings.enumerated().allSatisfy { $0.element == skippedReadings + $0.offset + 1 } ? nil : readings
    }

    func validate(for curve: StudyCurve) throws {
        guard !file.isEmpty, sha256.count == 64, sha256.allSatisfy({ "0123456789abcdef".contains($0) }),
              !timeColumn.isEmpty, !signalColumn.isEmpty, timeColumn != signalColumn,
              timeOffset.isFinite, (0...10001).contains(skippedReadings),
              skippedReadings + curve.time.count <= 10001, curve.time.allSatisfy({ ($0 + timeOffset).isFinite }) else {
            throw NetworkError("Invalid source information for the recorded trace.")
        }
        if let rows = loggerReadings {
            guard rows.count == curve.time.count, rows.first == skippedReadings + 1,
                  rows.last! <= (sweepRecordingReadings ?? 10001),
                  zip(rows, rows.dropFirst()).allSatisfy({ $0 < $1 }) else {
                throw NetworkError("The saved logger rows do not match the recorded signal.")
            }
        }
        if timeUnit != nil || signalUnit != nil || timeZero != nil {
            guard ["s", "ms"].contains(timeUnit), ["V", "mV", "°C", "K"].contains(signalUnit),
                  let timeZero, timeZero == .firstReading || timeOffset == 0 else {
                throw NetworkError("Invalid logger units or time origin.")
            }
        }
        if let count = sweepRecordingReadings, !(skippedReadings + curve.time.count...10001).contains(count) {
            throw NetworkError("The recording row count does not cover its stored samples.")
        }
    }
}

/// A table read from a logger. Mapping columns is explicit when the file omits units.
struct StudyCSV {
    let headers: [String]
    let data: Data
    private let rows: [[String]]
    let sha256: String

    init(_ url: URL) throws {
        guard let bytes = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize, bytes <= 8 << 20 else {
            throw NetworkError("Choose a CSV file below 8 MiB.")
        }
        try self.init(data: Data(contentsOf: url))
    }
    init(data: Data) throws {
        self.data = data
        guard data.count <= 8 << 20, var text = String(data: data, encoding: .utf8) else {
            throw NetworkError("Choose a UTF-8 CSV file below 8 MiB.")
        }
        if text.first == "\u{feff}" { text.removeFirst() }
        var records = [[String]](), row = [String](), field = ""
        var quoted = false, afterQuote = false
        var cursor = text.makeIterator()
        func finishField() throws {
            guard row.count < 128 else { throw NetworkError("A CSV can contain up to 128 columns.") }
            row.append(field.trimmingCharacters(in: .whitespaces))
            field = ""; afterQuote = false
        }
        func finishRow() throws {
            try finishField()
            if row.count != 1 || !row[0].isEmpty { records.append(row) }
            row = []
            guard records.count <= 10002 else { throw NetworkError("A trace supports up to 10,001 readings.") }
        }
        while let c = cursor.next() {
            if quoted {
                if c == "\"" { quoted = false; afterQuote = true }
                else { field.append(c) }
            } else if c == "," { try finishField() }
            else if c.isNewline { try finishRow() }
            else if c == "\"" && afterQuote { field.append(c); quoted = true; afterQuote = false }
            else if c == "\"" && field.isEmpty { quoted = true }
            else if afterQuote && c.isWhitespace { continue }
            else if afterQuote || c == "\"" { throw NetworkError("Malformed quoted CSV field.") }
            else { field.append(c) }
        }
        guard !quoted else { throw NetworkError("Unclosed quoted CSV field.") }
        if !row.isEmpty || !field.isEmpty || afterQuote { try finishRow() }
        guard let names = records.first, names.count >= 2 else { throw NetworkError("Choose a table with at least two columns.") }
        let named = names.filter { !$0.isEmpty }
        guard Set(named).count == named.count else { throw NetworkError("Use distinct CSV column names.") }
        var used = Set(named)
        headers = names.enumerated().map { i, title in
            if !title.isEmpty { return title }
            var label = "Column \(i + 1)"
            while used.contains(label) { label += " (unnamed)" }
            used.insert(label)
            return label
        }
        sha256 = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        rows = Array(records.dropFirst())
    }

    func readings(in name: String, allowBlank: Bool) throws -> [Double?] {
        guard let index = headers.firstIndex(of: name) else { throw NetworkError("Missing CSV column: " + name) }
        return try rows.enumerated().map { i, row in
            guard row.count == headers.count else { throw NetworkError("Column count changed on CSV row " + String(i + 2) + ".") }
            if allowBlank && row[index].isEmpty { return nil }
            guard let x = Double(row[index]), x.isFinite else {
                throw NetworkError("Invalid value for " + name + " on CSV row " + String(i + 2) + ".")
            }
            return x
        }
    }

    func numericColumn(_ name: String) throws -> [Double] {
        try readings(in: name, allowBlank: false).compactMap { $0 }
    }

    func suggestedSignal(excluding time: Int, unit: String, allowMissing: Bool = false) -> Int {
        let possible = headers.indices.filter { i in
            guard i != time else { return false }
            let cells = rows.compactMap { $0.indices.contains(i) ? $0[i] : nil }
            let readings = allowMissing ? cells.filter { !$0.isEmpty } : cells
            return cells.count == rows.count && !readings.isEmpty && readings.allSatisfy { Double($0)?.isFinite == true }
        }
        return possible.first(where: { headers[$0].contains("(\(unit))") }) ?? possible.first ?? (time == 0 ? 1 : 0)
    }

    func mapped(time: String, signal: String, zero: StudyTimeZero, file: String, allowMissing: Bool = false) throws -> (curve: StudyCurve, source: StudyTraceSource) {
        guard time != signal else { throw NetworkError("Choose different time and signal columns.") }
        let raw = try numericColumn(time), values = try readings(in: signal, allowBlank: allowMissing)
        let offset = zero == .firstReading ? (raw.first ?? 0) : 0
        let times = raw.map { $0 - offset }
        guard times.allSatisfy({ $0.isFinite && $0 >= 0 }), zip(times, times.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw NetworkError("Logger timestamps must increase and fit the selected time origin.")
        }
        let kept = values.indices.filter { values[$0] != nil }
        let result = StudyCurve(time: kept.map { times[$0] }, value: values.compactMap { $0 })
        try result.validate()
        var source = StudyTraceSource(file: file, sha256: sha256, timeColumn: time, signalColumn: signal,
                                      timeOffset: offset, skippedReadings: 0)
        source.setLoggerReadings(kept.map { $0 + 1 })
        return (result, source)
    }

    func curve(time: String, signal: String) throws -> StudyCurve {
        try mapped(time: time, signal: signal, zero: .recorded, file: "").curve
    }
}

struct ThermalFitRecord: Codable {
    let source: String
    let signal: String
    let timeOrigin: Double
    let trainingEnd: Double
    let power: Double
    let training: StudyCurve
    let holdout: StudyCurve
    let control: NetworkProject
    let controlCurve: StudyCurve
    var trainingSource: StudyTraceSource?
    var holdoutSource: StudyTraceSource?

    func validate(_ model: NetworkProject?) throws {
        try training.validate(); try holdout.validate(); try controlCurve.validate(); try control.validate()
        try trainingSource?.validate(for: training); try holdoutSource?.validate(for: holdout)
        guard let model, model.domain == .thermal, control.domain == .thermal,
              control.nodes.first?.id == "sensor", control.duration == model.duration, control.steps == model.steps,
              !source.isEmpty, !signal.isEmpty, training.time.count + holdout.time.count <= 10001,
              training.time.first == 0, training.time.count >= 8,
              timeOrigin.isFinite, trainingEnd.isFinite, training.time.last! <= trainingEnd,
              holdout.time.first! > trainingEnd, holdout.time.last! == model.duration,
              controlCurve.time.first == 0, controlCurve.time.last == model.duration,
              power > 0, power.isFinite else { throw NetworkError("Invalid thermal calibration record.") }
    }

    static func predict(_ model: NetworkProject) throws -> StudyCurve {
        let trace = try model.simulate()
        guard let i = model.nodes.firstIndex(where: { $0.id == "sensor" }) else { throw NetworkError("Missing sensor node.") }
        return StudyCurve(time: trace.rows.indices.map(trace.time), value: trace.rows.map { $0[i] })
    }
    func verifyCalibration(baseline: StudyCurve) throws {
        let models = try ThermalStepFit.models(training:training,signal:signal,power:power,duration:control.duration)
        for (model,saved) in [(control,controlCurve),(models.single,controlCurve),(models.paired,baseline)] {
            let actual = try Self.predict(model)
            guard actual.time == saved.time, zip(actual.value,saved.value).allSatisfy({ abs($0 - $1) <= 1e-8 }) else {
                throw NetworkError("The stored calibration readings did not reproduce the fitted temperatures.")
            }
        }
    }
}

enum ThermalStepFit {
    private struct Parameters {
        var slow: Double
        var fast: Double
        var rise: Double
        var loss: Double
    }

    // Fit the steady rise by linear least squares at each candidate pair of
    // time constants. Only calibration observations enter this search.
    private static func fit(_ data: StudyCurve, twoStates: Bool) throws -> Parameters {
        let span = data.time.last!
        let lo = log(span / 1000), hi = log(span * 10)
        let initial = data.value[0]
        var best = Parameters(slow: 0, fast: 0, rise: 0, loss: .infinity)
        let total = data.value.reduce(0) { $0 + ($1-initial)*($1-initial) }
        func evaluate(_ a: Double, _ b: Double?) {
            guard (lo...hi).contains(a) else { return }
            let slow = exp(a), fast = b.map(exp) ?? 0
            if let b, !(b >= lo && b < a - log(1.05)) { return }
            var xy = 0.0, xx = 0.0
            for (t,y) in zip(data.time,data.value) {
                let x = fast == 0 ? -expm1(-t/slow) :
                    (-slow*expm1(-t/slow) + fast*expm1(-t/fast))/(slow-fast)
                xy += x*(y-initial); xx += x*x
            }
            guard xx > 0, xy > 0 else { return }
            let rise = xy/xx, loss = total - xy*rise
            if loss < best.loss { best = Parameters(slow:slow,fast:fast,rise:rise,loss:loss) }
        }
        let grid = 44, step = (hi-lo)/Double(grid)
        for i in 0...grid {
            let a = lo+Double(i)*step
            if twoStates {
                for j in 0..<i { evaluate(a,lo+Double(j)*step) }
            } else { evaluate(a,nil) }
        }
        guard best.loss.isFinite else { throw NetworkError("The calibration interval must show heating from the initial equilibrium.") }
        var width = step
        for _ in 0..<10 {
            width *= 0.5
            let a = log(best.slow), b = twoStates ? log(best.fast) : 0
            for i in -2...2 {
                if twoStates { for j in -2...2 { evaluate(a+Double(i)*width,b+Double(j)*width) } }
                else { evaluate(a+Double(i)*width,nil) }
            }
        }
        return best
    }

    fileprivate static func models(training train: StudyCurve, signal: String, power: Double, duration: Double) throws -> (single: NetworkProject, paired: NetworkProject) {
        guard train.time.last! / 1000 > 0, (train.time.last! * 10).isFinite else { throw NetworkError("Time scale is out of range.") }
        let one = try fit(train,twoStates:false), two = try fit(train,twoStates:true)
        let ambient = train.value[0]
        func model(_ params: Parameters) -> NetworkProject {
            let resistance = params.rise/power
            var sensor = NetworkProject.Node(id:"sensor",name:"Sensor (\(signal))",initial:ambient,capacity:params.slow/resistance,source:power)
            let fixed = NetworkProject.Node(id:"ambient",name:"Ambient boundary",initial:ambient,source:0)
            var nodes = [sensor,fixed], links = [NetworkProject.Link(from:"sensor",to:"ambient",resistance:resistance)]
            if params.fast > 0 {
                // A positive reciprocal RC realization of the two fitted poles.
                // One temperature channel identifies poles and gain, not unique material capacities.
                let x = sqrt(params.slow)*sqrt(params.fast)
                let z = pow(sqrt(params.slow)-sqrt(params.fast),2)
                sensor.capacity = z/resistance; sensor.source = 0
                let core = NetworkProject.Node(id:"core",name:"Heated body",initial:ambient,capacity:x/resistance,source:power)
                nodes = [sensor,core,fixed]
                links = [.init(from:"core",to:"sensor",resistance:x*resistance/z),
                         .init(from:"core",to:"ambient",resistance:resistance)]
            }
            return NetworkProject(domain:.thermal,duration:duration,steps:3200,nodes:nodes,links:links)
        }
        return (model(one),model(two))
    }

    static func make(raw: StudyCurve, file: String, signal: String, power: Double, cutoff: Double, originSource: StudyTraceSource? = nil) throws -> DesignStudy {
        try raw.validate()
        guard power.isFinite, power > 0, cutoff.isFinite, cutoff > 0 else {
            throw NetworkError("Enter positive watts and a calibration cutoff in elapsed seconds.")
        }
        let origin = raw.time[0], time = raw.time.map { $0-origin }
        let end = time.firstIndex(where: { $0 > cutoff }) ?? time.count
        guard end >= 8, time.count-end >= 2 else { throw NetworkError("Keep at least eight calibration readings and two later test readings.") }
        let train = StudyCurve(time: Array(time[..<end]), value: Array(raw.value[..<end]))
        let test = StudyCurve(time: Array(time[end...]), value: Array(raw.value[end...]))
        let duration = time.last!
        let (control,paired) = try models(training:train,signal:signal,power:power,duration:duration)
        var study = try DesignStudy.make(paired,channel:"sensor")
        study.version = 2
        study.evaluateLimit = false
        let clockOrigin = origin + (originSource?.timeOffset ?? 0)
        func source(for indices: Range<Int>) -> StudyTraceSource? {
            guard var kept = originSource else { return nil }
            let rows = indices.map { kept.loggerReading(at: $0) }
            kept.setLoggerReadings(rows)
            kept.timeOffset = clockOrigin
            return kept
        }
        study.thermalFit = ThermalFitRecord(source:file,signal:signal,timeOrigin:clockOrigin,trainingEnd:cutoff,power:power,
            training:train,holdout:test,control:control,controlCurve:try ThermalFitRecord.predict(control),
            trainingSource: source(for: 0..<end), holdoutSource: source(for: end..<time.count))
        study.question = "How does thermal resistance change the final sensor temperature at \(duration) s?"
        return try study.execute()
    }
}
