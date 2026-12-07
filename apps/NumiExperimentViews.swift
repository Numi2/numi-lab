import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

@MainActor enum InputPanel {
    static func pick(unit:String,target:String) throws -> TimedInput? {
        let open=NSOpenPanel();open.allowedContentTypes=[.commaSeparatedText];open.title="Import input for "+target
        guard open.runModal() == .OK,let url=open.url else { return nil }
        let csv=try StudyCSV(url), a=NSAlert(), time=NSPopUpButton(), signal=NSPopUpButton(), mode=NSPopUpButton(), gain=NSTextField(string:"1")
        for menu in [time,signal] { menu.addItems(withTitles:csv.headers) }
        let ti=csv.headers.firstIndex { ["time","time (s)","time_s","t","seconds"].contains($0.lowercased()) } ?? 0
        time.selectItem(at:ti);signal.selectItem(at:csv.suggestedSignal(excluding:ti,unit:unit))
        let origin = NSPopUpButton()
        origin.addItems(withTitles:["Use recorded seconds", "Start at the first reading"])
        if (try? csv.numericColumn(csv.headers[ti]).first).map({ $0 < 0 }) == true { origin.selectItem(at:1) }
        mode.addItems(withTitles:["Hold until next sample","Linear interpolation"])
        a.messageText="Map recorded commands to "+target
        a.informativeText="Use seconds from the start of the run. Multiply the recorded values by the gain to obtain \(unit)."
        let grid=NSGridView(views:[[NSTextField(labelWithString:"Time (s)"),time],[NSTextField(labelWithString:"Command column"),signal],
            [NSTextField(labelWithString:"Time origin"),origin], [NSTextField(labelWithString:"Between samples"),mode],[NSTextField(labelWithString:"Gain to \(unit)"),gain]])
        grid.column(at:1).width=195;grid.frame.size=grid.fittingSize;a.accessoryView=grid
        a.addButton(withTitle:"Use input");a.addButton(withTitle:"Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return nil }
        guard let multiplier=Double(gain.stringValue),multiplier.isFinite,let t=time.titleOfSelectedItem,let y=signal.titleOfSelectedItem else { throw NetworkError("Enter a finite input gain.") }
        let mapped=try csv.mapped(time:t,signal:y,zero:origin.indexOfSelectedItem == 1 ? .firstReading:.recorded,file:url.lastPathComponent)
        let c=mapped.curve
        let input=TimedInput(time:c.time,value:c.value,mode:mode.indexOfSelectedItem==0 ? .hold:.linear,gain:multiplier,name:url.lastPathComponent+" · "+y,source:mapped.source)
        try input.validate();return input
    }
}

func chartSampleIndices(_ values:[Double])->[Int] {
    guard !values.isEmpty else { return [] }
        let width=max(1,(values.count+249)/250)
        if width==1 { return Array(values.indices) }
        var chosen=Set([0,values.count-1])
        for start in stride(from:0,to:values.count,by:width) {
            let range=start..<min(start+width,values.count)
            if let lo=range.min(by:{ values[$0]<values[$1] }),let hi=range.max(by:{ values[$0]<values[$1] }) { chosen.insert(lo);chosen.insert(hi) }
        }
        return chosen.sorted()
    }

struct SynchronizedPlots: View {
    let time:[Double]
    let signals:[RecordedSignal]
    @Binding var sample:Int
    var observations:[String:StudyCurve]=[:]
    var policy: (String) -> StudySamplingPolicy = { _ in .linear }
    var summaries: [String: StudyErrorSummary] = [:]
    var inspectionRequest = 0
    private var index:Int { min(max(0,sample),time.count-1) }

    var body:some View {
        VStack(alignment:.leading) {
            if time.count>=2 {
                Slider(value:Binding(get:{ Double(index) },set:{ sample=Int($0.rounded()) }),in:0...Double(time.count-1),step:1).accessibilityLabel("Shared time cursor")
                Text("Time \(time[index].formatted()) s").monospacedDigit()
                ScrollView {
                    VStack(alignment:.leading,spacing:10) {
                        ForEach(signals,id:\.signal.id) { series in
                            let y=series.values
                            if y.count==time.count {
                                Text("\(series.signal.label)   \(y[index].formatted(.number.precision(.significantDigits(1...7)))) \(series.signal.unit)")
                                    .font(.callout).monospacedDigit()
                                let observed=observations[series.signal.id]
                                Chart {
                                    ForEach(chartSampleIndices(y),id:\.self) { i in LineMark(x:.value("Time (s)",time[i]),y:.value(series.signal.unit,y[i]),series:.value("Series","Simulation")).foregroundStyle(.blue) }
                                    if let measured=observed {
                                        ForEach(chartSampleIndices(measured.value),id:\.self) { i in
                                            PointMark(x:.value("Observed time",measured.time[i]),y:.value(series.signal.unit,measured.value[i]))
                                                .foregroundStyle(.orange).symbolSize(9)
                                        }
                                    }
                                    RuleMark(x:.value("Cursor",time[index])).lineStyle(StrokeStyle(dash:[3])).foregroundStyle(.secondary)
                                }.chartXScale(domain:time[0]...time[time.count-1]).chartXAxisLabel("Time (s)").frame(height:112)
                                if let observed,let error=summaries[series.signal.id] ?? (try? StudyCurve(time:time,value:y).aligned(to:observed, using:policy(series.signal.id), visit:{ _ in })) {
                                    Text("Orange points · \(error.count) observations · RMS \(error.rms.formatted()) \(series.signal.unit) · maximum \(error.maximum.formatted()) \(series.signal.unit)").font(.caption)
                                }
                            }
                        }
                    }
                }.id(inspectionRequest)
            }
        }
    }
}

struct NetworkSignalsView: View {
    let trace:NetworkTrace
    let primary:Int
    @Binding var sample:Int
    var observations: [String:StudyCurve] = [:]
    var summaries: [String: StudyErrorSummary] = [:]
    var inspectionRequest = 0
    @State private var selection:Set<String>?
    var body:some View {
        let nodes=trace.project.nodes
        let remaining = nodes.indices.filter { $0 != primary }
        let measured = remaining.filter { observations[nodes[$0].id] != nil }
        let order = [primary] + measured + remaining.filter { observations[nodes[$0].id] == nil }
        let defaults = observations.isEmpty ? order.filter { $0 == primary || nodes[$0].capacity != nil }
                                             : [primary] + measured
        let ids = selection ?? Set(defaults.prefix(3).map { nodes[$0].id })
        Menu("Inspect signals (\(ids.count))") {
            ForEach(nodes) { n in Toggle(n.name,isOn:Binding(get:{ ids.contains(n.id) },set:{ enabled in
                var copy=ids;if enabled { copy.insert(n.id) } else { copy.remove(n.id) };selection=copy
            })) }
        }
        let data = order.compactMap { i -> RecordedSignal? in
            let n = nodes[i]
            guard ids.contains(n.id) else { return nil }
            return RecordedSignal(signal:.init(id:n.id,label:n.name,unit:(n.domain ?? trace.project.domain).unit),values:trace.rows.map { $0[i] })
        }
        SynchronizedPlots(time:trace.rows.indices.map(trace.time),signals:data,sample:$sample,
                          observations:observations, policy:trace.project.samplingPolicy(for:), summaries:summaries, inspectionRequest:inspectionRequest)
            .onChange(of: inspectionRequest) { _,_ in
                if var shown = selection {
                    shown.insert(nodes[primary].id)
                    selection = shown
                }
            }
    }
}

struct StudyRunInspector: View {
    let study:DesignStudy
    @State private var run=0
    @State private var sample=0
    @Environment(\.dismiss) var dismiss
    var body:some View {
        VStack(alignment:.leading,spacing:10) {
            HStack {
                Picker("Design",selection:$run) { ForEach(study.runs.indices,id:\.self) { i in Text("\(i==0 ? "Baseline" : "Variant") · \(study.runs[i].setting.formatted())").tag(i) } }
                Button("Done") { dismiss() }
            }
            if study.runs.indices.contains(run) {
                let result=study.runs[run]
                let primary=RecordedSignal(signal:.init(id:study.network == nil ? "q:"+study.channel:study.channel,label:study.channel,unit:study.unit),values:result.curve.value)
                SynchronizedPlots(time:result.curve.time,signals:[primary]+(result.signals ?? []).filter { $0.signal.id != study.channel && $0.signal.id != "q:"+study.channel },sample:$sample,observations:(study.observations ?? [:]).filter { run == 0 || study.observationSources?[$0.key]?.sweepRecordingReadings != nil }, policy:study.samplingPolicy(for:))
                Text(result.diagnostics?.summary ?? result.solver).textSelection(.enabled)
                if let fine=result.refined,let change=try? fine.difference(from:result.curve) {
                    Text("Half-step maximum change · \(change.maximum.formatted()) \(study.unit)").font(.caption)
                } else { Text("Timestep refinement unavailable at this setting.").font(.caption) }
                DisclosureGroup("Signal refinement details") {
                    ScrollView {
                ForEach(result.signals ?? [],id:\.signal.id) { s in
                    if let fine=result.refined,let values=s.refined,
                       let diff=try? StudyCurve(time:fine.time,value:values).difference(from:.init(time:result.curve.time,value:s.values)) {
                        Text("\(s.signal.label) · half-step max Δ \(diff.maximum.formatted()) \(s.signal.unit)").font(.caption)
                    }
                }
                    }.frame(maxHeight:120)
                }
            }
        }.padding(18).frame(minWidth:600,minHeight:480)
    }
}

struct ExperimentSetupView:View {
    @State private var working:DesignStudy
    @State private var parameter:SweepParameter
    @State private var alternatives:String
    @State private var selected:Set<String>
    @State private var primary:String
    @State private var error=""
    let apply:(DesignStudy)->Void
    @Environment(\.dismiss) var dismiss
    init(_ study:DesignStudy,apply:@escaping (DesignStudy)->Void) {
        self.apply=apply
        _working=State(initialValue:study)
        let param=study.sweep ?? (study.network != nil ? .init(kind:.resistance,target:String(study.link ?? 0)):.init(kind:.commandScale,target:""))
        _parameter=State(initialValue:param);_selected=State(initialValue:Set(study.selectedSignals ?? []))
        _alternatives=State(initialValue:study.variants.map{ String($0) }.joined(separator:", "));_primary=State(initialValue:study.channel)
    }
    private func label(_ p:SweepParameter)->String {
        (try? working.network.flatMap { try p.networkInfo($0).0 }) ?? (try? working.robot?.info(p).0) ?? p.kind.rawValue
    }
    private var targets:[(String,String,String)] {
        if let p=working.network { return p.nodes.map { n in let d=n.domain ?? p.domain;return (n.id,n.name,n.capacity==nil ? d.unit:d.sourceUnit) } }
        return (working.robot?.settings.action_channels ?? []).map { ($0.joint,$0.joint,"normalized") }
    }
    private func wave(_ id:String)->TimedInput? { working.network?.nodes.first(where:{ $0.id==id })?.input ?? working.commands?[id] }
    var body:some View {
        VStack(alignment:.leading) {
            Text("Configure experiment").font(.title2.bold())
            ScrollView {
                VStack(alignment:.leading,spacing:10) {
                    Text("Recorded inputs").font(.headline)
                    ForEach(targets.indices,id:\.self) { i in
                        let (id,name,unit)=targets[i]
                        HStack {
                            Text("\(name) (\(unit))");Spacer()
                            if let w=wave(id) { Text("\(w.name) · ×\(w.gain.formatted())").font(.caption)
                                Button("Remove") { changeInput(nil,id) }
                            }
                            Button("Map CSV…") { do { if let w=try InputPanel.pick(unit:unit,target:name) { changeInput(w,id) } } catch { self.error=error.localizedDescription } }
                        }
                    }
                    Divider()
                    Picker("Sweep parameter",selection:$parameter) {
                        ForEach(working.availableParameters(),id:\.self) { p in Text(label(p)).tag(p) }
                    }.onChange(of:parameter){ _,p in
                        if let s=try? working.configured(parameter:p,signals:[]) { alternatives=s.variants.map { String($0) }.joined(separator:", ") }
                    }
                    TextField("Alternative settings separated by commas",text:$alternatives)
                    let available=working.availableSignals()
                    Picker("Primary output",selection:$primary) {
                        if working.network != nil { ForEach(available) { s in Text(s.label).tag(s.id) } }
                        else { ForEach(working.robot?.settings.action_channels ?? [],id:\.joint) { c in Text(c.joint).tag(c.joint) } }
                    }
                    Text("Additional synchronized signals").font(.headline)
                    ForEach(available) { spec in
                        HStack {
                            Toggle("\(spec.label) (\(spec.unit))",isOn:Binding(get:{ selected.contains(spec.id) },set:{ on in
                                if on { selected.insert(spec.id) } else { selected.remove(spec.id) }
                            }))
                            Spacer()
                            if working.observations?[spec.id] != nil {
                                Button("Remove data") { working.observations?.removeValue(forKey:spec.id); working.observationSources?.removeValue(forKey:spec.id); if !working.hasRecordingSweep { working.recordingFitEnd = nil } }
                            }
                            Button("Add measured CSV…") { addMeasurement(spec) }
                        }
                    }
                }
            }
            if !error.isEmpty { Text(error).foregroundStyle(.red) }
            HStack { Spacer();Button("Cancel") { dismiss() };Button("Apply") {
                do {
                    let nums=try alternatives.split(separator:",",omittingEmptySubsequences:false).map { part -> Double in
                        guard let d=Double(part.trimmingCharacters(in:.whitespaces)),d.isFinite else { throw NetworkError("Enter finite alternatives separated by commas.") };return d
                    }
                    var s=try working.configured(parameter:parameter,signals:selected.sorted(),alternatives:nums)
                    try s.selectPrimary(primary);try s.validate();apply(s);dismiss()
                } catch { self.error=error.localizedDescription }
            }.buttonStyle(.borderedProminent) }
        }.padding(18).frame(width:620,height:530)
    }
    private func addMeasurement(_ spec:SignalSpec) {
        do {
            let open=NSOpenPanel()
            open.allowedContentTypes=[.commaSeparatedText]
            open.title="Measured data for "+spec.label
            guard open.runModal() == .OK,let file=open.url else { return }
            let csv=try StudyCSV(file)
            guard let fields=try StudyCSVSelection.choose(csv,unit:spec.unit,fit:false) else { return }
            let mapped=try csv.mapped(time:fields.time,signal:fields.signal,zero:fields.zero,file:file.lastPathComponent,allowMissing:true)
            if working.observations==nil { working.observations=[:] }
            working.observations?[spec.id]=mapped.curve
            if working.observationSources == nil { working.observationSources=[:] }
            working.observationSources?[spec.id]=mapped.source
            if !working.hasRecordingSweep { working.recordingFitEnd = nil }
            selected.insert(spec.id)
            error=""
        } catch { self.error=error.localizedDescription }
    }
    private func changeInput(_ wave:TimedInput?,_ id:String) {
        do { try working.setInput(wave,target:id);if !working.availableParameters().contains(parameter),let p=working.availableParameters().first { parameter=p };error="" }
        catch { self.error=error.localizedDescription }
    }
}
