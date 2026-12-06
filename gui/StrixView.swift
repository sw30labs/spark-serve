import SwiftUI
import AppKit

// MARK: - Strix Halo site
//
// A separate store and views for the AMD boxes. They drive `spark-serve strix …`,
// which talks to halo-ctl on each box over SSH; the Spark runner and controller
// are not involved. Each box enforces one engine at a time and the CLI keeps the
// cluster pair consistent, so the app only asks. The menu bar offers what the
// boxes' GNOME widget offers: per box, each engine's models on disk, and Stop.

struct StrixResources: Codable {
    let ram_free_gib: Double?
    let ram_total_gib: Double?
    let gtt_used_gib: Double?
    let gtt_total_gib: Double?
    let busy_pct: Double?
    let temp_c: Double?
    let power_w: Double?
    let last_gen_tps: Double?
}

struct StrixMetrics: Codable {
    let active: Double?
    let queued: Double?
    let kv_pct: Double?
    let avg_gen_tps: Double?
    let avg_prompt_tps: Double?
    let last_gen_tps: Double?
    let draft_accept_pct: Double?
    var generation_tokens_total: Double? = nil
    var prompt_tokens_total: Double? = nil
}

/// A model halo-ctl found on a box's disk.
struct StrixDiskModel: Codable, Hashable {
    let id: String
    let label: String
}

/// An always-on systemd service on a box, outside halo-ctl (ADR 0019); never started or stopped here.
struct StrixService: Codable, Hashable {
    let id: String
    let label: String
    let unit: String
    let active: String?
    /// ready, starting, stopped, or mismatch (its port answers with another model).
    let phase: String
    let model: String?
    let port: Int?
    let url: String?
    var served_context: Int? = nil
    var outputs: [String]? = nil
    var metrics: StrixMetrics? = nil

    static func == (a: StrixService, b: StrixService) -> Bool { a.id == b.id && a.phase == b.phase && a.model == b.model }
    func hash(into hasher: inout Hasher) { hasher.combine(id) }
}

/// One box. `role` is "master" or "worker" while the cluster runs; `error` means no reading.
struct StrixStatus: Codable {
    let host: String
    let engine: String
    let phase: String
    let model: String
    let model_id: String?
    let url: String?
    let engines: [String: String]
    let inference: String?
    let resources: StrixResources?
    var metrics: StrixMetrics? = nil
    /// Context the running engine reports serving (not the catalog's value).
    var served_context: Int? = nil
    /// halo-ctl's models on disk per engine; nil when the box cannot say.
    var available: [String: [StrixDiskModel]]? = nil
    var rpc_worker: String? = nil
    var rpc_clients: Int? = nil
    var role: String? = nil
    var peer: String? = nil
    var error: String? = nil
    /// Always-on services on this box (ADR 0019), the units that pin it, and a halo-ctl misreading they caused.
    var services: [StrixService]? = nil
    var pinned: [String]? = nil
    var shadowed: String? = nil

    /// An engine is up or coming up on this box itself.
    var isServing: Bool { StrixFacts.engineIDs.contains(engine) && phase != "stopped" }
    var isWorker: Bool { role == "worker" }
    /// spark-serve runs no halo-ctl up or stop here: always-on units hold its ports and memory.
    var isPinned: Bool { !(pinned ?? []).isEmpty }
    var liveServices: [StrixService] { (services ?? []).filter { $0.phase != "stopped" } }
}

struct StrixCluster: Codable {
    let master: String
    let worker: String?
    let phase: String
    let model_id: String?
    let url: String?
    var conflict: Bool? = nil
}

struct StrixSite: Codable {
    let boxes: [StrixStatus]
    let cluster: StrixCluster?
    /// `[strix] master`: the only box that may run the cluster as master, when set.
    var master: String? = nil
}

struct StrixConnection: Codable {
    let host: String
    let engine: String
    let base_url: String?
    let model: String
    let api_key: String?
}

struct StrixLogs: Codable, Identifiable {
    let host: String
    let units: [String]
    let lines: [String]
    var id: String { host }
}

/// A ready Strix endpoint Hermes can be pointed at: the box, its OpenAI base URL, and the served model id.
struct StrixHermesEndpoint: Equatable {
    let host: String
    let url: String
    let model: String
}

/// Something to start: a catalog card, or a model on a box's disk that the catalog lacks.
struct StrixChoice: Identifiable, Hashable {
    /// Catalog id, or `<engine>:<halo-ctl id>` as `spark-serve strix up` takes it.
    let id: String
    let engine: String
    let ctlID: String
    let label: String
    let catalogued: Bool
}

final class StrixStore: ObservableObject {
    @Published var models: [ModelEntry] = []
    @Published private(set) var boxes: [StrixStatus] = []
    @Published private(set) var cluster: StrixCluster?
    @Published private(set) var master: String?
    @Published private(set) var busyAction: String?
    /// A start can be abandoned by Stop; a stop runs to the end.
    @Published private(set) var busyIsStart = false
    @Published var lastError: String?
    @Published var logLines: [String] = []
    /// Timed copy for the window's bottom ticker.
    @Published var logEntries: [ActivityEntry] = []
    private var logSequence = 0
    @Published var shownLogs: StrixLogs?
    /// False when the catalog has no [strix] section; the Overview and menu then hide the boxes.
    @Published private(set) var configured = false
    @Published private(set) var sampledAt: Date?
    /// Recent samples keyed "<host>/gpu" and "<host>/decode".
    @Published private(set) var history: [String: [MetricPoint]] = [:]
    /// Rates from successive counter samples of the same engine and model (Lemonade, vLLM), by host.
    @Published private(set) var liveDecode: [String: Double] = [:]
    @Published private(set) var livePrefill: [String: Double] = [:]
    private var previousCounters: [String: (key: String, at: Double, generation: Double, prompt: Double)] = [:]

    private let home: URL?
    private let cliPath: String
    private var backgroundTimer: Timer?
    private var timer: Timer?
    private var refreshing = false
    private var viewers = 0
    private var running: Process?
    private var lineBuffer = Data()
    private var cancelled = false
    private var afterCancel: (() -> Void)?
    /// Set for the duration of a Hermes selection so the log can confirm it the way the Spark screen does.
    private var pendingHermes: PendingHermes?
    private var didReportHermes = false

    private struct PendingHermes {
        let title: String
        let host: String
    }

    /// `poll` reads the boxes every 15 s for the menu bar, window or not; tests pass false.
    init(poll: Bool = false) {
        home = SparkServePaths.home()
        cliPath = home?.appendingPathComponent("spark-serve").path ?? ""
        guard poll else { return }
        backgroundTimer = Timer.scheduledTimer(withTimeInterval: 15, repeats: true) { [weak self] _ in self?.refresh() }
        refresh()
    }

    var isBusy: Bool { busyAction != nil }

    func box(_ host: String) -> StrixStatus? { boxes.first { $0.host == host } }

    /// Each visible view attaches; polling runs every 5 s while at least one is on screen,
    /// whatever order tab switches deliver onAppear and onDisappear in.
    func attach() {
        viewers += 1
        guard timer == nil else { return }
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in self?.refresh() }
    }

    func detach() {
        viewers = max(0, viewers - 1)
        guard viewers == 0 else { return }
        timer?.invalidate()
        timer = nil
    }

    func refresh() {
        guard !refreshing, !cliPath.isEmpty else { return }
        refreshing = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let models = self.decode(["strix", "list", "--json"], as: [ModelEntry].self)
            let site = models == nil ? nil : self.decode(["strix", "status", "--json"], as: StrixSite.self)
            DispatchQueue.main.async {
                self.refreshing = false
                if let models { self.models = models }
                self.configured = models != nil || self.configured
                self.apply(site, at: Date())
                if site == nil && self.configured && self.lastError == nil {
                    self.lastError = "The Strix boxes did not answer; check the [strix] hosts."
                } else if site != nil, !self.isBusy, self.lastError?.hasPrefix("The Strix boxes") == true {
                    self.lastError = nil
                }
            }
        }
    }

    func apply(_ site: StrixSite?, at date: Date) {
        boxes = site?.boxes ?? []
        cluster = site?.cluster
        master = site?.master
        guard let site else { return }
        sampledAt = date
        let now = date.timeIntervalSince1970
        for status in site.boxes {
            updateRates(status, at: now)
            let decode = status.engine == "halogen" ? status.metrics?.avg_gen_tps : liveDecode[status.host]
            let values: [String: Double?] = ["gpu": status.resources?.busy_pct, "decode": decode]
            for (key, value) in values {
                let name = "\(status.host)/\(key)"
                var points = history[name] ?? []
                if let value { points.append(MetricPoint(timestamp: now, value: value)) }
                points.removeAll { $0.timestamp < now - TelemetryStore.retentionSeconds }
                history[name] = points
            }
        }
    }

    func updateRates(_ status: StrixStatus, at now: Double) {
        let host = status.host
        let key = "\(status.engine)/\(status.model)"
        guard let generation = status.metrics?.generation_tokens_total,
              let prompt = status.metrics?.prompt_tokens_total else {
            liveDecode[host] = nil; livePrefill[host] = nil; previousCounters[host] = nil
            return
        }
        if let previous = previousCounters[host], previous.key == key, now > previous.at,
           now - previous.at <= 30, generation >= previous.generation, prompt >= previous.prompt {
            liveDecode[host] = (generation - previous.generation) / (now - previous.at)
            livePrefill[host] = (prompt - previous.prompt) / (now - previous.at)
        } else {
            liveDecode[host] = nil; livePrefill[host] = nil  // first sample, a restart, or a counter reset
        }
        previousCounters[host] = (key, now, generation, prompt)
    }

    // MARK: Choices

    /// Catalog cards, then models on any box's disk that the catalog lacks, for one engine.
    func choices(engine: String) -> [StrixChoice] {
        var catalog = models.filter { $0.backend == engine && (engine != "service" || StrixFacts.homeColumn($0) == nil) }.map {
            StrixChoice(id: $0.id, engine: engine, ctlID: $0.ctl_id ?? $0.served_name, label: $0.label, catalogued: true)
        }
        // An always-on card that serves this engine's model (covers "<engine>:<its served_name>")
        // sits in that engine's column; it stays a service choice, so it is never started.
        catalog += models.filter { StrixFacts.homeColumn($0) == engine }.map {
            StrixChoice(id: $0.id, engine: "service", ctlID: $0.served_name, label: $0.label, catalogued: true)
        }
        var known = Set(catalog.map(\.ctlID))
        // Disk copies an always-on card stands for (ADR 0019) are not uncatalogued.
        for model in models {
            for cover in model.covers ?? [] where cover.hasPrefix(engine + ":") {
                known.insert(String(cover.dropFirst(engine.count + 1)))
            }
        }
        var extra: [StrixChoice] = []
        for box in boxes {
            for disk in box.available?[engine] ?? [] where !known.contains(disk.id) {
                known.insert(disk.id)
                extra.append(StrixChoice(id: "\(engine):\(disk.id)", engine: engine, ctlID: disk.id,
                                         label: disk.label, catalogued: false))
            }
        }
        return catalog + extra
    }

    /// What the widget lists for one box: the engine's models on its disk.
    func menuChoices(engine: String, on host: String) -> [StrixChoice] {
        choices(engine: engine).filter { onDisk($0, host) != false }
    }

    /// nil when the box cannot say (no reading, or a halo-ctl without `models`).
    func onDisk(_ choice: StrixChoice, _ host: String) -> Bool? {
        guard let available = box(host)?.available else { return nil }
        if choice.engine == "service" {
            // An always-on card is on a box's disk when a copy it covers is; without covers, unknown.
            let covers = models.first { $0.id == choice.id }?.covers ?? []
            guard !covers.isEmpty else { return nil }
            return covers.contains { cover in
                let parts = cover.split(separator: ":", maxSplits: 1).map(String.init)
                return parts.count == 2 && (available[parts[0]] ?? []).contains { $0.id == parts[1] }
            }
        }
        return (available[choice.engine] ?? []).contains { $0.id == choice.ctlID }
    }

    /// The box an always-on card belongs to.
    func serviceBox(_ choice: StrixChoice) -> String? {
        models.first { $0.id == choice.id }?.home_host
    }

    /// A cluster card that runs llama-server on one box alone: it needs no RPC worker on the peer.
    func isSolo(_ choice: StrixChoice) -> Bool {
        choice.engine == "cluster" && models.first { $0.id == choice.id }?.solo == true
    }

    /// The only box a card may start on (`box` in the catalog), or nil when either may.
    func homeBox(_ choice: StrixChoice) -> String? {
        choice.engine == "service" || isSolo(choice) || choice.catalogued ? models.first { $0.id == choice.id }?.home_host : nil
    }

    func service(_ choice: StrixChoice, _ host: String) -> StrixService? {
        box(host)?.services?.first { $0.id == choice.id }
    }

    /// "ready" or "starting" when the box serves this choice, as its start button says.
    func servingPhase(_ choice: StrixChoice, _ host: String) -> String {
        if choice.engine == "service" { return service(choice, host)?.phase == "ready" ? "ready" : "starting" }
        return box(host)?.phase == "ready" ? "ready" : "starting"
    }

    /// The box serves, or is starting, this choice itself.
    func serves(_ choice: StrixChoice, _ host: String) -> Bool {
        if choice.engine == "service" {
            return ["ready", "starting"].contains(service(choice, host)?.phase ?? "stopped")
        }
        guard let b = box(host), b.engine == choice.engine, b.isServing else { return false }
        if choice.engine == "halogen" { return true }
        if let id = b.model_id { return id == choice.id }
        return b.model == choice.ctlID
    }

    func isServingAnywhere(_ choice: StrixChoice) -> Bool { boxes.contains { serves(choice, $0.host) } }

    /// The selected model, once it is ready: one box, its base URL, and the id Hermes should request.
    /// Nil when it is not serving, or when more than one box is ready and the choice is ambiguous.
    func hermesEndpoint(_ choice: StrixChoice) -> StrixHermesEndpoint? {
        if choice.engine == "service" {
            guard let host = serviceBox(choice),
                  let service = service(choice, host),
                  service.phase == "ready",
                  let url = service.url, !url.isEmpty,
                  let name = service.model, !name.isEmpty else { return nil }
            return StrixHermesEndpoint(host: host, url: url, model: name)
        }
        let ready = boxes.filter {
            serves(choice, $0.host) && servingPhase(choice, $0.host) == "ready" && !($0.url ?? "").isEmpty
        }
        let endpoints = choice.engine == "cluster" ? ready.filter { $0.role != "worker" } : ready
        guard endpoints.count == 1, let box = endpoints.first, let url = box.url else { return nil }
        let catalogued = models.first { $0.id == choice.id }?.served_name ?? ""
        let name = !catalogued.isEmpty ? catalogued : (!box.model.isEmpty ? box.model : choice.ctlID)
        guard !name.isEmpty else { return nil }
        return StrixHermesEndpoint(host: box.host, url: url, model: name)
    }

    /// `spark-serve strix use` arguments for the selected ready model. Nil until it is ready.
    func hermesArguments(_ choice: StrixChoice, target: HermesTarget) -> [String]? {
        guard let endpoint = hermesEndpoint(choice) else { return nil }
        return ["strix", "use", choice.id, "--box", endpoint.host, "--hermes-target", target.rawValue, "--json"]
    }

    /// Same control as the Spark panels: write the selected ready model into Hermes on this Mac or the head Spark.
    func useInHermes(_ choice: StrixChoice, target: HermesTarget) {
        guard !isBusy, let endpoint = hermesEndpoint(choice),
              let args = hermesArguments(choice, target: target) else { return }
        didReportHermes = false
        pendingHermes = PendingHermes(title: target.title, host: endpoint.host)
        log("  connecting \(target.title) to \(endpoint.host)…")
        perform("Connecting \(target.title)", args, isStart: false)
    }

    /// Why a start on this box is not offered, or nil when it is.
    func blocker(_ choice: StrixChoice, on host: String) -> String? {
        guard let b = box(host) else { return "No reading from \(host) yet" }
        if b.error != nil { return "\(host) did not answer" }
        if choice.engine == "service" {
            let home = serviceBox(choice) ?? "its box"
            if let s = service(choice, host), s.phase == "mismatch" { return "\(s.unit) answers with \(s.model ?? "another model")" }
            return "Always on: systemd runs it on \(home); spark-serve never starts or stops it"
        }
        if let home = homeBox(choice), home != host { return "Runs only on \(home)" }
        if b.isPinned { return "Always-on \((b.pinned ?? []).joined(separator: ", ")) here; spark-serve leaves \(host) alone" }
        if onDisk(choice, host) == false { return "Not on \(host)'s disk" }
        if serves(choice, host) { return b.phase == "ready" ? "Serving on \(host)" : "Starting on \(host)" }
        if isSolo(choice) {
            // llama-server on this box alone: the peer and its RPC worker are not involved.
            if b.isWorker { return "Busy as a cluster worker; stop its master first" }
        } else if choice.engine == "cluster" {
            guard let peerName = b.peer, let peer = box(peerName) else { return "The cluster needs two boxes" }
            if peer.error != nil { return "\(peerName), its worker, did not answer" }
            if peer.isPinned { return "\(peerName), its worker, runs always-on services" }
            if peer.rpc_worker != "active" { return "\(peerName)'s RPC worker is \(peer.rpc_worker ?? "unknown")" }
        } else if b.isWorker, let master = b.peer, box(master)?.role != "master" {
            return "Busy as a cluster worker; its master is out of reach"
        }
        return nil
    }

    /// What a start on this box stops first, said before the click.
    func consequence(_ choice: StrixChoice, on host: String) -> String? {
        guard let b = box(host) else { return nil }
        var stops: [String] = []
        if isSolo(choice) {
            if b.isServing { stops.append("\(StrixFacts.engineTitle(b.engine)) on \(host)") }
        } else if choice.engine == "cluster" {
            if let peerName = b.peer, let peer = box(peerName), peer.isServing {
                stops.append("\(peer.role == "master" ? "the cluster" : StrixFacts.engineTitle(peer.engine)) on \(peerName)")
            }
            // Another cluster model on this master gives way too; the same one is not offered.
            if b.isServing { stops.append(b.role == "master" ? "the cluster's \(b.model)" : "\(StrixFacts.engineTitle(b.engine)) on \(host)") }
        } else {
            if b.isWorker, let master = b.peer { stops.append("the cluster (master \(master))") }
            if b.isServing { stops.append(b.role == "master" ? "the cluster" : "\(StrixFacts.engineTitle(b.engine)) on \(host)") }
        }
        return stops.isEmpty ? nil : "Stops " + stops.joined(separator: " and ")
    }

    /// The widget's status row: engine · phase · model, or the box's cluster role.
    func summary(_ b: StrixStatus) -> String {
        if b.error != nil { return "No answer" }
        if b.isWorker && !b.isServing { return "Cluster worker for \(b.peer ?? "the other box")" }
        guard b.isServing else {
            let live = b.liveServices
            if live.isEmpty { return b.isPinned ? "Always-on services down" : "Stopped" }
            return "Always on · " + live.map { ($0.model ?? $0.label) + ($0.phase == "ready" ? "" : " (\($0.phase))") }
                .joined(separator: ", ")
        }
        var bits = [StrixFacts.engineTitle(b.engine), b.phase]
        if let label = servingLabel(b) { bits.append(label) }
        return bits.joined(separator: " · ")
    }

    func servingLabel(_ b: StrixStatus) -> String? {
        guard b.isServing else { return nil }
        if let id = b.model_id, let model = models.first(where: { $0.id == id }) { return model.label }
        if let disk = b.available?[b.engine]?.first(where: { $0.id == b.model }) { return disk.label }
        return b.model.isEmpty ? nil : b.model
    }

    // MARK: Actions

    func start(_ choice: StrixChoice, on host: String) {
        perform("Starting \(choice.label) on \(host)", ["strix", "up", choice.id, "--box", host], isStart: true)
    }

    /// Stop one box (its cluster, for the worker) or both. A running start is abandoned first.
    func stop(_ host: String?) {
        let title = host.map { "Stopping \($0)" } ?? "Stopping both boxes"
        let args = ["strix", "stop"] + (host.map { ["--box", $0] } ?? [])
        if busyIsStart, let running, running.isRunning {
            log("  abandoning: \(busyAction ?? "start")")
            cancelled = true
            afterCancel = { [weak self] in self?.perform(title, args, isStart: false) }
            running.terminate()
            return
        }
        perform(title, args, isStart: false)
    }

    /// The widget's "Copy connection details": base URL, model and API key on the clipboard, never in the log.
    func copyConnection(_ host: String) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let (out, code) = self.run(["strix", "connection", "--box", host, "--json"])
            let last = out.split(whereSeparator: \.isNewline).last.map(String.init) ?? ""
            let details = code == 0 ? try? JSONDecoder().decode(StrixConnection.self, from: Data(last.utf8)) : nil
            let failure = StrixStore.errorDetail(last)
            DispatchQueue.main.async {
                guard let details else {
                    self.lastError = failure ?? "Could not read \(host)'s connection details."
                    return
                }
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(StrixFacts.connectionText(details), forType: .string)
                self.log("Copied \(details.host)'s connection details, API key included, to the clipboard")
            }
        }
    }

    func showLogs(_ host: String) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let (out, code) = self.run(["strix", "logs", "--box", host, "--lines", "120", "--json"])
            let last = out.split(whereSeparator: \.isNewline).last.map(String.init) ?? ""
            let logs = code == 0 ? try? JSONDecoder().decode(StrixLogs.self, from: Data(last.utf8)) : nil
            DispatchQueue.main.async {
                if let logs { self.shownLogs = logs }
                else { self.lastError = StrixStore.errorDetail(last) ?? "Could not read \(host)'s logs." }
            }
        }
    }

    private func perform(_ title: String, _ args: [String], isStart: Bool) {
        guard !isBusy else { return }
        busyAction = title
        busyIsStart = isStart
        lastError = nil
        cancelled = false
        lineBuffer = Data()
        log("$ spark-serve \(args.joined(separator: " "))")
        let process = makeProcess(args)
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch {
            lastError = "\(title) failed: \(error.localizedDescription)"
            busyAction = nil
            busyIsStart = false
            pendingHermes = nil
            return
        }
        running = process
        // Drain through EOF before finishing, so the final event is never dropped.
        DispatchQueue.global(qos: .utility).async { [weak self] in
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty { break }
                DispatchQueue.main.async { self?.consume(data) }
            }
            process.waitUntilExit()
            let code = process.terminationStatus
            DispatchQueue.main.async {
                guard let self else { return }
                self.consume(Data([0x0a]))
                if code == 0, let pending = self.pendingHermes, !self.didReportHermes {
                    self.log("  \(pending.title) now uses \(pending.host)")
                }
                self.pendingHermes = nil
                self.didReportHermes = false
                if code != 0 && !self.cancelled && self.lastError == nil { self.lastError = "\(title) failed; see the log." }
                self.running = nil
                self.busyAction = nil
                self.busyIsStart = false
                let next = self.afterCancel
                self.afterCancel = nil
                self.refresh()
                next?()
            }
        }
    }

    private func consume(_ chunk: Data) {
        lineBuffer.append(chunk)
        while let newline = lineBuffer.firstIndex(of: 0x0a) {
            let line = String(decoding: lineBuffer[lineBuffer.startIndex..<newline], as: UTF8.self)
            lineBuffer.removeSubrange(lineBuffer.startIndex...newline)
            handle(line.trimmingCharacters(in: .whitespaces))
        }
    }

    private func handle(_ line: String) {
        guard !line.isEmpty else { return }
        guard let data = line.data(using: .utf8),
              let event = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = event["event"] as? String else {
            log(line)
            return
        }
        switch name {
        case "error":
            let detail = event["detail"] as? String ?? "failed"
            if !cancelled { lastError = detail }
            log("  error: \(detail)")
        case "progress":
            if let detail = event["detail"] as? String { log("  \(detail)") }
        case "hermes":
            if let detail = event["detail"] as? String { log("  hermes: \(detail)") }
        case "selected":
            let target = HermesTarget(rawValue: event["hermes_target"] as? String ?? "local") ?? .local
            let host = event["host"] as? String ?? ""
            let destination = (event["hermes_host"] as? String).map { " on \($0)" } ?? ""
            let served = event["served"] as? String
            let label = (event["label"] as? String)
                ?? models.first { $0.served_name == served }?.label
                ?? served
            log("  \(target.title)\(destination) uses \(host)\(label.map { ": \($0)" } ?? "")")
            didReportHermes = true
        case "ready":
            log("  ready")
        default:
            log("  \(name)")
        }
    }

    private func log(_ line: String) {
        logLines.append(line)
        if logLines.count > 200 { logLines.removeFirst(logLines.count - 200) }
        appendActivity(&logEntries, line, source: "Strix", cap: 200, next: &logSequence)
    }

    static func errorDetail(_ line: String) -> String? {
        guard let data = line.data(using: .utf8),
              let event = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              event["event"] as? String == "error" else { return nil }
        return event["detail"] as? String
    }

    private func decode<T: Decodable>(_ args: [String], as type: T.Type) -> T? {
        let (out, code) = run(args)
        guard code == 0, let data = out.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }

    private func makeProcess(_ args: [String]) -> Process {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: cliPath)
        process.arguments = args
        process.currentDirectoryURL = home
        process.environment = SparkServePaths.processEnvironment()
        return process
    }

    private func run(_ args: [String]) -> (String, Int32) {
        let process = makeProcess(args)
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch { return ("error: \(error.localizedDescription)", -1) }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (String(data: data, encoding: .utf8)?.trimmingCharacters(in: .newlines) ?? "", process.terminationStatus)
    }
}

enum StrixFacts {
    // Lemonade and vLLM columns removed 2026-11-29 (lemond disabled on the Minisforum; no catalog cards).
    // `strix up lemonade:<id>` / `vllm:<id>` still work from the CLI.
    // Cluster column removed 2026-12-06 (tab layout only). Cluster models stay in the
    // catalog and CLI (`strix up cluster:<id>`). The menu-bar per-host Cluster submenu
    // was removed 2026-12-06 as well; start those models from the CLI.
    static let engines = [("halogen", "Halogen"), ("cluster", "Cluster")]
    /// Per-host submenus in the menu bar extra: the same halo-ctl engines that still
    /// have a Strix-tab column. Cluster is not offered here.
    static let menuEngines = engines.filter { $0.0 != "cluster" }
    static let engineIDs = Set(engines.map(\.0))

    /// The engine column an always-on card belongs in: the one whose model it serves
    /// (it covers "<engine>:<its served_name>"), or nil for the "Always on" column.
    static func homeColumn(_ m: ModelEntry) -> String? {
        guard m.backend == "service" else { return nil }
        return (m.covers ?? []).compactMap { cover -> String? in
            let parts = cover.split(separator: ":", maxSplits: 1).map(String.init)
            guard parts.count == 2, parts[1] == m.served_name, engineIDs.contains(parts[0]) else { return nil }
            return parts[0]
        }.first
    }
    /// The Strix tab's card columns: halo-ctl engines that still have a column,
    /// then always-on services (ADR 0019). Cluster is not shown here.
    static let columns = engines.filter { $0.0 != "cluster" } + [("service", "Always on")]

    static func engineTitle(_ engine: String?) -> String {
        engines.first { $0.0 == engine }?.1
            ?? columns.first { $0.0 == engine }?.1
            ?? engine ?? "—"
    }

    static func phaseColor(_ phase: String?) -> Color {
        switch phase {
        case "ready": return .green
        case "starting": return .orange
        case "worker": return .teal
        case "failed", "unreachable": return .red
        default: return .gray
        }
    }

    static func boxColor(_ b: StrixStatus?, busy: Bool = false) -> Color {
        guard let b else { return .gray }
        if b.error != nil { return phaseColor("unreachable") }
        if busy { return phaseColor("starting") }
        if b.isWorker && !b.isServing { return phaseColor("worker") }
        if !b.isServing, !b.liveServices.isEmpty {
            return phaseColor(b.liveServices.allSatisfy { $0.phase == "ready" } ? "ready" : "starting")
        }
        return phaseColor(b.phase)
    }

    static func gib(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f GiB", value)
    }

    static func connectionText(_ c: StrixConnection) -> String {
        ["Engine:   \(engineTitle(c.engine)) on \(c.host)",
         "Base URL: \(c.base_url ?? "—")",
         "Model:    \(c.model)",
         "API key:  \(c.api_key ?? "(no API key set)")"].joined(separator: "\n")
    }

    /// The CLI prefixes errors with the box, which every view already shows.
    static func errorText(_ error: String, host: String) -> String {
        error.hasPrefix("\(host): ") ? String(error.dropFirst(host.count + 2)) : error
    }

    /// The fix for the commonest failure: a box that does not take this Mac's key.
    static func hint(_ error: String?, host: String) -> String? {
        guard let error, error.contains("Permission denied") else { return nil }
        return "Set up key login once from Terminal: ssh-copy-id \(host)"
    }
}

// MARK: - AMD Strix Halo tab

struct StrixView: View {
    @ObservedObject var store: StrixStore
    @State private var selected: String?

    private var allChoices: [StrixChoice] { StrixFacts.columns.flatMap { store.choices(engine: $0.0) } }
    private var selectedChoice: StrixChoice? { allChoices.first { $0.id == selected } }
    private var servingChoice: String? { allChoices.first { store.isServingAnywhere($0) }?.id }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                boxPanels
                if let cluster = store.cluster { clusterBanner(cluster) }
                VStack(alignment: .leading, spacing: 8) {
                    Text("Choose a model")
                        .font(.headline)
                    Text("Each box runs one engine at a time and the cluster takes both boxes. Starting stops whatever is in the way; each button says what. Always-on services run under systemd outside halo-ctl: shown here, never started or stopped, and their box is left alone.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    grid
                }
                controls
                if !store.logLines.isEmpty { log }
            }
            .padding(2)
        }
        .onAppear {
            store.attach()
            if selected == nil { selected = servingChoice ?? allChoices.first?.id }
        }
        .onDisappear { store.detach() }
        .onChange(of: allChoices.map(\.id)) { ids in
            // Models arrive after the first SSH round trip; select the serving one then.
            if selected == nil || !ids.contains(selected!) { selected = servingChoice ?? ids.first }
        }
        .sheet(item: $store.shownLogs) { logs in
            StrixLogSheet(logs: logs) { store.shownLogs = nil }
        }
    }

    private var boxPanels: some View {
        HStack(alignment: .top, spacing: 12) {
            if store.boxes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Strix Halo").font(.headline)
                    Text(store.configured ? "Waiting for the boxes…" : "No [strix] section in models.toml.")
                        .foregroundStyle(.secondary)
                    if let error = store.lastError { Text(error).font(.caption).foregroundStyle(.red) }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .controlBackgroundColor)))
            }
            ForEach(store.boxes, id: \.host) { box in
                StrixBoxPanel(store: store, box: box)
            }
        }
    }

    private func clusterBanner(_ cluster: StrixCluster) -> some View {
        let loading = cluster.phase == "starting"
        return HStack(spacing: 8) {
            Image(systemName: "point.3.connected.trianglepath.dotted")
            Text("Cluster: \(cluster.master) is the master, \(cluster.worker ?? "the other box") the worker · \(cluster.phase)"
                 + (loading ? " · about 2 minutes once the worker has cached its share; a first load takes much longer" : ""))
            if cluster.conflict == true {
                Text("Both boxes report being master; stop one.").foregroundStyle(.red)
            }
        }
        .font(.caption)
        .foregroundStyle(loading ? .orange : .secondary)
    }

    private var grid: some View {
        HStack(alignment: .top, spacing: 12) {
            ForEach(StrixFacts.columns, id: \.0) { engine, title in
                VStack(alignment: .leading, spacing: 8) {
                    Text(title)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .accessibilityAddTraits(.isHeader)
                    let list = store.choices(engine: engine)
                    if list.isEmpty {
                        Text("No models").font(.caption).foregroundStyle(.tertiary)
                    }
                    ForEach(list) { choice in
                        Button { selected = choice.id } label: { card(choice) }
                            .buttonStyle(.plain)
                            .accessibilityLabel(choice.label)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
        }
        .padding(.horizontal, BestBadge.size / 2)
        .padding(.vertical, 2)
    }

    private func card(_ choice: StrixChoice) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if let model = store.models.first(where: { $0.id == choice.id }) {
                ModelCard(model: model, isSelected: selected == choice.id,
                          isCurrent: store.isServingAnywhere(choice), showNotes: true)
            } else {
                StrixDiskCard(choice: choice, isSelected: selected == choice.id, isCurrent: store.isServingAnywhere(choice))
            }
            Text(diskNote(choice))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .padding(.leading, 4)
        }
    }

    private func diskNote(_ choice: StrixChoice) -> String {
        let known = store.boxes.filter { store.onDisk(choice, $0.host) != nil }
        guard !known.isEmpty else { return " " }
        let on = known.filter { store.onDisk(choice, $0.host) == true }.map(\.host)
        return on.isEmpty ? "Not on disk" : "On disk: " + on.joined(separator: ", ")
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let choice = selectedChoice {
                HStack(alignment: .top, spacing: 16) {
                    // A pinned master leaves one cluster button; other engines still start on either box.
                    // An always-on card has only its own box.
                    ForEach(store.boxes.filter {
                        (choice.engine != "cluster" || store.isSolo(choice) || store.master == nil || $0.host == store.master)
                            && (choice.engine != "service" || $0.host == store.serviceBox(choice))
                            && (store.homeBox(choice) == nil || $0.host == store.homeBox(choice))
                    }, id: \.host) { box in
                        startButton(choice, box.host)
                    }
                }
                hermesButtons(choice)
            }
            HStack(spacing: 12) {
                Button("Stop both boxes") { store.stop(nil) }
                    .disabled((store.isBusy && !store.busyIsStart) || !store.boxes.contains { $0.isServing || $0.isWorker })
                Button("Refresh") { store.refresh() }
                if let action = store.busyAction {
                    ProgressView().controlSize(.small)
                    Text(action).font(.caption).foregroundStyle(.secondary)
                }
            }
            if let error = store.lastError {
                Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
            }
            Text("Every engine requires the box's API key. vLLM takes about 2 minutes to start; Stop abandons a start that is still loading.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    /// Same labels, style, and help as the Spark node panel. Disabled until the selected model is ready.
    private func hermesButtons(_ choice: StrixChoice) -> some View {
        let ready = store.hermesEndpoint(choice) != nil
        return HStack(spacing: 8) {
            ForEach(HermesTarget.allCases, id: \.self) { target in
                Button("Use in \(target.title)") {
                    store.useInHermes(choice, target: target)
                }
                .buttonStyle(.bordered)
                .disabled(store.isBusy || !ready)
                .accessibilityLabel("Use \(choice.label) in \(target.title)")
                .help(target == .local
                      ? "Update Hermes on this Mac"
                      : "Update Hermes on the head Spark")
            }
        }
    }

    private func startButton(_ choice: StrixChoice, _ host: String) -> some View {
        let blocker = store.blocker(choice, on: host)
        let consequence = store.consequence(choice, on: host)
        let title = choice.engine == "cluster" && !store.isSolo(choice) ? "Start with \(host) as master" : "Start on \(host)"
        return VStack(alignment: .leading, spacing: 4) {
            if store.serves(choice, host) {
                Label((store.servingPhase(choice, host) == "ready" ? "Serving on \(host)" : "Starting on \(host)…")
                      + (choice.engine == "service" ? " · always on" : ""),
                      systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                if choice.engine == "service" {
                    Text("systemd keeps it up; spark-serve never starts or stops it")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            } else if choice.engine == "service" {
                Text(blocker ?? "Always on")
                    .font(.caption2)
                    .foregroundColor(.orange)
                    .lineLimit(2)
            } else {
                Button(title) { store.start(choice, on: host) }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.isBusy || blocker != nil)
                Text(blocker ?? consequence ?? " ")
                    .font(.caption2)
                    .foregroundColor(blocker == nil ? .secondary : .orange)
                    .lineLimit(2)
            }
        }
        .frame(minWidth: 200, alignment: .leading)
    }

    private var log: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(store.logLines.suffix(10).enumerated()), id: \.offset) { _, line in
                Text(line).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .textBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}

struct StrixBoxPanel: View {
    @ObservedObject var store: StrixStore
    let box: StrixStatus

    private var stoppable: Bool { box.isServing || box.isWorker }

    var body: some View {
        let color = StrixFacts.boxColor(box)
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Circle().fill(color).frame(width: 10, height: 10)
                Text(box.host).font(.headline)
                if let role = box.role {
                    Text(role == "master" ? "cluster master" : "cluster worker")
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Capsule().fill(StrixFacts.phaseColor("worker").opacity(0.18)))
                }
                Spacer()
            }
            Text(store.summary(box))
                .font(.subheadline.weight(.semibold))
            if let error = box.error {
                Text(StrixFacts.errorText(error, host: box.host)).font(.caption).foregroundStyle(.red).textSelection(.enabled)
                if let hint = StrixFacts.hint(error, host: box.host) {
                    Text(hint).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
            } else {
                if box.isServing {
                    Text([box.url, box.served_context.map { "\(ModelCardFacts.contextTitle(ctx: $0, backend: box.engine)) served" }]
                            .compactMap { $0 }.joined(separator: " · "))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                ForEach(box.services ?? [], id: \.id) { s in
                    Text(["Always on: \(s.model ?? s.label)", s.unit, s.phase, s.url,
                          s.served_context.map { "\(ModelCardFacts.contextTitle(ctx: $0, backend: "service")) served" }]
                            .compactMap { $0 }.joined(separator: " · "))
                        .font(.caption)
                        .foregroundColor(s.phase == "ready" ? .secondary : .orange)
                        .textSelection(.enabled)
                }
                if let shadowed = box.shadowed {
                    Text("\(shadowed); spark-serve shows the service instead.")
                        .font(.caption2).foregroundStyle(.tertiary)
                }
                resources(box.resources)
                Text("Inference mode \(box.inference ?? "—") · RPC worker \(box.rpc_worker ?? "—")")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .help("Inference mode pauses background jobs while Halogen or the cluster runs. It needs the box's password, so switch it from the box's widget. The RPC worker lends this box's GPU to a cluster master.")
                HStack(spacing: 8) {
                    Button(box.isWorker && !box.isServing ? "Stop cluster" : "Stop") { store.stop(box.host) }
                        .disabled(!stoppable || box.isPinned || (store.isBusy && !store.busyIsStart))
                        .help(box.isPinned ? "Always-on \((box.pinned ?? []).joined(separator: ", ")): spark-serve does not stop this box" : "")
                    Button("Copy connection details") { store.copyConnection(box.host) }
                        .disabled(!stoppable && !(box.services ?? []).contains { $0.phase == "ready" })
                    Button("Logs") { store.showLogs(box.host) }
                }
                .controlSize(.small)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .controlBackgroundColor)))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(color.opacity(0.6), lineWidth: 1))
    }

    private func resources(_ r: StrixResources?) -> some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 120), alignment: .topLeading)], alignment: .leading, spacing: 8) {
            tile("Free memory", r.map { "\(StrixFacts.gib($0.ram_free_gib)) of \(StrixFacts.gib($0.ram_total_gib))" } ?? "—")
            tile("GPU", r?.busy_pct.map { String(format: "%.0f%%", $0) } ?? "—")
            tile("GPU memory (GTT)", r.map { "\(StrixFacts.gib($0.gtt_used_gib)) of \(StrixFacts.gib($0.gtt_total_gib))" } ?? "—")
            tile("Temperature", r?.temp_c.map { String(format: "%.0f °C", $0) } ?? "—")
            tile("Power", r?.power_w.map { String(format: "%.1f W", $0) } ?? "—")
        }
    }

    private func tile(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout.monospacedDigit())
        }
    }
}

/// A model on a box's disk with no catalog entry: startable, but without card facts.
struct StrixDiskCard: View {
    let choice: StrixChoice
    let isSelected: Bool
    let isCurrent: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(choice.label).font(.headline).lineLimit(2).help(choice.label)
                if isCurrent {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green).font(.caption)
                }
            }
            Text("on disk: \(choice.ctlID)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
            PillFlow(spacing: 6) {
                InfoPill(text: ModelCardFacts.runtimeTitle(wrapper: choice.engine),
                         color: ModelCardFacts.runtimeColor(wrapper: choice.engine))
                InfoPill(text: "Not in the catalog", color: ModelCardFacts.neutralColor)
            }
            Text("Context, quantization and speed are unknown until it gets a [strix.models] entry.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .lineLimit(2)
        }
        .padding(10)
        .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 8)
                .fill(isSelected ? Color.accentColor.opacity(0.12) : Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(isSelected ? Color.accentColor : Color.gray.opacity(0.2), lineWidth: isSelected ? 1.5 : 1)
        )
    }
}

struct StrixLogSheet: View {
    let logs: StrixLogs
    let close: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("\(logs.host) · \(logs.units.joined(separator: ", "))").font(.headline)
                Spacer()
                Button("Done", action: close).keyboardShortcut(.defaultAction)
            }
            ScrollView {
                Text(logs.lines.isEmpty ? "No journal lines." : logs.lines.joined(separator: "\n"))
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(Color(nsColor: .textBackgroundColor))
        }
        .padding(16)
        .frame(minWidth: 760, minHeight: 440)
    }
}

// MARK: - Menu bar

/// The GNOME widget's menu, for every box: engines, their models on disk, Stop and the connection details.
struct StrixMenuSection: View {
    @ObservedObject var store: StrixStore

    var body: some View {
        if store.configured {
            Divider()
            Text(store.busyAction.map { "Strix Halo · \($0)…" } ?? "Strix Halo")
            ForEach(store.boxes, id: \.host) { box in
                Menu("\(box.host) · \(store.summary(box))") {
                    if let error = box.error {
                        Text(StrixFacts.errorText(error, host: box.host))
                        if let hint = StrixFacts.hint(error, host: box.host) { Text(hint) }
                    } else {
                        ForEach(StrixFacts.menuEngines, id: \.0) { engine, title in
                            Menu(title) {
                                let list = store.menuChoices(engine: engine, on: box.host)
                                if list.isEmpty { Text("No models on disk") }
                                ForEach(list) { choice in
                                    Button(menuTitle(choice, box.host)) { store.start(choice, on: box.host) }
                                        .disabled(store.isBusy || store.blocker(choice, on: box.host) != nil)
                                }
                            }
                        }
                        Divider()
                        Button(box.isWorker && !box.isServing ? "Stop the cluster" : "Stop") { store.stop(box.host) }
                            .disabled(!(box.isServing || box.isWorker) || box.isPinned || (store.isBusy && !store.busyIsStart))
                        Button("Copy connection details") { store.copyConnection(box.host) }
                            .disabled(!(box.isServing || box.isWorker) && !(box.services ?? []).contains { $0.phase == "ready" })
                    }
                }
            }
            if let error = store.lastError {
                Text(error).lineLimit(2)
            }
        }
    }

    /// The widget marks the serving model; here a disabled entry also says why, and an enabled one what it stops.
    private func menuTitle(_ choice: StrixChoice, _ host: String) -> String {
        let role = choice.engine == "cluster" && !store.isSolo(choice) ? " (this box as master)" : ""
        if store.serves(choice, host) { return "✓ " + choice.label + role }
        let note = store.blocker(choice, on: host) ?? store.consequence(choice, on: host)
        return choice.label + role + (note.map { " — \($0)" } ?? "")
    }
}

// MARK: - Overview cards

extension StrixStore {
    /// live, stale (no fresh sample for 20 s) or unavailable, as the Spark cards use.
    func readingState(_ host: String, now: Date) -> String {
        guard let b = box(host), b.error == nil, let sampledAt else { return "unavailable" }
        return now.timeIntervalSince(sampledAt) > 20 ? "stale" : "live"
    }

    /// Boxes with a workload of their own; the cluster's worker shows on its master's card.
    var servingHosts: [String] { boxes.filter(\.isServing).map(\.host) }

    /// Always-on services that are up or coming up (ADR 0019), box by box; halo-ctl does not see them.
    var liveServices: [(host: String, service: StrixService)] {
        boxes.filter { $0.error == nil }.flatMap { box in box.liveServices.map { (host: box.host, service: $0) } }
    }

    /// Anything serving on a Strix box: a halo-ctl engine or an always-on service.
    var anythingServing: Bool { !servingHosts.isEmpty || !liveServices.isEmpty }
}

struct StrixHostCard: View {
    @ObservedObject var store: StrixStore
    let host: String
    let now: Date
    private var b: StrixStatus? { store.box(host) }
    private var r: StrixResources? { b?.resources }
    private var usedFraction: Double? {
        guard let free = r?.ram_free_gib, let total = r?.ram_total_gib, total > 0 else { return nil }
        return min(1, max(0, (total - free) / total))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(host, systemImage: "cpu").font(.headline)
                Spacer()
                TemperaturePill(celsius: r?.temp_c)
                ReadingState(state: store.readingState(host, now: now))
            }
            Text("Strix Halo · " + (b?.error != nil ? "no answer" : (b?.role.map { "cluster \($0) · " } ?? "")
                 + (store.sampledAt.map { MetricFormat.age($0.timeIntervalSince1970, now: now) } ?? "No sample yet")))
                .font(.caption).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 3) {
                MetricTile(title: "GPU utilization", value: MetricFormat.number(r?.busy_pct, suffix: "%", digits: 0))
                MetricTrend(points: store.history["\(host)/gpu"] ?? [], color: .green, label: "GPU utilization", now: now)
            }
            Divider()
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("Unified RAM").font(.subheadline.weight(.medium))
                    Spacer()
                    Text(r.map { "\(StrixFacts.gib(($0.ram_total_gib ?? 0) - ($0.ram_free_gib ?? 0))) / \(StrixFacts.gib($0.ram_total_gib))" } ?? "—")
                        .font(.caption).monospacedDigit()
                        .help("Used = total minus real free memory; locked model weights count as used, unlike `free`.")
                }
                if let usedFraction {
                    ProgressView(value: usedFraction).tint(usedFraction > 0.9 ? .orange : .accentColor)
                } else {
                    Capsule().fill(Color.secondary.opacity(0.1)).frame(height: 4)
                }
                HStack {
                    Text("No swap")
                    Spacer()
                    Text("GPU (GTT) \(StrixFacts.gib(r?.gtt_used_gib)) / \(StrixFacts.gib(r?.gtt_total_gib))")
                }
                .font(.caption2).foregroundStyle(.secondary)
            }
            MetricTile(title: "GPU power", value: MetricFormat.number(r?.power_w, suffix: " W"))
            if let error = b?.error {
                Text(StrixFacts.errorText(error, host: host)).font(.caption).foregroundStyle(.orange).lineLimit(3).help(error)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.15)))
    }
}

struct StrixWorkloadCard: View {
    @ObservedObject var store: StrixStore
    let host: String
    let now: Date
    private var b: StrixStatus? { store.box(host) }
    private var m: StrixMetrics? { b?.metrics }
    private var halogen: Bool { b?.engine == "halogen" }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(b.flatMap { store.servingLabel($0) } ?? "—").font(.headline).textSelection(.enabled)
                    Text("\(host)\(b?.role == "master" ? " + \(b?.peer ?? "worker")" : "") · \(StrixFacts.engineTitle(b?.engine))")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                ReadingState(state: store.readingState(host, now: now) == "stale" ? "stale" : (b?.phase ?? "unavailable"))
            }
            if let url = b?.url {
                Text(url).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary).textSelection(.enabled)
            }
            HStack(spacing: 18) {
                VStack(alignment: .leading, spacing: 3) {
                    MetricTile(title: halogen ? "Decode (recent average)" : "Decode (live)",
                               value: MetricFormat.number(halogen ? m?.avg_gen_tps : store.liveDecode[host], suffix: " tok/s"))
                    MetricTrend(points: store.history["\(host)/decode"] ?? [], color: .green, label: "Decode tokens per second", now: now)
                }
                MetricTile(title: halogen ? "Prefill (recent average)" : "Prefill (finished requests)",
                           value: MetricFormat.number(halogen ? m?.avg_prompt_tps : store.livePrefill[host], suffix: " tok/s", digits: 0))
                    .help(halogen ? "Halogen's average over recent requests." : "Prompt tokens are counted when a request finishes, so this moves in steps.")
            }
            Divider()
            HStack {
                MetricTile(title: "Context (served)", value: b?.served_context.map {
                    ModelCardFacts.contextTitle(ctx: $0, backend: b?.engine) } ?? "—")
                    .help("Reported by the running engine, not the catalog.")
                MetricTile(title: "Running / waiting", value: "\(MetricFormat.number(m?.active, digits: 0)) / \(MetricFormat.number(m?.queued, digits: 0))")
                MetricTile(title: halogen ? "KV pool" : "KV cache", value: MetricFormat.number(m?.kv_pct, suffix: "%"))
                if halogen {
                    MetricTile(title: "Draft acceptance", value: MetricFormat.number(m?.draft_accept_pct, suffix: "%", digits: 0))
                }
            }
            if b?.engine == "cluster" {
                Text("The cluster's llama-server publishes no counters unless it runs with --metrics; — means not reported.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.15)))
    }
}

/// An always-on service (ADR 0019) on the Overview: same frame as a halo-ctl workload card.
struct StrixServiceWorkloadCard: View {
    @ObservedObject var store: StrixStore
    let host: String
    let service: StrixService
    let now: Date
    private var m: StrixMetrics? { service.metrics }
    private var embeddings: Bool { (service.outputs ?? []).contains("embeddings") }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(service.label).font(.headline).textSelection(.enabled)
                    Text("\(host) · Always on · \(service.unit)").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                ReadingState(state: store.readingState(host, now: now) == "stale" ? "stale" : service.phase)
            }
            if let url = service.url {
                Text(url).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary).textSelection(.enabled)
            }
            HStack {
                MetricTile(title: "Model", value: service.model ?? "—")
                MetricTile(title: "Context (served)", value: service.served_context.map {
                    ModelCardFacts.contextTitle(ctx: $0, backend: "service") } ?? "—")
                    .help("Reported by the running server, not the catalog.")
                if !embeddings {
                    MetricTile(title: "Running / waiting", value: "\(MetricFormat.number(m?.active, digits: 0)) / \(MetricFormat.number(m?.queued, digits: 0))")
                    MetricTile(title: "KV cache", value: MetricFormat.number(m?.kv_pct, suffix: "%"))
                }
            }
            Text(embeddings ? "Embeddings endpoint. systemd keeps it up; spark-serve never starts or stops it."
                            : "systemd keeps it up; spark-serve never starts or stops it. — means not reported.")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.secondary.opacity(0.15)))
    }
}
