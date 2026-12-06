import SwiftUI
import AppKit
import Foundation

// MARK: - Models

struct ModelEntry: Identifiable, Codable {
    let id: String
    let label: String
    let aliases: [String]
    let served_name: String
    let ctx: Int
    let image: String
    let notes: String
    let wrapper: String
    let hermes_provider: String
    let backend: String?
    let topology: String?
    var performance: ModelPerformance? = nil
    var quant: String? = nil
    var quant_bits: Double? = nil
    var quant_scope: String? = nil
    var quant_detail: String? = nil
    var modalities: [String]? = nil
    /// What a card-only batch job produces (e.g. video + audio); nil for servers.
    var outputs: [String]? = nil
    /// false: a catalog card spark-serve never starts (ADR 0017). nil (older CLIs) means launchable.
    var launch: Bool? = nil
    var launch_note: String? = nil
    var home_host: String? = nil
    var home_node: String? = nil
    /// Batch entries (ADR 0018): the job options the Run form offers.
    var batch: BatchForm? = nil
    var ranking: ModelRanking? = nil
    /// Strix entries only: the name halo-ctl takes and lists for this model.
    var ctl_id: String? = nil
    /// Strix always-on services (ADR 0019): the systemd unit, and `<engine>:<id>` disk copies the card stands for.
    var unit: String? = nil
    var covers: [String]? = nil
    /// Strix cluster cards that run llama-server on their own box alone (no RPC worker on the peer).
    var solo: Bool? = nil
    /// YYYY-MM-DD the entry last changed, and where that date came from (spark_serve_freshness.py).
    var updated: String? = nil
    var updated_source: String? = nil
}

extension ModelEntry {
    /// False for the Spark a home_node-pinned card must not start on.
    func startsOn(_ node: String) -> Bool {
        guard let home = home_node, home == "head" || home == "worker" else { return true }
        return node == home
    }
}

/// `list --json` "batch": options for a batch entry's Run form (ADR 0018).
struct BatchForm: Codable {
    var resolutions: [String]
    var aspects: [String]
    var duration_min: Int
    var duration_max: Int
    var default_resolution: String? = nil
    var default_aspect: String? = nil
    var default_duration: Int
    var default_seed: Int
    var expected_minutes: Double? = nil
}

/// The Spark-side supervisor's state.json for one batch job.
struct BatchJobState: Codable {
    var phase: String? = nil
    var result: String? = nil
    var restore: String? = nil
    var error: String? = nil
    var restore_error: String? = nil
    var output_bytes: Int? = nil
    var started_at: Double? = nil
    var ended_at: Double? = nil
}

/// `status --json` "batch": the latest batch job, as the Mac last saw it.
struct BatchJobView: Codable {
    let id: String
    let model: String
    var label: String? = nil
    let host: String
    let output: String
    var previous: String? = nil
    var previous_node: String? = nil
    var closed: Bool? = nil
    var unreachable: Bool? = nil
    var launched_at: Double? = nil
    var job: BatchJobState? = nil
}

/// Pure wording for the batch Run form and status row; covered by gui/tests.
enum BatchFacts {
    static func isActive(_ j: BatchJobView) -> Bool {
        if j.closed == true { return false }
        return !(j.job?.phase == "finished" && ["ok", "failed", "none"].contains(j.job?.restore ?? ""))
    }

    static func title(_ j: BatchJobView, now: Double = Date().timeIntervalSince1970) -> String {
        let name = j.label ?? j.model
        let s = j.job
        if j.unreachable == true && isActive(j) {
            return "\(name): \(j.host) unreachable; last seen \(s?.phase ?? "starting")"
        }
        switch s?.phase ?? "starting" {
        case "running":
            let start = s?.started_at ?? j.launched_at ?? now
            return "\(name): rendering on \(j.host) · \(max(0, Int((now - start) / 60))) min"
        case "stopping":
            return "\(name): stopping the job on \(j.host)"
        case "restoring":
            return "\(name): job \(s?.result ?? "ended"); bringing back \(j.previous ?? "the previous model")"
        case "finished":
            let back: String
            switch s?.restore {
            case "ok": back = "; \(j.previous ?? "previous model") is back"
            case "failed": back = "; restoring \(j.previous ?? "the previous model") FAILED"
            default: back = ""
            }
            return "\(name): job \(s?.result ?? "ended")\(back)"
        default:
            return "\(name): starting on \(j.host)"
        }
    }

    static func confirmMessage(model: ModelEntry, serving: String, form: BatchForm) -> String {
        let minutes = form.expected_minutes.map { "about \(Int($0)) min" } ?? "a while"
        let stop = serving == "nothing" ? "Nothing is serving now." : "This stops \(serving) on both Sparks first."
        return "\(stop) \(model.label) then renders on \(model.home_host ?? "its Spark") (\(minutes)), "
            + "and the Spark brings \(serving == "nothing" ? "nothing" : serving) back by itself when the job ends, "
            + "even if this Mac is offline."
    }
}

/// `spark-serve about --json`: when this checkout (and its local catalog) last changed.
struct AppAbout: Codable {
    var source: String? = nil
    var short: String? = nil
    var branch: String? = nil
    var dirty: Bool? = nil
    var committed_at: String? = nil
    var updated: String? = nil
    var catalog_saved: String? = nil
}

/// TCP ports are digits only (":8107"), never a locale thousands separator (":8,107").
/// SwiftUI `Text(":\(port)")` uses LocalizedStringKey, which groups integers in en_US.
enum PortFormat {
    static func plain(_ port: Int) -> String { String(port) }
    static func colon(_ port: Int) -> String { ":" + String(port) }
}

/// Pure formatting for the header and card "Updated" lines; covered by gui/tests.
enum FreshnessFacts {

    private static let isoDay: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()
    private static let longDay: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        f.dateFormat = "MMM d, yyyy"
        return f
    }()

    /// "2026-10-30" -> "Oct 30, 2026"; anything else passes through unchanged.
    static func longDate(_ day: String) -> String {
        guard let date = isoDay.date(from: day) else { return day }
        return longDay.string(from: date)
    }

    /// "Updated Oct 30, 2026 · a17400e", or nil before the backend answers.
    static func headerTitle(_ about: AppAbout?) -> String? {
        guard let about, let day = about.updated else { return nil }
        var parts = ["Updated \(longDate(day))"]
        if let short = about.short { parts.append(about.dirty == true ? "\(short)+" : short) }
        return parts.joined(separator: " · ")
    }

    static func headerHelp(_ about: AppAbout?, builtAt: Date?) -> String {
        guard let about else { return "" }
        var lines: [String] = []
        if about.source == "git" {
            let branch = about.branch.map { " on \($0)" } ?? ""
            lines.append("Last commit \(about.short ?? "?")\(branch), \(about.committed_at ?? about.updated ?? "?")")
            if about.dirty == true { lines.append("The checkout also has uncommitted changes (+).") }
        } else if about.updated != nil {
            lines.append("Not a git checkout; spark-serve script saved \(about.updated!)")
        }
        if let saved = about.catalog_saved { lines.append("models.toml saved \(saved)") }
        if let builtAt { lines.append("This app was built \(isoDay.string(from: builtAt))") }
        return lines.joined(separator: "\n")
    }

    /// Card line: "Updated 2026-10-30".
    static func cardTitle(_ model: ModelEntry) -> String? {
        model.updated.map { "Updated \($0)" }
    }

    static func cardHelp(_ model: ModelEntry) -> String {
        switch model.updated_source {
        case "catalog field": return "From the entry's `updated` field in models.toml."
        case "measured": return "Date the entry was last measured (measured-performance.json)."
        case "models.toml saved": return "Local-only or locally edited entry: date models.toml was last saved."
        case let source? where source.hasPrefix("commit "):
            return "Last git \(source) touching this entry in models.example.toml."
        default: return ""
        }
    }

    /// Build time of the running binary, for the header tooltip.
    static var builtAt: Date? {
        guard let path = Bundle.main.executablePath,
              let attrs = try? FileManager.default.attributesOfItem(atPath: path) else { return nil }
        return attrs[.modificationDate] as? Date
    }
}

/// Catalog-relative score from spark_serve_ranking.py; `best` marks the starred card.
struct ModelRanking: Codable {
    let score: Double
    let parts: [String: Double]
    let weights: [String: Double]
    let best: Bool
}

/// Fixed-protocol decode measurement from tools/catalog_tps_bench.py.
/// Optional fields carry a manual measurement that used a different prompt (ADR 0020).
struct ModelPerformance: Codable {
    let measured_at: String
    let single_stream_tokens_per_second: Double?
    let single_stream_ttft_seconds: Double?
    /// Absent on single-stream-only measurements (the Mac smoke rows).
    var concurrent_streams: Int? = nil
    let concurrent_aggregate_tokens_per_second: Double?
    var served_context: Int? = nil
    var prefill_tokens_per_second: Double? = nil
    var prefill_prompt_tokens: Int? = nil
    var prefill_approximate: Bool? = nil
    /// "cached" when single_stream_ttft_seconds is a cached time to first token.
    var ttft_kind: String? = nil
    var protocol_note: String? = nil
    /// Mean package power during the single-stream decode window, and decode tok/s ÷ that power.
    var watts: Double? = nil
    var tokens_per_joule: Double? = nil
    /// Which power figure `watts` is, e.g. "macmon all_power (CPU+GPU+ANE)".
    var power_source: String? = nil
    /// Date of the power capture when it differs from `measured_at` (a later short decode rerun).
    var power_measured_at: String? = nil
}

enum ModelFamily: String, CaseIterable, Identifiable {
    case deepSeek = "DeepSeek"
    case glm = "GLM"
    case qwen = "Qwen"
    case inkling = "Inkling 2 Mini"

    var id: String { rawValue }

    static func of(_ model: ModelEntry) -> ModelFamily? {
        let id = model.id.lowercased()
        let label = model.label.lowercased()
        if id.hasPrefix("glm") || label.hasPrefix("glm") { return .glm }
        if id.hasPrefix("qwen") || label.hasPrefix("qwen") { return .qwen }
        if id.hasPrefix("inkling") || label.hasPrefix("inkling") { return .inkling }
        if id.hasPrefix("ds") || id.contains("deepseek") || label.hasPrefix("deepseek") { return .deepSeek }
        return nil
    }
}

struct YueWorker: Codable, Identifiable {
    var id: String { host }
    let host: String
    let url: String
    let ready: Bool
    let accepting: Bool
    let busy: Bool
    let error: String?
}

struct Container: Codable {
    let id: String?
    let name: String
    let state: String
    let image: String
    let running: Bool
}

struct SparkNodeStatus: Codable, Identifiable {
    var id: String { node }
    let node: String
    let host: String
    let url: String
    let ready: Bool
    let served: String?
    let model: String?
    let backend: String?
    let runtime: String?
    let allocation_id: String?
    let phase: String?
    let error: String?
    let containers: [Container]
    let ours_running: Bool
    let port_busy: Bool
    let foreign_served: String?
    let allocation_hosts: [String]
    let can_use: Bool?

    var sharedModel: Bool { backend != "yue" && allocation_hosts.count > 1 }
    var canUseInHermes: Bool {
        ready && (can_use ?? (backend == "vllm" && (!sharedModel || node == "head")))
    }
    var transitionLabel: String? {
        switch phase {
        case "starting": return "Starting model…"
        case "draining": return "Finishing active jobs…"
        case "stopping": return "Stopping model…"
        case "rebooting": return "Restarting Spark…"
        case "powering_off": return "Shutting down Spark…"
        default: return nil
        }
    }
}

struct ClusterStatus: Codable {
    let head: String
    let worker: String
    let url: String
    let head_containers: [Container]
    let worker_containers: [Container]
    let ready: Bool
    let served: String?
    let foreign_served: String?
    let ours_running: Bool
    let vllm_running: Bool
    let port_busy: Bool
    let v1_models_raw: String
    let mode: String?
    let phase: String?
    let target: String?
    let yue_workers: [YueWorker]?
    let ready_workers: Int?
    let total_workers: Int?
    let transition_error: String?
    var nodes: [SparkNodeStatus]? = nil
    var active_node: String? = nil
    var batch: BatchJobView? = nil
}

enum HermesTarget: String, CaseIterable {
    case local, spark

    var title: String { self == .local ? "Hermes (Mac)" : "Hermes (Spark)" }

    func useArguments(node: String) -> [String] {
        ["use", "--node", node, "--hermes-target", rawValue, "--json"]
    }
}

enum BootState {
    case idle
    case launching(model: String)
    case booting(model: String, elapsed: Int)
    case rebooting(elapsed: Int)
    case shuttingDown(elapsed: Int)
    case ready(model: String, served: String?)
    case failed(message: String)
}

// MARK: - Paths

enum SparkServePaths {
    static func home() -> URL? {
        if let env = ProcessInfo.processInfo.environment["SPARK_SERVE_HOME"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        if let plist = Bundle.main.object(forInfoDictionaryKey: "SparkServeHome") as? String, !plist.isEmpty {
            return URL(fileURLWithPath: plist)
        }
        var url = Bundle.main.bundleURL
        for _ in 0..<8 {
            let cli = url.appendingPathComponent("spark-serve")
            let toml = url.appendingPathComponent("models.toml")
            if FileManager.default.isExecutableFile(atPath: cli.path),
               FileManager.default.fileExists(atPath: toml.path) {
                return url
            }
            url.deleteLastPathComponent()
        }
        return nil
    }

    static func processEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let extras = [
            "\(home)/miniconda3/bin",
            "\(home)/miniforge3/bin",
            "/opt/homebrew/bin",
            "/usr/local/bin",
        ]
        let path = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
        env["PATH"] = (extras + [path]).joined(separator: ":")
        return env
    }
}

// MARK: - CLI Runner

final class CLIRunner: ObservableObject {
    @Published var status: ClusterStatus?
    @Published var models: [ModelEntry] = []
    @Published var about: AppAbout?
    @Published var bootState: BootState = .idle
    @Published var logLines: [String] = []
    /// Same lines with a time, for the bottom ticker and its full-log popover.
    @Published var logEntries: [ActivityEntry] = []
    private var logSequence = 0
    @Published var rebootDialog = false
    @Published var shutdownDialog = false
    @Published private var isStopping = false
    @Published private(set) var preparingModel: String?
    @Published private(set) var transitionNode: String?
    @Published private var activeCommand: String?

    private let home: URL?
    private let cliPath: String
    let telemetry: TelemetryStore
    private var pollTimer: Timer?
    private var refreshInFlight = false
    private var shuttingDown = false
    private var terminationObserver: NSObjectProtocol?
    @Published private var upProcess: Process?
    private var lineBuf = Data()
    private var lastDecodeError: String?
    private var didReportHermesSelection = false

    var isBusy: Bool {
        if isStopping || upProcess != nil { return true }
        switch bootState {
        case .launching, .booting, .rebooting, .shuttingDown: return true
        default: return false
        }
    }

    var activeYueWorkers: [YueWorker] {
        status?.yue_workers?.filter { $0.busy } ?? []
    }

    var nodes: [SparkNodeStatus] { status?.nodes ?? [] }

    func canLaunch(_ model: ModelEntry) -> Bool {
        model.launch != false
    }

    /// A card pinned with home_node starts on that Spark only (the CLI refuses any other --node).
    func startsOn(_ model: ModelEntry, node: String) -> Bool {
        model.startsOn(node)
    }

    func isBatch(_ model: ModelEntry) -> Bool {
        model.backend == "batch"
    }

    var batchJob: BatchJobView? { status?.batch }

    var batchActive: Bool { batchJob.map(BatchFacts.isActive) ?? false }

    var servingSummary: String {
        let ids = servingModelIDs.sorted()
        return ids.isEmpty ? "nothing" : ids.joined(separator: ", ")
    }

    /// Batch entries start through `up` with job options; the CLI stops and restores.
    func startBatch(model: ModelEntry, prompt: String, resolution: String, aspect: String, duration: Int, seed: Int) {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("spark-serve-prompt-\(UUID().uuidString).txt")
        do {
            try prompt.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            bootState = .failed(message: "Cannot write the prompt: \(error.localizedDescription)")
            return
        }
        startUp(model: model.id, node: model.home_node ?? "worker", extraArgs: [
            "--prompt-file", url.path, "--resolution", resolution, "--aspect", aspect,
            "--duration", String(duration), "--seed", String(seed),
        ])
    }

    /// Kills the running batch job; the Spark-side supervisor still restores the previous model.
    func stopBatch() {
        guard !isBusy else { return }
        appendLog("$ spark-serve batch stop --json")
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let (out, code) = self.runResult(["batch", "stop", "--json"])
            DispatchQueue.main.async {
                for line in out.split(whereSeparator: \.isNewline) {
                    let s = String(line).trimmingCharacters(in: .whitespaces)
                    if !s.isEmpty { self.parseEvent(s, model: "batch") }
                }
                if code != 0 { self.bootState = .failed(message: "Stop job needs attention; see log") }
                self.refresh()
            }
        }
    }

    func requiresBothSparks(_ model: ModelEntry) -> Bool {
        model.backend == "yue" || model.topology != "single"
    }

    func hostName(_ node: String) -> String {
        if node == "both" { return "both Sparks" }
        return nodes.first(where: { $0.node == node })?.host
            ?? (node == "worker" ? status?.worker : status?.head)
            ?? (node == "worker" ? "sparktwo" : "sparkone")
    }

    func isChanging(_ node: SparkNodeStatus) -> Bool {
        isBusy && activeCommand != "use"
            && (transitionNode == "both" || transitionNode == node.node)
    }

    func isServing(_ node: SparkNodeStatus) -> Bool {
        node.ready && (!isChanging(node) || preparingModel != nil)
    }

    func nodeActivity(_ node: SparkNodeStatus) -> String? {
        guard isChanging(node) else { return nil }
        if isStopping { return "Stopping model…" }
        if preparingModel != nil { return "Checking selected model…" }
        switch bootState {
        case .launching: return "Starting selected model…"
        case .booting(_, let elapsed): return "Starting · \(elapsed)s"
        case .rebooting: return "Restarting Spark…"
        case .shuttingDown: return "Shutting down Spark…"
        default: return nil
        }
    }

    func modelLabel(_ node: SparkNodeStatus) -> String {
        models.first(where: { $0.id == node.model || $0.served_name == node.served })?.label
            ?? node.served ?? node.model ?? (node.ours_running ? "Model server" : "No model loaded")
    }

    var servingModelIDs: Set<String> {
        if status?.nodes != nil {
            return Set(nodes.filter { isServing($0) }.compactMap { node in
                node.model ?? models.first(where: { $0.served_name == node.served })?.id
            })
        }
        if !activeYueWorkers.isEmpty { return ["yue"] }
        if preparingModel != nil, status?.ready == true {
            return Set(models.filter { $0.served_name == status?.served }.map(\.id))
        }
        switch bootState {
        case .ready(let model, _): return [model]
        case .idle where status?.ready == true:
            return Set(models.filter { $0.served_name == status?.served }.map(\.id))
        default: return []
        }
    }

    private var yueIsDraining: Bool {
        activeYueWorkers.contains { !$0.accepting }
    }

    private var transitionIsBlocked: Bool {
        status?.phase == "failed"
    }

    var transitionNote: String? {
        guard transitionIsBlocked else { return nil }
        let target = status?.target == "none" ? "stop" : "switch to \(status?.target ?? "the requested workload")"
        if yueIsDraining {
            return "The \(target) is blocked while YuE finishes active renders. Retry when they finish."
        }
        return status?.transition_error ?? "The \(target) needs attention."
    }

    var retainedServingNote: String? {
        if preparingModel != nil, !nodes.isEmpty {
            let hosts = nodes.filter { isServing($0) }.map(\.host)
            return hosts.isEmpty ? nil : "Still serving on \(hosts.joined(separator: " and "))"
        }
        guard preparingModel != nil, status?.ready == true, let served = status?.served else { return nil }
        return "Still serving \(served)"
    }

    private var serverNotResponding: Bool {
        if !nodes.isEmpty {
            return !isBusy && nodes.contains { !$0.ready && $0.ours_running && $0.transitionLabel == nil }
        }
        return !isBusy && status?.ready == false
            && (status?.vllm_running == true || status?.ours_running == true)
    }

    var badgeColor: Color {
        if case .failed = bootState { return .red }
        if isBusy || yueIsDraining { return .orange }
        if transitionIsBlocked { return .red }
        if serverNotResponding { return .orange }
        if !nodes.isEmpty {
            if nodes.contains(where: { $0.ready }) { return .green }
            return nodes.contains(where: { $0.ours_running || $0.error != nil }) ? .orange : .gray
        }
        switch bootState {
        case .ready: return .green
        case .booting, .launching, .rebooting, .shuttingDown: return .orange
        case .failed: return .red
        case .idle:
            if status?.ready == true { return .green }
            if !activeYueWorkers.isEmpty || status?.foreign_served != nil { return .orange }
            return .gray
        }
    }

    var badgeText: String {
        if activeCommand == "use", isBusy { return "connecting Hermes…" }
        if isStopping { return "stopping \(hostName(transitionNode ?? "both"))" }
        switch bootState {
        case .failed(let message): return message
        case .booting(_, let elapsed):
            return transitionNode.map { "starting \(hostName($0)) (\(elapsed)s)" } ?? "booting (\(elapsed)s)"
        case .rebooting(let elapsed): return "rebooting Sparks (\(elapsed)s)"
        case .shuttingDown(let elapsed): return "shutting down Sparks (\(elapsed)s)"
        case .launching(let model): return preparingModel == nil ? "starting \(model)…" : "checking \(model)…"
        default: break
        }
        if yueIsDraining {
            return "YuE draining · \(activeYueWorkers.count) active"
        }
        if transitionIsBlocked {
            return activeYueWorkers.isEmpty ? "Switch blocked" : "YuE rendering · switch blocked"
        }
        if serverNotResponding { return "server not responding" }
        if !nodes.isEmpty {
            let count = nodes.filter { $0.ready }.count
            return count == 0 ? "Sparks idle" : "\(count) \(count == 1 ? "Spark" : "Sparks") serving"
        }
        if status?.mode == "yue", status?.phase == "ready" {
            let ready = status?.ready_workers ?? 0
            let total = status?.total_workers ?? 2
            return "YuE \(ready)/\(total) ready · \(activeYueWorkers.count) busy"
        }
        if !activeYueWorkers.isEmpty {
            return "YuE rendering · \(activeYueWorkers.count) active"
        }
        switch bootState {
        case .ready(_, let served): return "serving \(served ?? "")"
        case .booting(_, let elapsed): return "booting (\(elapsed)s)"
        case .rebooting(let elapsed): return "rebooting Sparks (\(elapsed)s)"
        case .shuttingDown(let elapsed): return "shutting down Sparks (\(elapsed)s)"
        case .launching(let model): return "starting \(model)…"
        case .failed(let message): return message
        case .idle:
            if let status, status.ready {
                return "serving \(status.served ?? "")"
            }
            if let foreign = status?.foreign_served {
                return "foreign: \(foreign)"
            }
            return "cluster idle"
        }
    }

    init() {
        let resolvedHome = SparkServePaths.home()
        home = resolvedHome
        cliPath = resolvedHome?.appendingPathComponent("spark-serve").path ?? ""
        telemetry = TelemetryStore(home: resolvedHome)
        terminationObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: .main
        ) { [weak self] _ in self?.shutdown() }
        startPolling()
        telemetry.start()
    }

    deinit {
        if let terminationObserver { NotificationCenter.default.removeObserver(terminationObserver) }
        shutdown()
    }

    func shutdown() {
        shuttingDown = true
        stopPolling()
        telemetry.stop()
        if upProcess?.isRunning == true { upProcess?.terminate() }
    }

    func refresh(reloadAbout: Bool = false) {
        // A slow SSH status request must not accumulate behind timer/UI refreshes.
        guard Thread.isMainThread else {
            DispatchQueue.main.async { [weak self] in self?.refresh(reloadAbout: reloadAbout) }
            return
        }
        guard !shuttingDown, !refreshInFlight else { return }
        refreshInFlight = true
        // Checkout date is local git only; fetch once at load and on a manual Refresh.
        let needAbout = reloadAbout || about == nil
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            if self.cliPath.isEmpty || !FileManager.default.isExecutableFile(atPath: self.cliPath) {
                DispatchQueue.main.async {
                    self.refreshInFlight = false
                    self.bootState = .failed(message: "CLI not found. Set SPARK_SERVE_HOME to the repo root.")
                }
                return
            }
            let models = self.decode(["list", "--json"], as: [ModelEntry].self) ?? []
            let about = needAbout ? self.decode(["about", "--json"], as: AppAbout.self) : nil
            let status = self.decode(["status", "--json"], as: ClusterStatus.self)
            DispatchQueue.main.async {
                self.refreshInFlight = false
                guard !self.shuttingDown else { return }
                self.models = models
                if let about { self.about = about }
                self.status = status
                self.syncBootState(with: status)
            }
        }
    }

    func startPolling(interval: TimeInterval = 15) {
        stopPolling()
        pollTimer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
            guard let self else { return }
            if case .rebooting = self.bootState { return }
            if case .shuttingDown = self.bootState { return }
            self.refresh()
        }
        refresh()
    }

    func stopPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    func startUp(model: String, node: String? = nil, noHermes: Bool = true, extraArgs: [String] = []) {
        guard !isBusy else { return }
        let entry = models.first { $0.id == model }
        let target = entry.map { requiresBothSparks($0) } == true ? "both" : (node ?? "head")
        transitionNode = target
        activeCommand = "up"
        preparingModel = nil
        bootState = .launching(model: model)
        logLines = []
        lineBuf = Data()
        lastDecodeError = nil

        var args: [String] = ["up", model, "--node", target, "--json"]
        if noHermes { args.append("--no-hermes") }
        args += extraArgs

        let process = makeProcess(args)
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        upProcess = process

        do {
            try process.run()
        } catch {
            bootState = .failed(message: "Failed to launch: \(error.localizedDescription)")
            upProcess = nil
            activeCommand = nil
            return
        }

        observeProcess(process, pipe: pipe, model: model) { runner, statusCode in
            runner.finishUp(statusCode: statusCode)
        }
    }

    func stop(node: String = "both", cancelJobs: Bool = false) {
        guard !isBusy else {
            appendLog("A mode transition is already running. Wait for it to finish before stopping.")
            return
        }
        preparingModel = nil
        transitionNode = node
        activeCommand = "stop"
        bootState = .idle
        var args = ["stop", "--node", node, "--json"]
        if cancelJobs { args.append("--cancel-jobs") }
        appendLog("$ spark-serve \(args.joined(separator: " "))")
        isStopping = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let (out, code) = self.runResult(args)
            DispatchQueue.main.async {
                for line in out.split(whereSeparator: \.isNewline) {
                    let s = String(line).trimmingCharacters(in: .whitespaces)
                    if !s.isEmpty { self.parseEvent(s, model: "stop") }
                }
                self.isStopping = false
                if code == 0 { self.bootState = .idle }
                else if case .failed = self.bootState { }
                else { self.bootState = .failed(message: "Stop needs attention; see log") }
                self.activeCommand = nil
                self.refresh()
            }
        }
    }

    func useInHermes(node: String, target: HermesTarget = .local) {
        guard !isBusy, nodes.first(where: { $0.node == node })?.canUseInHermes == true else { return }
        activeCommand = "use"
        transitionNode = node
        preparingModel = nil
        bootState = .idle
        lineBuf = Data()
        didReportHermesSelection = false
        let process = makeProcess(target.useArguments(node: node))
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        upProcess = process
        appendLog("  connecting \(target.title) to \(hostName(node))…")
        do { try process.run() }
        catch {
            bootState = .failed(message: "Could not connect \(target.title): \(error.localizedDescription)")
            upProcess = nil
            activeCommand = nil
            return
        }
        observeProcess(process, pipe: pipe, model: "use") { runner, code in
            if code == 0 {
                runner.bootState = .idle
                if !runner.didReportHermesSelection {
                    runner.appendLog("  \(target.title) now uses \(runner.hostName(node))")
                }
            } else if case .failed = runner.bootState { }
            else { runner.bootState = .failed(message: "\(target.title) connection failed; see log") }
            runner.activeCommand = nil
        }
    }

    func requestReboot() {
        openMainWindow()
        rebootDialog = true
    }

    func requestShutdown() {
        openMainWindow()
        shutdownDialog = true
    }

    func reboot(cancelJobs: Bool, sudoPassword: String) {
        guard !isBusy else { return }
        preparingModel = nil
        transitionNode = "both"
        activeCommand = "reboot"
        bootState = .rebooting(elapsed: 0)
        logLines = []
        lineBuf = Data()
        lastDecodeError = nil
        appendLog("$ spark-serve reboot --json")

        var args: [String] = ["reboot", "--json", "--sudo-password-stdin"]
        if cancelJobs { args.append("--cancel-jobs") }

        let process = makeProcess(args)
        let outPipe = Pipe()
        let inPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = outPipe
        process.standardInput = inPipe
        upProcess = process

        do {
            try process.run()
        } catch {
            bootState = .failed(message: "Failed to reboot: \(error.localizedDescription)")
            upProcess = nil
            activeCommand = nil
            return
        }

        let payload = (sudoPassword + "\n").data(using: .utf8) ?? Data([0x0a])
        inPipe.fileHandleForWriting.write(payload)
        try? inPipe.fileHandleForWriting.close()

        observeProcess(process, pipe: outPipe, model: "reboot") { runner, statusCode in
            if case .rebooting = runner.bootState {
                runner.bootState = statusCode == 0
                    ? .idle
                    : .failed(message: "reboot exited \(statusCode)")
            }
        }
    }

    func shutdownSparks(cancelJobs: Bool, sudoPassword: String) {
        guard !isBusy else { return }
        preparingModel = nil
        transitionNode = "both"
        activeCommand = "shutdown"
        bootState = .shuttingDown(elapsed: 0)
        logLines = []
        lineBuf = Data()
        lastDecodeError = nil
        appendLog("$ spark-serve shutdown --json")

        var args: [String] = ["shutdown", "--json", "--sudo-password-stdin"]
        if cancelJobs { args.append("--cancel-jobs") }

        let process = makeProcess(args)
        let outPipe = Pipe()
        let inPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = outPipe
        process.standardInput = inPipe
        upProcess = process

        do {
            try process.run()
        } catch {
            bootState = .failed(message: "Failed to shut down: \(error.localizedDescription)")
            upProcess = nil
            activeCommand = nil
            return
        }

        let payload = (sudoPassword + "\n").data(using: .utf8) ?? Data([0x0a])
        inPipe.fileHandleForWriting.write(payload)
        try? inPipe.fileHandleForWriting.close()

        observeProcess(process, pipe: outPipe, model: "shutdown") { runner, statusCode in
            if case .shuttingDown = runner.bootState {
                runner.bootState = statusCode == 0
                    ? .idle
                    : .failed(message: "shutdown exited \(statusCode)")
            }
        }
    }

    func openMainWindow() {
        NSApp.activate(ignoringOtherApps: true)
        if let window = NSApplication.shared.windows.first(where: { $0.title == "spark-serve" }) {
            window.makeKeyAndOrderFront(nil)
        }
    }

    private func syncBootState(with status: ClusterStatus?) {
        guard let status else { return }
        switch bootState {
        case .launching, .booting, .rebooting, .shuttingDown:
            // The owned CLI reports readiness and failures. A concurrent status
            // request can still describe an earlier attempt at the same model.
            return
        case .ready:
            if !status.ready {
                bootState = .idle
            }
        case .failed:
            break
        case .idle:
            if status.ready, let served = status.served {
                let mid = models.first(where: { $0.served_name == served || $0.id == served })?.id ?? served
                bootState = .ready(model: mid, served: served)
            }
        }
    }

    private func finishUp(statusCode: Int32) {
        switch bootState {
        case .ready, .failed, .rebooting, .shuttingDown:
            return
        case .launching, .booting:
            if statusCode != 0 {
                bootState = .failed(message: "up exited \(statusCode)")
            } else {
                bootState = .idle
            }
        case .idle:
            if statusCode != 0 {
                bootState = .failed(message: "up exited \(statusCode)")
            }
        }
    }

    private func observeProcess(
        _ process: Process, pipe: Pipe, model: String,
        didExit: @escaping (CLIRunner, Int32) -> Void
    ) {
        // Drain stdout through EOF before finishing. A termination handler can
        // otherwise detach the reader before its final error event is consumed.
        DispatchQueue.global(qos: .utility).async { [weak self] in
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty { break }
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.upProcess === process else { return }
                    self.consumeStdout(data, model: model)
                }
            }
            process.waitUntilExit()
            let statusCode = process.terminationStatus
            DispatchQueue.main.async { [weak self] in
                guard let self, self.upProcess === process else { return }
                self.flushStdout(model: model)
                self.upProcess = nil
                didExit(self, statusCode)
                self.activeCommand = nil
                self.refresh()
            }
        }
    }

    private func consumeStdout(_ chunk: Data, model: String) {
        if chunk.isEmpty { return }
        lineBuf.append(chunk)
        let nl = Data([0x0a])
        while let range = lineBuf.range(of: nl) {
            let lineData = lineBuf.subdata(in: lineBuf.startIndex..<range.lowerBound)
            lineBuf.removeSubrange(lineBuf.startIndex..<range.upperBound)
            if let line = String(data: lineData, encoding: .utf8) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    parseEvent(trimmed, model: model)
                }
            }
        }
    }

    private func flushStdout(model: String) {
        if lineBuf.isEmpty { return }
        if let line = String(data: lineBuf, encoding: .utf8) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                parseEvent(trimmed, model: model)
            }
        }
        lineBuf = Data()
    }

    private func parseEvent(_ line: String, model: String) {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let event = obj["event"] as? String else {
            appendLog(line)
            return
        }
        switch event {
        case "preflight":
            preparingModel = obj["model"] as? String ?? model
            let host = obj["host"] as? String ?? "Spark"
            let detail = obj["detail"] as? String ?? "checking prepared model"
            if detail == "passed" {
                appendLog("  preparation checks passed on \(host)")
            } else {
                appendLog("  preparing \(preparingModel ?? model) on \(host): \(detail)")
            }
        case "start":
            preparingModel = nil
            let label = obj["label"] as? String ?? model
            if model == "reboot" || obj["model"] as? String == "reboot" {
                appendLog("── Reboot both Sparks ──")
            } else if model == "shutdown" || obj["model"] as? String == "shutdown" {
                appendLog("── Shut down both Sparks ──")
            } else {
                appendLog("── Starting \(label) (\(model)) ──")
            }
        case "stop":
            preparingModel = nil
            if let host = obj["host"] as? String {
                appendLog("  stop \(host)")
            }
        case "stopped":
            let hosts = obj["hosts"] as? [String] ?? []
            let target = hosts.isEmpty
                ? hostName(obj["node"] as? String ?? transitionNode ?? "both")
                : hosts.joined(separator: " and ")
            appendLog("  stopped \(target)")
        case "desktop_gpu_context":
            let host = obj["host"] as? String ?? "Spark"
            appendLog("  \(host): remote desktop session retained")
        case "reboot":
            if let host = obj["host"] as? String {
                appendLog("  reboot \(host): \(obj["output"] as? String ?? "issued")")
            }
        case "poweroff":
            if let host = obj["host"] as? String {
                appendLog("  power off \(host): \(obj["output"] as? String ?? "issued")")
            }
        case "host_down":
            if let host = obj["host"] as? String {
                appendLog("  \(host) going down")
            }
        case "host_up":
            if let host = obj["host"] as? String {
                appendLog("  \(host) is up")
            }
        case "rebooted":
            bootState = .idle
            appendLog("  both Sparks are back")
        case "powered_off":
            bootState = .idle
            appendLog("  both Sparks are powered off")
        case "drop_caches":
            if let host = obj["host"] as? String {
                appendLog("  drop_caches \(host): \(obj["output"] as? String ?? "")")
            }
        case "worker_start":
            let host = obj["host"] as? String ?? ""
            let output = (obj["output"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if output.hasPrefix("skipped") {
                appendLog("  worker \(output): \(host)")
            } else {
                appendLog("  worker started: \(host)")
            }
        case "worker_ready":
            appendLog("  YuE worker ready: \(obj["host"] as? String ?? "") (\(jsonInt(obj, "ready_workers") ?? 0)/\(jsonInt(obj, "total_workers") ?? 2))")
        case "head_start":
            appendLog("  head started")
        case "startup_diagnostics":
            let host = obj["host"] as? String ?? "runtime"
            appendLog("── Startup diagnostics: \(host) ──")
            if let output = obj["output"] as? String {
                for line in output.split(separator: "\n", omittingEmptySubsequences: false) {
                    appendLog(String(line))
                }
            }
        case "hermes":
            if let detail = obj["detail"] as? String {
                appendLog("  hermes: \(detail)")
            }
        case "selected":
            let host = obj["host"] as? String ?? hostName(obj["node"] as? String ?? "head")
            let served = obj["served"] as? String
            let label = models.first(where: { $0.served_name == served })?.label ?? served
            let target = HermesTarget(rawValue: obj["hermes_target"] as? String ?? "local") ?? .local
            let destination = (obj["hermes_host"] as? String).map { " on \($0)" } ?? ""
            appendLog("  \(target.title)\(destination) uses \(host)\(label.map { ": \($0)" } ?? "")")
            didReportHermesSelection = true
        case "waiting":
            if case .rebooting = bootState {
                appendLog("  waiting for SSH …")
            } else if case .shuttingDown = bootState {
                appendLog("  waiting for Sparks to power off …")
            } else {
                bootState = .booting(model: model, elapsed: 0)
                appendLog("  waiting for \(obj["ready_path"] as? String ?? "runtime readiness") …")
            }
        case "poll":
            if let elapsed = jsonInt(obj, "elapsed") {
                if case .rebooting = bootState {
                    bootState = .rebooting(elapsed: elapsed)
                } else if case .shuttingDown = bootState {
                    bootState = .shuttingDown(elapsed: elapsed)
                } else {
                    bootState = .booting(model: model, elapsed: elapsed)
                }
            }
        case "ready":
            let served = obj["served"] as? String ?? model
            bootState = .ready(model: model, served: served)
            appendLog("  ready — serving \(served)")
        case "timeout":
            if case .rebooting = bootState {
                bootState = .failed(message: "Timed out waiting for Sparks to return")
            } else if case .shuttingDown = bootState {
                bootState = .failed(message: "Timed out waiting for Sparks to power off")
            } else {
                bootState = .failed(message: "Timed out waiting for runtime readiness")
            }
            appendLog("  timeout")
        case "error":
            let detail = obj["detail"] as? String ?? "error"
            bootState = .failed(message: detail)
            appendLog("  error: \(detail)")
        case "launched":
            appendLog("  launched (--no-wait)")
            bootState = .idle
        default:
            appendLog(line)
        }
    }

    private func jsonInt(_ obj: [String: Any], _ key: String) -> Int? {
        if let i = obj[key] as? Int { return i }
        if let n = obj[key] as? NSNumber { return n.intValue }
        return nil
    }

    private func appendLog(_ line: String) {
        logLines.append(line)
        if logLines.count > 400 {
            logLines.removeFirst(logLines.count - 400)
        }
        appendActivity(&logEntries, line, source: "Spark", cap: 400, next: &logSequence)
    }

    private func decode<T: Decodable>(_ args: [String], as type: T.Type) -> T? {
        let out = runRaw(args)
        guard let data = out.data(using: .utf8), !data.isEmpty else { return nil }
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            let msg = "decode \(args.joined(separator: " ")): \(error.localizedDescription)"
            if lastDecodeError != msg {
                lastDecodeError = msg
                DispatchQueue.main.async { [weak self] in
                    self?.appendLog(msg)
                }
            }
            return nil
        }
    }

    private func makeProcess(_ args: [String]) -> Process {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: cliPath)
        process.arguments = args
        process.currentDirectoryURL = home
        process.environment = SparkServePaths.processEnvironment()
        return process
    }

    @discardableResult
    private func runRaw(_ args: [String]) -> String {
        return runResult(args).0
    }

    private func runResult(_ args: [String]) -> (String, Int32) {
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

// MARK: - App

struct SparkServeApp: App {
    @StateObject private var runner = CLIRunner()
    // One Strix store for the window and the menu bar, read even with no window open.
    @StateObject private var strix = StrixStore(poll: true)
    @StateObject private var macos = MacOSStore(poll: true)
    @StateObject private var macmini = MacMiniStore(poll: true)
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        Window("spark-serve", id: "main") {
            MainView()
                .environmentObject(runner)
                .environmentObject(strix)
                .environmentObject(macos)
                .environmentObject(macmini)
                .frame(minWidth: 900, minHeight: 660)
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1120, height: 800)

        MenuBarExtra {
            MenuBarView()
                .environmentObject(runner)
                .environmentObject(strix)
                .environmentObject(macos)
        } label: {
            MenuBarLabel()
                .environmentObject(runner)
        }
    }
}

class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            sender.windows.first(where: { $0.title == "spark-serve" })?.makeKeyAndOrderFront(nil)
        }
        return true
    }
}

// MARK: - Menu Bar Label

struct MenuBarLabel: View {
    @EnvironmentObject var runner: CLIRunner

    var body: some View {
        HStack(spacing: 4) {
            Circle()
                .fill(runner.badgeColor)
                .frame(width: 8, height: 8)
            Text("spark")
                .font(.system(size: 11, weight: .medium))
        }
    }
}

// MARK: - Menu Bar Content

struct MenuBarView: View {
    @EnvironmentObject var runner: CLIRunner
    @EnvironmentObject var strix: StrixStore
    @EnvironmentObject var macos: MacOSStore

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Circle()
                    .fill(runner.badgeColor)
                    .frame(width: 10, height: 10)
                Text(runner.badgeText)
                    .font(.system(size: 12, weight: .medium))
                    .lineLimit(2)
            }
            .padding(.bottom, 4)

            if runner.status?.foreign_served != nil, runner.status?.ready != true {
                Text("Stop the foreign process on :8000 before up.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8)
            }

            Divider()

            ForEach(runner.nodes) { node in
                HStack {
                    Circle().fill(runner.isServing(node) ? Color.green : Color.secondary).frame(width: 7, height: 7)
                    Text(node.host).font(.caption.weight(.medium))
                    Spacer()
                    Text(runner.modelLabel(node)).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                .padding(.horizontal, 8)
            }

            ForEach(runner.models.filter { runner.canLaunch($0) && !runner.isBatch($0) }) { m in
                if runner.requiresBothSparks(m) {
                    Button("\(m.label) · both Sparks") {
                        runner.openMainWindow()
                        runner.startUp(model: m.id, node: "both")
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 8)
                    .disabled(runner.isBusy)
                } else {
                    Menu(m.label) {
                        ForEach(["head", "worker"].filter { runner.startsOn(m, node: $0) }, id: \.self) { node in
                            Button("Start on \(runner.hostName(node))") {
                                runner.openMainWindow()
                                runner.startUp(model: m.id, node: node)
                            }
                            .disabled(runner.nodes.first(where: { $0.node == node })?.sharedModel == true)
                        }
                    }
                    .padding(.horizontal, 8)
                    .disabled(runner.isBusy)
                }
            }

            Divider()

            Button("Stop both Sparks") {
                runner.stop()
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .disabled(runner.isBusy)

            Button("Restart Sparks…") {
                runner.requestReboot()
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .disabled(runner.isBusy)

            Button("Shutdown both Sparks…") {
                runner.requestShutdown()
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .disabled(runner.isBusy)

            StrixMenuSection(store: strix)
            MacOSMenuSection(store: macos)

            Divider()

            Button("Open spark-serve window") {
                runner.openMainWindow()
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)

            Button("Quit") {
                NSApp.terminate(nil)
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
        }
        .padding(.vertical, 6)
        .frame(width: 340)
    }

    private func fmtCtx(_ n: Int) -> String {
        if n >= 1_048_576 { return "1M ctx" }
        if n >= 262_144 { return "262k ctx" }
        if n >= 32_768 { return "\(n / 1024)k ctx" }
        return "\(n) ctx"
    }
}

// MARK: - Main Window

struct MainView: View {
    @EnvironmentObject var runner: CLIRunner
    @State private var selectedModel: String?
    @State private var showNotes = true
    @State private var confirmCancelJobs = false
    @State private var selectedTab = "overview"
    @EnvironmentObject var strix: StrixStore
    @EnvironmentObject var macos: MacOSStore
    @EnvironmentObject var macmini: MacMiniStore

    var body: some View {
        VStack(spacing: 12) {
            header
            Picker("Workspace", selection: $selectedTab) {
                Text("Overview").tag("overview")
                Text("NVIDIA DGX Spark").tag("models")
                Text("AMD Strix Halo").tag("strix")
                Text("Mac-Studio").tag("macos")
                Text("Mac-mini").tag("macmini")
            }
            .pickerStyle(.segmented)
            Divider()
            if selectedTab == "overview" {
                OverviewView(telemetry: runner.telemetry, strix: strix)
            } else if selectedTab == "strix" {
                StrixView(store: strix)
            } else if selectedTab == "macos" {
                MacOSView(store: macos, peer: macmini)
            } else if selectedTab == "macmini" {
                MacOSView(store: macmini, peer: macos)
            } else {
              ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if !runner.nodes.isEmpty {
                        HStack(alignment: .top, spacing: 12) {
                            ForEach(runner.nodes) { node in
                                SparkNodePanel(node: node, selectedModel: selectedEntry)
                                    .environmentObject(runner)
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Choose a model")
                            .font(.headline)
                        Text("Select a model, then choose the Spark where it should run.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        modelPicker
                    }
                    controls
                }
                .padding(2)
              }
            }
        }
        .padding(16)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            ActivityTicker(items: TickerFacts.items(runner.logEntries, strix.logEntries, macos.logEntries + macmini.logEntries),
                           history: TickerFacts.history(runner.logEntries, strix.logEntries, macos.logEntries + macmini.logEntries))
        }
        .confirmationDialog("Cancel active YuE renders and stop?", isPresented: $confirmCancelJobs) {
            Button("Cancel renders and stop", role: .destructive) { runner.stop(cancelJobs: true) }
            Button("Keep rendering", role: .cancel) { }
        } message: {
            Text("Active renders will end. Completed results are retained.")
        }
        .sheet(isPresented: $runner.rebootDialog) {
            RebootSheet()
                .environmentObject(runner)
        }
        .sheet(isPresented: $runner.shutdownDialog) {
            ShutdownSheet()
                .environmentObject(runner)
        }
        .onAppear {
            if selectedModel == nil {
                selectedModel = initialSelection
            }
        }
        .onChange(of: runner.models.count) { _ in
            if selectedModel == nil {
                selectedModel = initialSelection
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("spark-serve")
                    .font(.title2.bold())
                if let s = runner.status {
                    Text("\(s.head) + \(s.worker)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let updated = FreshnessFacts.headerTitle(runner.about) {
                    Text(updated)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .help(FreshnessFacts.headerHelp(runner.about, builtAt: FreshnessFacts.builtAt))
                }
                if let note = runner.transitionNote {
                    Text(note)
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .lineLimit(2)
                }
                if let note = runner.retainedServingNote {
                    Text(note)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let foreign = runner.status?.foreign_served, runner.status?.ready != true {
                    Text("foreign on :8000: \(foreign)")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }
            Spacer()
            HStack(spacing: 6) {
                Circle()
                    .fill(runner.badgeColor)
                    .frame(width: 10, height: 10)
                Text(runner.badgeText)
                    .font(.caption.weight(.medium))
                    .lineLimit(2)
            }
            .padding(8)
            .background(runner.badgeColor.opacity(0.12))
            .clipShape(Capsule())
        }
    }

    private var selectedEntry: ModelEntry? {
        runner.models.first(where: { $0.id == selectedModel })
    }

    private var initialSelection: String? {
        runner.nodes.first(where: { $0.node == runner.status?.active_node && $0.model != nil })?.model
            ?? runner.nodes.first(where: { $0.ready && $0.model != nil })?.model
            ?? runner.models.first?.id
    }

    private var modelPicker: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                ForEach(ModelFamily.allCases) { family in
                    modelColumn(family.rawValue, runner.models.filter { ModelFamily.of($0) == family })
                }
            }
            let other = runner.models.filter { ModelFamily.of($0) == nil }
            if !other.isEmpty {
                modelColumn("Other", other)
            }
        }
        .padding(.horizontal, BestBadge.size / 2)
        .padding(.vertical, 2)
    }

    private func modelColumn(_ title: String, _ models: [ModelEntry]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            ForEach(models) { model in
                Button {
                    selectedModel = model.id
                } label: {
                    ModelCard(
                        model: model,
                        isSelected: selectedModel == model.id,
                        isCurrent: runner.servingModelIDs.contains(model.id),
                        showNotes: showNotes
                    )
                }
                .buttonStyle(.plain)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityLabel(model.label)
                .accessibilityValue("\(selectedModel == model.id ? "Selected" : "Not selected")\(runner.servingModelIDs.contains(model.id) ? ", serving" : "")")
                .accessibilityHint("Select this model, then choose where to start it.")
            }
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder
    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let job = runner.batchJob {
                BatchStatusView(job: job)
            }
            if let selectedEntry {
                if !runner.canLaunch(selectedEntry) {
                    Text(ModelCardFacts.cardOnlyHelp(selectedEntry))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                } else if runner.isBatch(selectedEntry), let form = selectedEntry.batch {
                    BatchRunForm(model: selectedEntry, form: form)
                        .id(selectedEntry.id)
                } else if runner.requiresBothSparks(selectedEntry) {
                    HStack {
                        Button("Start on both Sparks") {
                            runner.startUp(model: selectedEntry.id, node: "both")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(runner.isBusy)
                        Text("This model uses both Sparks and replaces their current models.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                } else {
                    Text("Selected: \(selectedEntry.label). Use Start on either Spark above.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 12) {
                Button("Stop both Sparks") { runner.stop(node: "both") }
                    .buttonStyle(.bordered)
                    .tint(.red)
                    .disabled(runner.isBusy)
                Button("Restart Sparks") { runner.requestReboot() }
                    .buttonStyle(.bordered)
                    .tint(.orange)
                    .disabled(runner.isBusy)
                Button("Shutdown both Sparks") { runner.requestShutdown() }
                    .buttonStyle(.bordered)
                    .tint(.red)
                    .disabled(runner.isBusy)
                if runner.status?.yue_workers?.contains(where: { $0.busy }) == true {
                    Button("Cancel jobs & stop both") { confirmCancelJobs = true }
                        .buttonStyle(.bordered)
                        .disabled(runner.isBusy)
                }
                Button("Refresh") { runner.refresh(reloadAbout: true) }
                    .buttonStyle(.bordered)
            }
        }
    }

}

// MARK: - Individual Sparks

// MARK: - Batch jobs (ADR 0018)

struct BatchRunForm: View {
    @EnvironmentObject var runner: CLIRunner
    let model: ModelEntry
    let form: BatchForm
    @State private var prompt = ""
    @State private var resolution = ""
    @State private var aspect = ""
    @State private var duration = 5
    @State private var seed = ""
    @State private var confirming = false

    private var ready: Bool {
        !runner.isBusy && !runner.batchActive && Int(seed) != nil
            && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(model.label) runs one job on \(model.home_host ?? "its Spark"); the MP4 lands in its outputs folder.")
                .font(.caption)
                .foregroundStyle(.secondary)
            TextEditor(text: $prompt)
                .font(.body)
                .frame(minHeight: 70, maxHeight: 120)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.gray.opacity(0.3)))
                .accessibilityLabel("Prompt")
            HStack(spacing: 12) {
                Picker("Resolution", selection: $resolution) {
                    ForEach(form.resolutions, id: \.self) { Text($0).tag($0) }
                }
                .frame(width: 170)
                Picker("Aspect", selection: $aspect) {
                    ForEach(form.aspects, id: \.self) { Text($0).tag($0) }
                }
                .frame(width: 140)
                Stepper("\(duration) s", value: $duration, in: form.duration_min...max(form.duration_min, form.duration_max))
                    .frame(width: 100)
                TextField("Seed", text: $seed)
                    .frame(width: 90)
                    .accessibilityLabel("Seed")
            }
            HStack {
                Button("Run on \(model.home_host ?? "Spark")…") { confirming = true }
                    .buttonStyle(.borderedProminent)
                    .disabled(!ready)
                if runner.batchActive {
                    Text("A batch job is already running.").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .onAppear {
            resolution = form.default_resolution ?? form.resolutions.first ?? ""
            aspect = form.default_aspect ?? form.aspects.first ?? ""
            duration = form.default_duration
            seed = String(form.default_seed)
        }
        .alert("Run \(model.label)?", isPresented: $confirming) {
            Button(runner.servingSummary == "nothing" ? "Run" : "Stop \(runner.servingSummary) and run", role: .destructive) {
                runner.startBatch(model: model, prompt: prompt, resolution: resolution, aspect: aspect,
                                  duration: duration, seed: Int(seed) ?? form.default_seed)
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(BatchFacts.confirmMessage(model: model, serving: runner.servingSummary, form: form))
        }
    }
}

struct BatchStatusView: View {
    @EnvironmentObject var runner: CLIRunner
    let job: BatchJobView
    @State private var confirmingStop = false

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Image(systemName: "film")
                Text(BatchFacts.title(job)).font(.subheadline.weight(.semibold))
                Spacer()
                if BatchFacts.isActive(job) && !["restoring", "stopping"].contains(job.job?.phase ?? "") {
                    Button("Stop job") { confirmingStop = true }
                        .buttonStyle(.bordered)
                        .tint(.red)
                        .disabled(runner.isBusy)
                }
            }
            Text("Output: \(job.output)").font(.caption).textSelection(.enabled)
            if let error = job.job?.error, !error.isEmpty {
                Text(error).font(.caption2).foregroundStyle(.red).lineLimit(3).help(error)
            }
            if let error = job.job?.restore_error, !error.isEmpty {
                Text(error).font(.caption2).foregroundStyle(.red).lineLimit(3).help(error)
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .controlBackgroundColor)))
        .alert("Stop the \(job.label ?? job.model) job?", isPresented: $confirmingStop) {
            Button("Stop job", role: .destructive) { runner.stopBatch() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(job.previous.map { "The Spark then brings \($0) back." } ?? "Nothing needs restoring.")
        }
    }
}

struct SparkNodePanel: View {
    @EnvironmentObject var runner: CLIRunner
    let node: SparkNodeStatus
    let selectedModel: ModelEntry?

    private var serving: Bool { runner.isServing(node) }
    private var color: Color {
        if serving { return .green }
        if runner.isChanging(node) { return .orange }
        if node.error != nil || node.phase == "failed" { return .red }
        if node.transitionLabel != nil { return .orange }
        return node.ours_running || node.port_busy ? .orange : .gray
    }
    private var stateLabel: String {
        if serving { return node.sharedModel && !node.canUseInHermes ? "Working together" : "Serving" }
        if let activity = runner.nodeActivity(node) { return activity }
        if node.error != nil || node.phase == "failed" { return "Needs attention" }
        if let transition = node.transitionLabel { return transition }
        if node.ours_running { return "Not responding" }
        if node.port_busy { return "Port in use" }
        return "Idle"
    }
    private var startEnabled: Bool {
        guard let selectedModel else { return false }
        return !runner.isBusy && runner.canLaunch(selectedModel) && !runner.isBatch(selectedModel)
            && !runner.batchActive && !runner.requiresBothSparks(selectedModel) && !node.sharedModel
            && runner.startsOn(selectedModel, node: node.node)
    }
    private var startTitle: String {
        guard let selectedModel else { return "Choose a model" }
        if !runner.canLaunch(selectedModel) { return "Card only: not started here" }
        if runner.isBatch(selectedModel) { return "Batch job: use Run below" }
        if !runner.startsOn(selectedModel, node: node.node), let home = selectedModel.home_node {
            return "Runs on \(runner.hostName(home)) only"
        }
        return runner.requiresBothSparks(selectedModel)
            ? "Selected model uses both Sparks" : "Start \(selectedModel.label)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Circle().fill(color).frame(width: 9, height: 9)
                Text(node.host).font(.headline)
                Spacer()
                if runner.status?.active_node == node.node {
                    Text("Hermes (Mac)")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(color.opacity(0.12))
                        .clipShape(Capsule())
                }
            }
            Text(runner.modelLabel(node))
                .font(.subheadline.weight(.semibold))
                .lineLimit(2)
                .help(runner.modelLabel(node))
            Text(stateLabel)
                .font(.caption.weight(.medium))
                .foregroundStyle(color)
            if serving, let activity = runner.nodeActivity(node) {
                Text(activity).font(.caption).foregroundStyle(.secondary)
            }
            if node.sharedModel {
                Text("Shared across both Sparks. Stop both before changing one.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            } else {
                Text(node.url)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if let error = node.error, !error.isEmpty {
                Text(error)
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .lineLimit(2)
                    .help(error)
            }
            Button {
                if let selectedModel { runner.startUp(model: selectedModel.id, node: node.node) }
            } label: {
                Text(startTitle).lineLimit(1)
            }
            .buttonStyle(.borderedProminent)
            .disabled(!startEnabled)
            .accessibilityLabel("Start \(selectedModel?.label ?? "selected model") on \(node.host)")
            Button(node.sharedModel ? "Stop both Sparks" : "Stop") {
                runner.stop(node: node.sharedModel ? "both" : node.node)
            }
            .buttonStyle(.bordered)
            .disabled(runner.isBusy || (!node.ours_running && !node.ready && node.model == nil))
            .accessibilityLabel(node.sharedModel ? "Stop both Sparks" : "Stop \(node.host)")
            HStack(spacing: 8) {
                ForEach(HermesTarget.allCases, id: \.self) { target in
                    Button("Use in \(target.title)") {
                        runner.useInHermes(node: node.node, target: target)
                    }
                    .buttonStyle(.bordered)
                    .disabled(runner.isBusy || !node.canUseInHermes)
                    .accessibilityLabel("Use model on \(node.host) in \(target.title)")
                    .help(target == .local
                          ? "Update Hermes on this Mac"
                          : "Update Hermes on \(runner.status?.head ?? "the head Spark")")
                }
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, minHeight: 190, alignment: .topLeading)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(color.opacity(0.4), lineWidth: 1))
    }
}

// MARK: - Reboot confirmation

struct RebootSheet: View {
    @EnvironmentObject var runner: CLIRunner
    @State private var sudoPassword = ""

    private var yueBusy: Bool {
        runner.status?.yue_workers?.contains(where: { $0.busy }) == true
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Restart Sparks?")
                .font(.title3.bold())
            Text("Drains managed workloads, then reboots both hosts. They will be unreachable for several minutes. Serving does not come back by itself — press Start after they return.")
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            if yueBusy {
                Text("Active YuE renders will be cancelled.")
                    .font(.callout)
                    .foregroundStyle(.orange)
            }
            Text("A sudo password is required on any Spark without passwordless systemctl. It is written to the CLI stdin for this reboot only and is not stored.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            SecureField("sudo password", text: $sudoPassword)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") {
                    sudoPassword = ""
                    runner.rebootDialog = false
                }
                .keyboardShortcut(.cancelAction)
                Button(yueBusy ? "Cancel renders and reboot" : "Reboot") {
                    let password = sudoPassword
                    sudoPassword = ""
                    runner.rebootDialog = false
                    runner.reboot(cancelJobs: yueBusy, sudoPassword: password)
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 420)
        .onDisappear { sudoPassword = "" }
    }
}

struct ShutdownSheet: View {
    @EnvironmentObject var runner: CLIRunner
    @State private var sudoPassword = ""

    private var yueBusy: Bool {
        runner.status?.yue_workers?.contains(where: { $0.busy }) == true
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Shut down both Sparks?")
                .font(.title3.bold())
            Text("Stops the models, then powers off both machines. They stay off until you press the power button. Serving does not come back by itself.")
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            if yueBusy {
                Text("Active YuE renders will be cancelled.")
                    .font(.callout)
                    .foregroundStyle(.orange)
            }
            Text("A sudo password is required on any Spark without passwordless systemctl. It is written to the CLI stdin for this shutdown only and is not stored.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            SecureField("sudo password", text: $sudoPassword)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") {
                    sudoPassword = ""
                    runner.shutdownDialog = false
                }
                .keyboardShortcut(.cancelAction)
                Button(yueBusy ? "Cancel renders and shut down" : "Shut down", role: .destructive) {
                    let password = sudoPassword
                    sudoPassword = ""
                    runner.shutdownDialog = false
                    runner.shutdownSparks(cancelJobs: yueBusy, sudoPassword: password)
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 420)
        .onDisappear { sudoPassword = "" }
    }
}

// MARK: - Model Card

enum ModelCardFacts {
    static func runtimeTitle(wrapper: String) -> String {
        switch wrapper {
        case "nim": return "NVIDIA NIM"
        case "tensorfold": return "TensorFold"
        case "vllm": return "vLLM"
        case "dsv4", "dsv4-vision": return "DwarfStar"
        case "halogen": return "Halogen"
        case "cluster": return "llama.cpp RPC"
        case "lemonade": return "Lemonade"
        case "yue": return "YuE"
        case "batch": return "Batch CLI"
        case "service": return "llama.cpp · systemd"
        case "splash": return "Splash"
        default: return wrapper
        }
    }

    static func contextTitle(ctx: Int, backend: String?) -> String {
        if backend == "yue" { return "2 workers" }
        if backend == "batch" { return "batch job" }
        if ctx >= 1_048_576 && ctx % 1_048_576 == 0 { return "\(ctx / 1_048_576)M ctx" }
        if ctx == 262_144 { return "262k ctx" }
        if ctx % 1024 == 0 { return "\(ctx / 1024)k ctx" }
        return "\(Int((Double(ctx) / 1000).rounded()))k ctx"
    }

    /// Card-only entries (launch == false): what the card is and how to run it.
    static func cardOnlyHelp(_ model: ModelEntry) -> String {
        let place = model.home_host.map { " on \($0)" } ?? ""
        let note = (model.launch_note ?? "").isEmpty ? "" : " \(model.launch_note!)"
        return "\(model.label) is a card only: a batch job\(place) with no API endpoint. Spark Serve does not start or stop it.\(note)"
    }

    static func outputTitle(_ outputs: [String]) -> String {
        "Makes " + outputs.joined(separator: " + ")
    }

    static func sparkTitle(topology: String?) -> String? {
        switch topology {
        case "single": return "1 Spark"
        case "distributed": return "2 Sparks"
        case "strix", "strix-service": return "Strix Halo"
        case "strix-cluster": return "2 Strix Halos"
        case "macos": return "Mac Studio"
        case "macmini": return "Mac mini"
        default: return nil
        }
    }

    static func runtimeColor(wrapper: String) -> Color {
        switch wrapper {
        case "nim": return Color(red: 0.56, green: 0.84, blue: 0.24)
        case "tensorfold": return Color(red: 0.73, green: 0.52, blue: 0.98)
        case "vllm": return Color(red: 0.38, green: 0.66, blue: 0.98)
        case "dsv4", "dsv4-vision": return Color(red: 0.98, green: 0.58, blue: 0.28)
        case "halogen": return Color(red: 0.98, green: 0.50, blue: 0.72)
        case "cluster": return Color(red: 0.42, green: 0.84, blue: 0.70)
        case "lemonade": return Color(red: 0.98, green: 0.86, blue: 0.30)
        case "yue": return Color(red: 0.96, green: 0.45, blue: 0.62)
        case "splash": return Color(red: 0.35, green: 0.55, blue: 0.95)
        default: return Color(red: 0.62, green: 0.66, blue: 0.72)
        }
    }

    static func speedTitle(_ tps: Double?) -> String? {
        guard let tps, tps > 0 else { return nil }
        return tps >= 100 ? "\(Int(tps.rounded())) tok/s" : String(format: "%.1f tok/s", tps)
    }

    static func prefillTitle(_ p: ModelPerformance) -> String? {
        guard let tps = p.prefill_tokens_per_second, let speed = speedTitle(tps) else { return nil }
        let about = p.prefill_approximate == true ? "about " : ""
        let prompt: String
        if let tokens = p.prefill_prompt_tokens, tokens > 0 {
            let size = tokens >= 1000 ? "\(tokens / 1000)K" : "\(tokens)"
            prompt = " on a \(size) prompt"
        } else {
            prompt = ""
        }
        return "Prefill \(about)\(speed)\(prompt)"
    }

    /// Lines under the pills. The concurrent line is the catalog protocol's;
    /// prefill and cached TTFT appear only when that measurement recorded them.
    static func measurementCaption(_ p: ModelPerformance) -> [String] {
        var lines: [String] = []
        if let total = speedTitle(p.concurrent_aggregate_tokens_per_second) {
            lines.append("\(p.concurrent_streams.map { "\($0) streams" } ?? "Concurrent"): \(total) · measured \(p.measured_at)")
        }
        if let prefill = prefillTitle(p) { lines.append(prefill) }
        if p.ttft_kind == "cached", let ttft = p.single_stream_ttft_seconds {
            lines.append(String(format: "Cached TTFT %.3f s", ttft))
        }
        return lines
    }

    static func speedDetail(_ p: ModelPerformance) -> String {
        var parts: [String] = []
        if let note = p.protocol_note, !note.isEmpty {
            parts.append("Measured \(p.measured_at), \(note)")
        } else {
            parts.append("Measured \(p.measured_at), 512-token prompt, 256 output tokens, thinking off")
        }
        if let ttft = p.single_stream_ttft_seconds {
            if p.ttft_kind == "cached" {
                parts.append(String(format: "cached first token %.3fs", ttft))
            } else {
                parts.append(String(format: "first token %.2fs", ttft))
            }
        }
        if let agg = speedTitle(p.concurrent_aggregate_tokens_per_second) {
            parts.append("\(p.concurrent_streams.map { "\($0) streams" } ?? "Concurrent"): \(agg) total")
        }
        if let prefill = prefillTitle(p) { parts.append(prefill) }
        return parts.joined(separator: " · ")
    }

    enum QuantTier: Equatable { case aggressive, wholeModel, expertsOnly, eightBit, unknown }

    /// Below 4 bits is aggressive anywhere; 4-bit everywhere costs more quality
    /// than 4-bit experts with higher-precision attention and dense layers.
    /// 8 bits or more is close to the original weights.
    static func quantTier(bits: Double?, scope: String?) -> QuantTier {
        guard let bits else { return .unknown }
        if bits < 4 { return .aggressive }
        if bits >= 8 { return .eightBit }
        switch scope {
        case "all": return .wholeModel
        case "experts": return .expertsOnly
        default: return .unknown
        }
    }

    // First-row pills share one scale per attribute: green strongest, amber middle, red weakest.
    static let strongColor = Color(red: 0.36, green: 0.86, blue: 0.56)
    static let middleColor = Color(red: 0.98, green: 0.74, blue: 0.30)
    static let weakColor = Color(red: 0.98, green: 0.42, blue: 0.40)
    static let neutralColor = Color(red: 0.62, green: 0.66, blue: 0.72)

    static func quantColor(_ tier: QuantTier) -> Color {
        switch tier {
        case .aggressive: return weakColor
        case .wholeModel: return middleColor
        case .expertsOnly, .eightBit: return strongColor
        case .unknown: return neutralColor
        }
    }

    static func contextColor(ctx: Int) -> Color {
        if ctx >= 1_000_000 { return strongColor }
        if ctx >= 256_000 { return middleColor }
        return weakColor
    }

    static func contextHelp(ctx: Int, performance: ModelPerformance?) -> String {
        guard let served = performance?.served_context else { return "Catalog context limit." }
        if served == ctx { return "Catalog context limit; the engine confirmed it when measured on \(performance!.measured_at)." }
        return "Catalog says \(ctx) tokens, but the engine served \(served) when measured on \(performance!.measured_at)."
    }

    static func modalityTitle(_ modalities: [String]) -> String {
        let media = ["image", "video", "audio"].filter(modalities.contains)
        if media.isEmpty { return "Text only" }
        let names = ["image": "Images", "video": "video", "audio": "audio"]
        return media.map { names[$0]! }.joined(separator: " + ")
    }

    static func modalityColor(_ modalities: [String]) -> Color {
        if modalities.contains("video") || modalities.contains("audio") { return strongColor }
        if modalities.contains("image") { return middleColor }
        return weakColor
    }

    static func rankingHelp(_ ranking: ModelRanking) -> String {
        let keys = ranking.weights.keys.sorted { (ranking.weights[$0]!, $1) > (ranking.weights[$1]!, $0) }
        let parts = keys.map { key in
            "\(key) \(Int(((ranking.parts[key] ?? 0) * 100).rounded()))% × weight \(Int((ranking.weights[key]! * 100).rounded()))%"
        }
        return "Best overall in this catalog, score \(String(format: "%.2f", ranking.score)): \(parts.joined(separator: ", ")). "
            + "Recomputed whenever models are added, removed or re-measured."
    }

    static func quantHelp(_ tier: QuantTier, detail: String?) -> String {
        let note: String
        switch tier {
        case .aggressive: note = "Below 4 bits per weight: expect the largest quality loss."
        case .wholeModel: note = "4-bit across the whole model, not just the experts."
        case .expertsOnly: note = "4-bit experts; attention and dense layers kept at higher precision."
        case .eightBit: note = "8 bits or more per weight: close to the original weights."
        case .unknown: note = "Quantization scope not recorded."
        }
        return [detail, note].compactMap { $0 }.joined(separator: " ")
    }

    static let speedColor = Color(red: 0.40, green: 0.78, blue: 0.98)
    static let sparkColor = Color(red: 0.45, green: 0.82, blue: 0.84)
}

struct InfoPill: View {
    let text: String
    let color: Color

    var body: some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(color)
            .lineLimit(1)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(0.16), in: Capsule())
            .overlay(Capsule().strokeBorder(color.opacity(0.45), lineWidth: 1))
    }
}

/// Animated "best overall" star: a rotating gold halo and a slow pulse; still under Reduce Motion.
struct BestBadge: View {
    static let size: CGFloat = 34
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var spin = false
    @State private var pulse = false

    var body: some View {
        ZStack {
            Circle()
                .fill(AngularGradient(colors: [.yellow, .orange, Color(red: 1, green: 0.95, blue: 0.7), .yellow],
                                      center: .center))
                .rotationEffect(.degrees(spin ? 360 : 0))
                .blur(radius: 3)
                .opacity(pulse ? 0.95 : 0.6)
            Circle()
                .fill(Color(nsColor: .windowBackgroundColor))
                .padding(4)
            Image(systemName: "star.fill")
                .font(.system(size: Self.size * 0.5, weight: .bold))
                .foregroundStyle(LinearGradient(colors: [.yellow, .orange], startPoint: .top, endPoint: .bottom))
                .shadow(color: .orange.opacity(0.7), radius: pulse ? 4 : 1)
                .scaleEffect(pulse ? 1.08 : 0.94)
        }
        .frame(width: Self.size, height: Self.size)
        .onAppear {
            guard !reduceMotion else { return }
            withAnimation(.linear(duration: 4).repeatForever(autoreverses: false)) { spin = true }
            withAnimation(.easeInOut(duration: 1.4).repeatForever(autoreverses: true)) { pulse = true }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Best overall model")
    }
}

/// Best value per joule across the Mac Studio and Mac mini tabs. Only measured power counts:
/// a card without watts and tokens_per_joule never wins, and no data means no badge.
enum JouleFacts {
    static func tokensPerJoule(_ p: ModelPerformance?) -> Double? {
        guard let p, let tpj = p.tokens_per_joule, tpj.isFinite, tpj > 0,
              let w = p.watts, w.isFinite, w > 0 else { return nil }
        return tpj
    }

    /// The single card id with the highest tokens per joule; ties go to the first in order.
    static func bestID(_ models: [ModelEntry]) -> String? {
        var best: (String, Double)? = nil
        for m in models {
            guard let tpj = tokensPerJoule(m.performance) else { continue }
            if best == nil || tpj > best!.1 { best = (m.id, tpj) }
        }
        return best?.0
    }

    /// One line on every Mac card: the measured value, or a dash with the reason. Never an estimate.
    static func cardLine(_ p: ModelPerformance?, cardOnly: Bool) -> String {
        guard let p, let tpj = tokensPerJoule(p), let w = p.watts else {
            return cardOnly ? "— tok/J · not measured (oMLX card, not served here)" : "— tok/J · not measured yet"
        }
        return String(format: "%.2f tok/J · %.1f W · %@", tpj, w, p.power_measured_at ?? p.measured_at)
    }

    static func cardHelp(_ p: ModelPerformance?, cardOnly: Bool) -> String {
        guard let p, let tpj = tokensPerJoule(p), let w = p.watts else {
            return cardOnly
                ? "No power measurement: this card is not served by Splash, so decode tok/s was never captured against a power log."
                : "No power measurement yet. Tokens per joule is decode tok/s divided by the mean package power during the decode run."
        }
        var parts = [String(format: "%.2f tokens per joule = decode tok/s ÷ %.1f W mean power during the decode run", tpj, w)]
        parts.append("measured \(p.power_measured_at ?? p.measured_at)")
        if let source = p.power_source { parts.append(source) }
        return parts.joined(separator: " · ")
    }

    static func badgeTitle(_ p: ModelPerformance) -> String? {
        guard let tpj = tokensPerJoule(p) else { return nil }
        return String(format: "Best per joule · %.2f tok/J", tpj)
    }

    static func badgeHelp(_ p: ModelPerformance) -> String {
        guard let tpj = tokensPerJoule(p), let w = p.watts else { return "" }
        let speed = p.single_stream_tokens_per_second.map { String(format: "%.1f tok/s", $0) } ?? "decode"
        return String(format: "Best value per joule on the Mac tabs: %@ at %.1f W = %.2f tokens/J", speed, w, tpj)
            + (p.power_source.map { " (\($0))" } ?? "")
    }
}

/// Small gold-and-green stamp beside the tok/s pill on the best tokens-per-joule card.
struct JouleBadge: View {
    let title: String
    let help: String

    var body: some View {
        HStack(spacing: 3) {
            Image(systemName: "star.circle.fill")
            Image(systemName: "bolt.fill").font(.system(size: 8, weight: .bold))
            Text(title)
        }
        .font(.caption2.weight(.semibold))
        .foregroundStyle(Color(red: 0.55, green: 0.42, blue: 0.0))
        .lineLimit(1)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(LinearGradient(colors: [Color.yellow.opacity(0.35), Color.green.opacity(0.22)],
                                   startPoint: .leading, endPoint: .trailing), in: Capsule())
        .overlay(Capsule().strokeBorder(Color.orange.opacity(0.6), lineWidth: 1))
        .help(help)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
    }
}

/// Input types as icons so the selection row fits narrow cards; words are in the tooltip.
struct ModalityPill: View {
    let modalities: [String]

    private static let icons = [("image", "photo"), ("video", "film"), ("audio", "waveform")]

    var body: some View {
        let color = ModelCardFacts.modalityColor(modalities)
        let media = Self.icons.filter { modalities.contains($0.0) }
        Group {
            if media.isEmpty {
                Text("Text only")
            } else {
                HStack(spacing: 4) {
                    ForEach(media, id: \.0) { Image(systemName: $0.1) }
                }
            }
        }
        .font(.caption2.weight(.semibold))
        .foregroundStyle(color)
        .lineLimit(1)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(color.opacity(0.16), in: Capsule())
        .overlay(Capsule().strokeBorder(color.opacity(0.45), lineWidth: 1))
        .help("Input: \(ModelCardFacts.modalityTitle(modalities))")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Input: \(ModelCardFacts.modalityTitle(modalities))")
    }
}

struct PillFlow: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .greatestFiniteMagnitude
        let rows = rows(maxWidth: maxWidth, subviews: subviews)
        let height = rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(rows.count - 1, 0))
        let width = rows.map(\.width).max() ?? 0
        return CGSize(width: min(width, maxWidth), height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in rows(maxWidth: bounds.width, subviews: subviews) {
            var x = bounds.minX
            for item in row.items {
                item.view.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(item.size))
                x += item.size.width + spacing
            }
            y += row.height + spacing
        }
    }

    private struct Item {
        let view: LayoutSubview
        let size: CGSize
    }
    private struct Row {
        var items: [Item] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private func rows(maxWidth: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            let next = row.items.isEmpty ? size.width : row.width + spacing + size.width
            if !row.items.isEmpty && next > maxWidth {
                rows.append(row)
                row = Row()
            }
            row.items.append(Item(view: view, size: size))
            row.width = row.items.count == 1 ? size.width : row.width + spacing + size.width
            row.height = max(row.height, size.height)
        }
        if !row.items.isEmpty { rows.append(row) }
        return rows
    }
}

struct ModelCard: View {
    let model: ModelEntry
    let isSelected: Bool
    let isCurrent: Bool
    let showNotes: Bool
    /// The Mac tabs set this on the one card with the best measured tokens per joule.
    var bestPerJoule: Bool = false
    /// The Mac tabs show a tokens-per-joule line on every card: the value, or a dash with the reason.
    var showJoule: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(model.label)
                    .font(.headline)
                    .lineLimit(2)
                    .help(model.label)
                if isCurrent {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                        .font(.caption)
                }
            }
            Text(model.backend == "yue" ? "Artist Twin song / take queue"
                 : model.launch == false || model.backend == "batch" ? "batch job\(model.home_host.map { " on \($0)" } ?? "") · no endpoint"
                 : "served: \(model.served_name)")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
            // Selection row: context, quantization, input types.
            PillFlow(spacing: 6) {
                InfoPill(text: ModelCardFacts.contextTitle(ctx: model.ctx, backend: model.backend),
                         color: model.backend == "yue" || model.backend == "batch" || model.launch == false ? ModelCardFacts.neutralColor : ModelCardFacts.contextColor(ctx: model.ctx))
                    .help(ModelCardFacts.contextHelp(ctx: model.ctx, performance: model.performance))
                if let quant = model.quant {
                    let tier = ModelCardFacts.quantTier(bits: model.quant_bits, scope: model.quant_scope)
                    InfoPill(text: quant, color: ModelCardFacts.quantColor(tier))
                        .help(ModelCardFacts.quantHelp(tier, detail: model.quant_detail))
                }
                if model.backend != "yue", let modalities = model.modalities {
                    ModalityPill(modalities: modalities)
                }
                if let outputs = model.outputs, !outputs.isEmpty {
                    InfoPill(text: ModelCardFacts.outputTitle(outputs), color: ModelCardFacts.modalityColor(outputs))
                        .help("Output: " + outputs.joined(separator: " + "))
                }
            }
            PillFlow(spacing: 6) {
                InfoPill(text: ModelCardFacts.runtimeTitle(wrapper: model.wrapper),
                         color: ModelCardFacts.runtimeColor(wrapper: model.wrapper))
                if model.backend != "yue", let sparks = ModelCardFacts.sparkTitle(topology: model.topology) {
                    InfoPill(text: sparks, color: ModelCardFacts.sparkColor)
                }
                if let performance = model.performance,
                   let speed = ModelCardFacts.speedTitle(performance.single_stream_tokens_per_second) {
                    InfoPill(text: speed, color: ModelCardFacts.speedColor)
                        .help(ModelCardFacts.speedDetail(performance))
                }
                if bestPerJoule, let performance = model.performance, let title = JouleFacts.badgeTitle(performance) {
                    JouleBadge(title: title, help: JouleFacts.badgeHelp(performance))
                }
            }
            if let performance = model.performance {
                ForEach(ModelCardFacts.measurementCaption(performance), id: \.self) { line in
                    Text(line)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            if showJoule {
                let cardOnly = model.launch == false
                HStack(spacing: 3) {
                    Image(systemName: "bolt.fill").font(.system(size: 8, weight: .bold))
                    Text(JouleFacts.cardLine(model.performance, cardOnly: cardOnly))
                }
                .font(.caption2)
                .foregroundStyle(JouleFacts.tokensPerJoule(model.performance) == nil ? Color.secondary : Color(red: 0.2, green: 0.5, blue: 0.2))
                .lineLimit(1)
                .help(JouleFacts.cardHelp(model.performance, cardOnly: cardOnly))
            }
            if let updated = FreshnessFacts.cardTitle(model) {
                Text(updated)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .help(FreshnessFacts.cardHelp(model))
            }
            if showNotes && !model.notes.isEmpty {
                Text(model.notes)
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                    .lineLimit(2)
                    .help(model.notes)
            }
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
        .overlay(alignment: .topTrailing) {
            if let ranking = model.ranking, ranking.best {
                // Centred on the card's top-right corner, straddling the border.
                BestBadge()
                    .offset(x: BestBadge.size / 2, y: -BestBadge.size / 2)
                    .help(ModelCardFacts.rankingHelp(ranking))
            }
        }
    }
}
