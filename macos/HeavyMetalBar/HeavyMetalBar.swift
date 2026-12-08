import AppKit
import Combine
import Foundation
import SwiftUI

// MARK: - Configuration (~/.config/heavymetal/config.json)

struct BarConfig: Sendable, Equatable {
    var host: String = "127.0.0.1"
    var port: Int = 8080
    var apiKey: String = ""
    var maxLoadedMemoryGB: Double = 0.0
    var configPath: URL
    var logFilePath: URL
    var configuredModels: [String] = []

    var connectHost: String {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "0.0.0.0" || trimmed == "*" {
            return "127.0.0.1"
        }
        if trimmed == "::" {
            return "::1"
        }
        return trimmed
    }

    var baseURLString: String {
        let h = connectHost.contains(":") ? "[\(connectHost)]" : connectHost
        return "http://\(h):\(port)"
    }

    var displayEndpoint: String {
        "\(connectHost):\(port)"
    }

    static func expandUserPath(_ raw: String) -> URL {
        let expanded = NSString(string: raw).expandingTildeInPath
        return URL(fileURLWithPath: expanded)
    }

    static func defaultConfigPath() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["HM_CONFIG"], !custom.isEmpty {
            return expandUserPath(custom)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/heavymetal/config.json")
    }

    static func defaultLogPath() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["HM_LOG_FILE"], !custom.isEmpty {
            return expandUserPath(custom)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/HeavyMetal/server.log")
    }

    static func load() -> (config: BarConfig, mtime: Date?) {
        let env = ProcessInfo.processInfo.environment
        let cfgPath = defaultConfigPath()
        var cfg = BarConfig(
            configPath: cfgPath,
            logFilePath: defaultLogPath()
        )

        var mtime: Date? = nil
        if let attrs = try? FileManager.default.attributesOfItem(atPath: cfgPath.path) {
            mtime = attrs[.modificationDate] as? Date
        }

        if let data = try? Data(contentsOf: cfgPath),
           let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let srv = root["server"] as? [String: Any] {
                if let h = srv["host"] as? String, !h.isEmpty {
                    cfg.host = h
                }
                if let p = srv["port"] as? NSNumber {
                    let pi = p.intValue
                    if pi > 0 && pi <= 65535 { cfg.port = pi }
                }
                if let key = srv["api_key"] as? String, !key.isEmpty {
                    cfg.apiKey = key
                }
                if cfg.apiKey.isEmpty,
                   let keyEnv = srv["api_key_env"] as? String, !keyEnv.isEmpty,
                   let envVal = env[keyEnv], !envVal.isEmpty {
                    cfg.apiKey = envVal
                }
                if let maxMem = srv["max_loaded_memory_gb"] as? NSNumber {
                    cfg.maxLoadedMemoryGB = max(0.0, maxMem.doubleValue)
                }
            }
            if let logging = root["logging"] as? [String: Any],
               let lf = logging["file"] as? String, !lf.isEmpty {
                cfg.logFilePath = expandUserPath(lf)
            }
            if let modelsDict = root["models"] as? [String: Any] {
                var ids = Array(modelsDict.keys)
                ids.sort { a, b in
                    let aDef = (modelsDict[a] as? [String: Any])?["default"] as? Bool ?? false
                    let bDef = (modelsDict[b] as? [String: Any])?["default"] as? Bool ?? false
                    if aDef != bDef { return aDef }
                    return a < b
                }
                cfg.configuredModels = ids
            } else if let modelsArr = root["models"] as? [[String: Any]] {
                cfg.configuredModels = modelsArr.compactMap { $0["id"] as? String }.filter { !$0.isEmpty }
            }
        }

        // Honor HM_* environment variable overrides matching src/core/config.cpp
        if let h = env["HM_HOST"], !h.isEmpty { cfg.host = h }
        if let ps = env["HM_PORT"], let p = Int(ps), p > 0 && p <= 65535 { cfg.port = p }
        if let k = env["HM_API_KEY"], !k.isEmpty { cfg.apiKey = k }
        if let lf = env["HM_LOG_FILE"], !lf.isEmpty { cfg.logFilePath = expandUserPath(lf) }

        return (cfg, mtime)
    }
}

// MARK: - API Response Models

struct HealthModelStatus: Decodable, Sendable, Identifiable, Equatable {
    let id: String
    let aliases: [String]?
    let arch: String?
    let loaded: Bool
    let active_slots: Int
    let queued: Int
    let idle_timeout_sec: Int
    let idle_seconds: Double
}

struct PowerHealthInfo: Decodable, Sendable, Equatable {
    let on_battery: Bool?
    let has_battery: Bool?
    let battery_percent: Int?
    let low_power_mode: Bool?
    let thermal_state: String?
    let sleep_assertion_active: Bool?
}

struct EffectivePolicyInfo: Decodable, Sendable, Equatable {
    let idle_timeout_sec: Int?
    let max_slots_cap: Int?
    let prefer_eco_model: Bool?
    let disable_speculative_mtp: Bool?
}

struct HealthResponse: Decodable, Sendable, Equatable {
    let status: String?
    let version: String?
    let engine_loaded: Bool?
    let idle_timeout_sec: Int?
    let idle_seconds: Double?
    let gpu_allocated_bytes: Int64?
    let rss_bytes: Int64?
    let models: [HealthModelStatus]?
    let power: PowerHealthInfo?
    let effective_policy: EffectivePolicyInfo?
}

struct MetricsResponse: Decodable, Sendable, Equatable {
    let active_slots: Int?
    let queued: Int?
    let tok_s: Double?
    let prefill_tok_s: Double?
    let prefix_cache_hit_rate: Double?
    let l1_pages_used: Int?
    let l2_bytes: Int64?
    let mtp_accept_rate: Double?
    let uptime_sec: Double?
    let total_requests: Int64?
    let total_prompt_tokens: Int64?
    let total_completion_tokens: Int64?
    let engine_loaded: Bool?
    let gpu_allocated_bytes: Int64?
    let rss_bytes: Int64?
    let http_errors_4xx: Int64?
    let http_errors_5xx: Int64?
}

struct WakeResponse: Decodable, Sendable {
    let status: String?
    let model: String?
    let engine_loaded: Bool?
    let was_loaded: Bool?
    let wake_ms: Double?
}

// MARK: - Visual State & Formatting

enum ServerVisualState: Equatable, Sendable {
    case offline
    case idle
    case loaded(gpuGiB: Double)
    case generating(tokPerSec: Double, activeSlots: Int)

    var symbolName: String {
        switch self {
        case .offline: return "bolt.slash"
        case .idle: return "cpu"
        case .loaded: return "cpu.fill"
        case .generating: return "flame.fill"
        }
    }

    var menuBarTitle: String {
        switch self {
        case .offline:
            return "HM"
        case .idle:
            return "HM 0G"
        case .loaded(let gpuGiB):
            return String(format: "HM %.1fG", max(0.0, gpuGiB))
        case .generating(let tokPerSec, let slots):
            if tokPerSec >= 0.5 {
                return String(format: "HM %.0f t/s", tokPerSec)
            }
            return "HM \(slots)x"
        }
    }

    var statusLabel: String {
        switch self {
        case .offline: return "Offline"
        case .idle: return "Idle"
        case .loaded: return "Loaded"
        case .generating: return "Generating"
        }
    }

    var badgeColor: Color {
        switch self {
        case .offline: return .red
        case .idle: return .cyan
        case .loaded: return .green
        case .generating: return .orange
        }
    }
}

struct ActionBanner: Equatable, Sendable {
    let message: String
    let isError: Bool
}

enum Formatters {
    static func bytes(_ raw: Int64) -> String {
        let value = max(0, raw)
        let units = ["B", "KiB", "MiB", "GiB", "TiB"]
        var d = Double(value)
        var idx = 0
        while d >= 1024.0 && idx + 1 < units.count {
            d /= 1024.0
            idx += 1
        }
        if idx == 0 { return "\(value) B" }
        if d >= 100.0 { return String(format: "%.1f %@", d, units[idx]) }
        return String(format: "%.2f %@", d, units[idx])
    }

    static func gib(_ raw: Int64) -> Double {
        Double(max(0, raw)) / 1_073_741_824.0
    }

    static func duration(_ sec: Double) -> String {
        let total = max(0, Int(sec.rounded(.down)))
        let days = total / 86_400
        let hours = (total % 86_400) / 3_600
        let mins = (total % 3_600) / 60
        let secs = total % 60
        if days > 0 { return "\(days)d \(hours)h \(mins)m" }
        if hours > 0 { return "\(hours)h \(mins)m" }
        if mins > 0 { return "\(mins)m \(secs)s" }
        return "\(secs)s"
    }

    static func compactCount(_ n: Int64) -> String {
        let v = max(0, n)
        if v >= 1_000_000_000 { return String(format: "%.1fB", Double(v) / 1e9) }
        if v >= 1_000_000 { return String(format: "%.1fM", Double(v) / 1e6) }
        if v >= 1_000 { return String(format: "%.1fk", Double(v) / 1e3) }
        return "\(v)"
    }
}

// MARK: - Subprocess Runner for `hm service ...`

enum ServiceRunner {
    struct CommandOutput: Sendable {
        let exitCode: Int32
        let output: String
    }

    static func findHmBinary() -> String? {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        var candidates: [String] = []

        if let envBin = env["HM_BIN"], !envBin.isEmpty {
            candidates.append(NSString(string: envBin).expandingTildeInPath)
        }

        let bundleURL = Bundle.main.bundleURL
        candidates.append(bundleURL.deletingLastPathComponent().appendingPathComponent("hm").path)
        candidates.append(bundleURL.appendingPathComponent("Contents/MacOS/hm").path)

        let home = fm.homeDirectoryForCurrentUser.path
        candidates.append(contentsOf: [
            "/opt/homebrew/bin/hm",
            "/usr/local/bin/hm",
            "\(home)/.local/bin/hm",
            "\(home)/bin/hm",
        ])

        for path in candidates {
            if fm.isExecutableFile(atPath: path) {
                return path
            }
        }

        let which = runProcess(
            executable: "/usr/bin/env",
            arguments: ["PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin", "which", "hm"]
        )
        let resolved = which.output.trimmingCharacters(in: .whitespacesAndNewlines)
        if which.exitCode == 0 && !resolved.isEmpty && fm.isExecutableFile(atPath: resolved) {
            return resolved
        }
        return nil
    }

    static func runServiceAction(_ action: String, configPath: URL) async -> CommandOutput {
        await Task.detached(priority: .userInitiated) {
            if let hmPath = findHmBinary() {
                var args = ["service", action]
                if FileManager.default.fileExists(atPath: configPath.path) {
                    args.append(contentsOf: ["--config", configPath.path])
                }
                return runProcess(executable: hmPath, arguments: args)
            }

            // Fallback directly to launchctl if `hm` binary isn't in standard paths
            let domain = "gui/\(getuid())"
            let label = "com.heavymetal.server"
            let target = "\(domain)/\(label)"
            let plistPath = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/LaunchAgents/\(label).plist").path

            switch action {
            case "start":
                let r1 = runProcess(executable: "/bin/launchctl", arguments: ["kickstart", "-p", target])
                if r1.exitCode == 0 { return CommandOutput(exitCode: 0, output: "Started \(label)") }
                let r2 = runProcess(executable: "/bin/launchctl", arguments: ["bootstrap", domain, plistPath])
                return r2
            case "stop":
                return runProcess(executable: "/bin/launchctl", arguments: ["bootout", target])
            case "restart":
                let r1 = runProcess(executable: "/bin/launchctl", arguments: ["kickstart", "-k", "-p", target])
                if r1.exitCode == 0 { return CommandOutput(exitCode: 0, output: "Restarted \(label)") }
                return runProcess(executable: "/bin/launchctl", arguments: ["bootstrap", domain, plistPath])
            default:
                return CommandOutput(exitCode: 1, output: "hm binary not found in PATH")
            }
        }.value
    }

    private static func runProcess(executable: String, arguments: [String]) -> CommandOutput {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        if let cur = env["PATH"], !cur.isEmpty {
            env["PATH"] = "\(extraPath):\(cur)"
        } else {
            env["PATH"] = extraPath
        }
        proc.environment = env

        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe

        do {
            try proc.run()
            proc.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            let text = String(data: data, encoding: .utf8) ?? ""
            return CommandOutput(exitCode: proc.terminationStatus, output: text.trimmingCharacters(in: .whitespacesAndNewlines))
        } catch {
            return CommandOutput(exitCode: -1, output: error.localizedDescription)
        }
    }
}

// MARK: - Live Monitor (2s Polling + Control Actions)

@MainActor
final class HeavyMetalMonitor: ObservableObject {
    @Published private(set) var config: BarConfig
    @Published private(set) var visualState: ServerVisualState = .offline
    @Published private(set) var isOnline: Bool = false
    @Published private(set) var version: String = "0.2.0"
    @Published private(set) var engineLoaded: Bool = false
    @Published private(set) var gpuAllocatedBytes: Int64 = 0
    @Published private(set) var rssBytes: Int64 = 0
    @Published private(set) var decodeTokS: Double = 0.0
    @Published private(set) var prefillTokS: Double = 0.0
    @Published private(set) var prefixCacheHitRate: Double = 0.0
    @Published private(set) var l1PagesUsed: Int = 0
    @Published private(set) var l2Bytes: Int64 = 0
    @Published private(set) var mtpAcceptRate: Double = 0.0
    @Published private(set) var activeSlots: Int = 0
    @Published private(set) var queuedRequests: Int = 0
    @Published private(set) var uptimeSec: Double = 0.0
    @Published private(set) var totalRequests: Int64 = 0
    @Published private(set) var models: [HealthModelStatus] = []
    @Published private(set) var powerInfo: PowerHealthInfo? = nil
    @Published private(set) var effectivePolicy: EffectivePolicyInfo? = nil
    @Published private(set) var metricsAuthWarning: String? = nil
    @Published private(set) var lastError: String? = nil
    @Published private(set) var busyModelIDs: Set<String> = []
    @Published private(set) var isServiceActionInFlight: Bool = false
    @Published private(set) var isUnloadingAll: Bool = false
    @Published var banner: ActionBanner? = nil

    private var configMtime: Date?
    private var pollTimer: Timer?
    private var isPolling: Bool = false
    private var bannerClearTask: Task<Void, Never>?

    private let pollSession: URLSession
    private let actionSession: URLSession

    init() {
        let loaded = BarConfig.load()
        self.config = loaded.config
        self.configMtime = loaded.mtime

        let pollCfg = URLSessionConfiguration.ephemeral
        pollCfg.timeoutIntervalForRequest = 1.8
        pollCfg.timeoutIntervalForResource = 2.4
        pollCfg.waitsForConnectivity = false
        self.pollSession = URLSession(configuration: pollCfg)

        let actCfg = URLSessionConfiguration.ephemeral
        actCfg.timeoutIntervalForRequest = 65.0
        actCfg.timeoutIntervalForResource = 70.0
        actCfg.waitsForConnectivity = false
        self.actionSession = URLSession(configuration: actCfg)
    }

    func startPolling() {
        stopPolling()
        Task { await self.pollOnce() }
        pollTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            Task { @MainActor in
                await self.pollOnce()
            }
        }
        if let pollTimer {
            RunLoop.main.add(pollTimer, forMode: .common)
        }
    }

    func stopPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    private func reloadConfigIfChanged() {
        let path = BarConfig.defaultConfigPath()
        let attrs = try? FileManager.default.attributesOfItem(atPath: path.path)
        let currentMtime = attrs?[.modificationDate] as? Date
        if path != config.configPath || currentMtime != configMtime {
            let loaded = BarConfig.load()
            config = loaded.config
            configMtime = loaded.mtime
        }
    }

    private func makeRequest(path: String, method: String = "GET", body: Data? = nil) -> URLRequest? {
        guard let url = URL(string: config.baseURLString + path) else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.cachePolicy = .reloadIgnoringLocalCacheData
        if !config.apiKey.isEmpty {
            req.setValue("Bearer \(config.apiKey)", forHTTPHeaderField: "Authorization")
        }
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = body
        }
        return req
    }

    func pollOnce() async {
        guard !isPolling else { return }
        isPolling = true
        defer { isPolling = false }

        reloadConfigIfChanged()

        guard let healthReq = makeRequest(path: "/health"),
              let metricsReq = makeRequest(path: "/metrics?format=json") else {
            markOffline("Invalid endpoint URL")
            return
        }

        let healthData: Data
        let healthStatus: Int
        do {
            let (data, resp) = try await pollSession.data(for: healthReq)
            healthData = data
            healthStatus = (resp as? HTTPURLResponse)?.statusCode ?? 0
        } catch {
            markOffline("Server offline")
            return
        }

        guard healthStatus == 200,
              let health = try? JSONDecoder().decode(HealthResponse.self, from: healthData) else {
            markOffline("HTTP \(healthStatus)")
            return
        }

        // Fetch /metrics?format=json (may return 401 if API key is required & missing)
        var metrics: MetricsResponse? = nil
        var authWarn: String? = nil
        do {
            let (mData, mResp) = try await pollSession.data(for: metricsReq)
            let mStatus = (mResp as? HTTPURLResponse)?.statusCode ?? 0
            if mStatus == 200 {
                metrics = try? JSONDecoder().decode(MetricsResponse.self, from: mData)
            } else if mStatus == 401 {
                authWarn = "API key required for /metrics"
            }
        } catch {
            // Keep health data even if metrics request timed out
        }

        let modelList = health.models ?? []
        let healthActiveSlots = modelList.reduce(0) { $0 + max(0, $1.active_slots) }
        let healthQueued = modelList.reduce(0) { $0 + max(0, $1.queued) }

        let loaded = metrics?.engine_loaded ?? health.engine_loaded ?? modelList.contains(where: \.loaded)
        let gpu = metrics?.gpu_allocated_bytes ?? health.gpu_allocated_bytes ?? 0
        let rss = metrics?.rss_bytes ?? health.rss_bytes ?? 0
        let slots = metrics?.active_slots ?? healthActiveSlots
        let queued = metrics?.queued ?? healthQueued
        let tokS = max(0.0, metrics?.tok_s ?? 0.0)

        self.isOnline = true
        self.lastError = nil
        self.metricsAuthWarning = authWarn
        self.version = health.version ?? self.version
        self.engineLoaded = loaded
        self.gpuAllocatedBytes = max(0, gpu)
        self.rssBytes = max(0, rss)
        self.activeSlots = max(0, slots)
        self.queuedRequests = max(0, queued)
        self.decodeTokS = tokS
        self.prefillTokS = max(0.0, metrics?.prefill_tok_s ?? 0.0)
        self.prefixCacheHitRate = min(1.0, max(0.0, metrics?.prefix_cache_hit_rate ?? 0.0))
        self.l1PagesUsed = max(0, metrics?.l1_pages_used ?? 0)
        self.l2Bytes = max(0, metrics?.l2_bytes ?? 0)
        self.mtpAcceptRate = min(1.0, max(0.0, metrics?.mtp_accept_rate ?? 0.0))
        self.uptimeSec = max(0.0, metrics?.uptime_sec ?? 0.0)
        self.totalRequests = max(0, metrics?.total_requests ?? 0)
        self.models = modelList
        self.powerInfo = health.power
        self.effectivePolicy = health.effective_policy

        if self.activeSlots > 0 {
            self.visualState = .generating(tokPerSec: self.decodeTokS, activeSlots: self.activeSlots)
        } else if self.engineLoaded || self.gpuAllocatedBytes > 0 {
            self.visualState = .loaded(gpuGiB: Formatters.gib(self.gpuAllocatedBytes))
        } else {
            self.visualState = .idle
        }
    }

    private func markOffline(_ reason: String) {
        self.isOnline = false
        self.lastError = reason
        self.metricsAuthWarning = nil
        self.engineLoaded = false
        self.gpuAllocatedBytes = 0
        self.rssBytes = 0
        self.activeSlots = 0
        self.queuedRequests = 0
        self.decodeTokS = 0.0
        self.prefillTokS = 0.0
        self.prefixCacheHitRate = 0.0
        self.mtpAcceptRate = 0.0
        self.models = []
        self.powerInfo = nil
        self.effectivePolicy = nil
        self.visualState = .offline
    }

    // MARK: - Model & Service Actions

    func showBanner(_ message: String, isError: Bool = false) {
        bannerClearTask?.cancel()
        banner = ActionBanner(message: message, isError: isError)
        bannerClearTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 4_500_000_000)
            guard !Task.isCancelled else { return }
            self?.banner = nil
        }
    }

    func wakeModel(_ modelID: String) {
        guard isOnline, !busyModelIDs.contains(modelID) else { return }
        busyModelIDs.insert(modelID)
        Task {
            defer { self.busyModelIDs.remove(modelID) }
            let body = try? JSONSerialization.data(withJSONObject: ["model": modelID])
            guard let req = makeRequest(path: "/v1/wake", method: "POST", body: body) else { return }
            do {
                let (data, resp) = try await actionSession.data(for: req)
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                if (200..<300).contains(code) {
                    if let wr = try? JSONDecoder().decode(WakeResponse.self, from: data),
                       let ms = wr.wake_ms, ms > 0 {
                        showBanner(String(format: "Woke %@ in %.1fs", modelID, ms / 1000.0))
                    } else {
                        showBanner("\(modelID) is awake")
                    }
                } else {
                    showBanner("Wake \(modelID) failed (HTTP \(code))", isError: true)
                }
            } catch {
                showBanner("Wake failed: \(error.localizedDescription)", isError: true)
            }
            await pollOnce()
        }
    }

    func unloadModel(_ modelID: String) {
        guard isOnline, !busyModelIDs.contains(modelID) else { return }
        busyModelIDs.insert(modelID)
        Task {
            defer { self.busyModelIDs.remove(modelID) }
            let body = try? JSONSerialization.data(withJSONObject: ["model": modelID])
            guard let req = makeRequest(path: "/unload", method: "POST", body: body) else { return }
            do {
                let (_, resp) = try await actionSession.data(for: req)
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                if (200..<300).contains(code) {
                    showBanner("Unloaded \(modelID)")
                } else if code == 409 {
                    showBanner("\(modelID) is busy — cannot unload", isError: true)
                } else {
                    showBanner("Unload \(modelID) failed (HTTP \(code))", isError: true)
                }
            } catch {
                showBanner("Unload failed: \(error.localizedDescription)", isError: true)
            }
            await pollOnce()
        }
    }

    func unloadAll() {
        guard isOnline, !isUnloadingAll else { return }
        isUnloadingAll = true
        Task {
            defer { self.isUnloadingAll = false }
            guard let req = makeRequest(path: "/unload", method: "POST", body: nil) else { return }
            do {
                let (_, resp) = try await actionSession.data(for: req)
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                if (200..<300).contains(code) {
                    showBanner("Unloaded all idle models (GPU RAM freed)")
                } else if code == 409 {
                    showBanner("Active generation in progress — try again when idle", isError: true)
                } else {
                    showBanner("Unload All failed (HTTP \(code))", isError: true)
                }
            } catch {
                showBanner("Unload All failed: \(error.localizedDescription)", isError: true)
            }
            await pollOnce()
        }
    }

    func runService(_ action: String) {
        guard !isServiceActionInFlight else { return }
        isServiceActionInFlight = true
        let cfgPath = config.configPath
        Task {
            defer { self.isServiceActionInFlight = false }
            let res = await ServiceRunner.runServiceAction(action, configPath: cfgPath)
            if res.exitCode == 0 {
                let label = action.prefix(1).uppercased() + action.dropFirst()
                showBanner("\(label) service succeeded")
            } else {
                let detail = res.output.isEmpty ? "exit \(res.exitCode)" : res.output
                showBanner("Service \(action) failed: \(detail)", isError: true)
            }
            // Wait briefly for launchd transition before polling
            try? await Task.sleep(nanoseconds: 600_000_000)
            await pollOnce()
        }
    }

    func openConfig() {
        let url = config.configPath
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.open(url)
        } else {
            let parent = url.deletingLastPathComponent()
            if FileManager.default.fileExists(atPath: parent.path) {
                NSWorkspace.shared.open(parent)
            }
            showBanner("Config not found at \(url.path) (run 'hm init')", isError: true)
        }
    }

    func openLogs() {
        let fm = FileManager.default
        let primary = config.logFilePath
        let launchdLog = primary.deletingLastPathComponent().appendingPathComponent("launchd.log")
        let logDir = primary.deletingLastPathComponent()

        if fm.fileExists(atPath: primary.path) {
            NSWorkspace.shared.open(primary)
        } else if fm.fileExists(atPath: launchdLog.path) {
            NSWorkspace.shared.open(launchdLog)
        } else if fm.fileExists(atPath: logDir.path) {
            NSWorkspace.shared.open(logDir)
        } else {
            showBanner("No log file found at \(primary.path)", isError: true)
        }
    }
}

// MARK: - SwiftUI Popover UI

struct HeavyMetalPopoverView: View {
    @ObservedObject var monitor: HeavyMetalMonitor

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerSection

            if let banner = monitor.banner {
                bannerView(banner)
            }

            if monitor.isOnline {
                if let power = monitor.powerInfo {
                    powerStrip(power, policy: monitor.effectivePolicy)
                }
                metricsGrid
            } else {
                offlineNotice
            }

            modelsSection

            Divider()

            actionsSection
        }
        .padding(14)
        .frame(width: 364)
    }

    private var headerSection: some View {
        HStack(alignment: .center, spacing: 10) {
            ZStack {
                Circle()
                    .fill(monitor.visualState.badgeColor.opacity(0.18))
                    .frame(width: 30, height: 30)
                Image(systemName: monitor.visualState.symbolName)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(monitor.visualState.badgeColor)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text("HeavyMetal")
                        .font(.system(size: 14, weight: .semibold))
                    Text("v\(monitor.version)")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(.quaternary, in: Capsule())
                }
                HStack(spacing: 5) {
                    Text(monitor.config.displayEndpoint)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if monitor.isOnline && monitor.uptimeSec > 0 {
                        Text("· up \(Formatters.duration(monitor.uptimeSec))")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Spacer()

            Text(monitor.visualState.statusLabel.uppercased())
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(monitor.visualState.badgeColor)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(monitor.visualState.badgeColor.opacity(0.14), in: Capsule())

            Button {
                Task { await monitor.pollOnce() }
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.borderless)
            .help("Refresh now")
        }
    }

    private func bannerView(_ banner: ActionBanner) -> some View {
        HStack(spacing: 8) {
            Image(systemName: banner.isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                .font(.system(size: 12))
                .foregroundStyle(banner.isError ? .orange : .green)
            Text(banner.message)
                .font(.system(size: 11))
                .lineLimit(2)
            Spacer(minLength: 4)
            Button {
                monitor.banner = nil
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(
            (banner.isError ? Color.orange : Color.green).opacity(0.12),
            in: RoundedRectangle(cornerRadius: 8)
        )
    }

    private func powerStrip(_ power: PowerHealthInfo, policy: EffectivePolicyInfo?) -> some View {
        let onBattery = power.on_battery ?? false
        let pct = power.battery_percent ?? -1
        let thermal = (power.thermal_state ?? "nominal").lowercased()
        let lowPower = power.low_power_mode ?? false
        let sleepLock = power.sleep_assertion_active ?? false
        let ecoRoute = policy?.prefer_eco_model ?? false

        let thermalColor: Color = {
            switch thermal {
            case "critical", "serious": return .red
            case "fair": return .orange
            default: return .green
            }
        }()

        return HStack(spacing: 8) {
            HStack(spacing: 4) {
                Image(systemName: onBattery ? "battery.75percent" : "bolt.fill")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(onBattery ? .orange : .green)
                Text(onBattery ? (pct >= 0 ? "Battery \(pct)%" : "Battery") : (pct >= 0 ? "AC \(pct)%" : "AC"))
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
            }

            Text("·")
                .foregroundStyle(.tertiary)

            HStack(spacing: 4) {
                Image(systemName: "thermometer.medium")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(thermalColor)
                Text(thermal.capitalized)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(thermal == "nominal" ? .secondary : thermalColor)
            }

            Spacer(minLength: 4)

            if sleepLock {
                Label("Awake", systemImage: "cup.and.saucer.fill")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(.cyan)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.cyan.opacity(0.14), in: Capsule())
            } else if ecoRoute || lowPower {
                Text(lowPower ? "LOW POWER" : "ECO ROUTE")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.orange.opacity(0.14), in: Capsule())
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
    }

    private var metricsGrid: some View {
        VStack(spacing: 8) {
            if let warn = monitor.metricsAuthWarning {
                HStack(spacing: 6) {
                    Image(systemName: "lock.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(.orange)
                    Text(warn)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
            }

            let columns = [
                GridItem(.flexible(), spacing: 8),
                GridItem(.flexible(), spacing: 8),
            ]

            LazyVGrid(columns: columns, spacing: 8) {
                MetricTile(
                    title: "GPU RAM",
                    value: Formatters.bytes(monitor.gpuAllocatedBytes),
                    subtitle: monitor.config.maxLoadedMemoryGB > 0
                        ? String(format: "of %.0f GiB budget", monitor.config.maxLoadedMemoryGB)
                        : "Unified Metal",
                    accent: monitor.gpuAllocatedBytes > 0 ? .green : .secondary,
                    progress: monitor.config.maxLoadedMemoryGB > 0
                        ? min(1.0, Formatters.gib(monitor.gpuAllocatedBytes) / monitor.config.maxLoadedMemoryGB)
                        : nil
                )
                MetricTile(
                    title: "Process RSS",
                    value: Formatters.bytes(monitor.rssBytes),
                    subtitle: "\(Formatters.compactCount(monitor.totalRequests)) reqs served",
                    accent: .primary,
                    progress: nil
                )
                MetricTile(
                    title: "Decode Speed",
                    value: monitor.decodeTokS > 0
                        ? String(format: "%.1f t/s", monitor.decodeTokS)
                        : "0.0 t/s",
                    subtitle: monitor.prefillTokS > 0
                        ? String(format: "Prefill %.0f t/s", monitor.prefillTokS)
                        : "Idle",
                    accent: monitor.activeSlots > 0 ? .orange : .secondary,
                    progress: nil
                )
                MetricTile(
                    title: "Prefix Cache",
                    value: String(format: "%.1f%%", monitor.prefixCacheHitRate * 100.0),
                    subtitle: "L2 \(Formatters.bytes(monitor.l2Bytes)) · \(monitor.l1PagesUsed)p",
                    accent: .cyan,
                    progress: monitor.prefixCacheHitRate
                )
                MetricTile(
                    title: "Active Slots",
                    value: "\(monitor.activeSlots)",
                    subtitle: monitor.queuedRequests > 0 ? "\(monitor.queuedRequests) queued" : "0 queued",
                    accent: monitor.activeSlots > 0 ? .orange : .primary,
                    progress: nil
                )
                MetricTile(
                    title: "MTP3 Accept",
                    value: String(format: "%.1f%%", monitor.mtpAcceptRate * 100.0),
                    subtitle: "Speculative draft",
                    accent: .purple,
                    progress: monitor.mtpAcceptRate
                )
            }
        }
    }

    private var offlineNotice: some View {
        HStack(spacing: 10) {
            Image(systemName: "bolt.slash.circle")
                .font(.system(size: 20))
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text("HeavyMetal daemon is not running")
                    .font(.system(size: 12, weight: .medium))
                Text("Start the LaunchAgent below or run 'hm serve'.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(10)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
    }

    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("MODELS")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if monitor.isOnline && !monitor.models.isEmpty {
                    let loadedCount = monitor.models.filter(\.loaded).count
                    Text("\(loadedCount)/\(monitor.models.count) loaded")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }

            if monitor.isOnline && !monitor.models.isEmpty {
                VStack(spacing: 6) {
                    ForEach(monitor.models) { model in
                        ModelRowView(
                            model: model,
                            isBusy: monitor.busyModelIDs.contains(model.id),
                            onWake: { monitor.wakeModel(model.id) },
                            onUnload: { monitor.unloadModel(model.id) }
                        )
                    }
                }
            } else if !monitor.config.configuredModels.isEmpty {
                VStack(spacing: 6) {
                    ForEach(monitor.config.configuredModels, id: \.self) { modelID in
                        HStack {
                            Text(modelID)
                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                            Spacer()
                            Text("OFFLINE")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.quaternary, in: Capsule())
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
                    }
                }
            } else {
                Text("No models configured. Run 'hm init' to register HMQ checkpoints.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .padding(.vertical, 4)
            }
        }
    }

    private var actionsSection: some View {
        VStack(spacing: 8) {
            Button {
                monitor.unloadAll()
            } label: {
                HStack(spacing: 6) {
                    if monitor.isUnloadingAll {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: "memorychip")
                    }
                    Text("Unload All (Free GPU RAM)")
                        .font(.system(size: 12, weight: .medium))
                }
                .frame(maxWidth: .infinity)
            }
            .controlSize(.regular)
            .buttonStyle(.borderedProminent)
            .tint(.indigo)
            .disabled(!monitor.isOnline || !monitor.engineLoaded || monitor.activeSlots > 0 || monitor.isUnloadingAll)

            HStack(spacing: 8) {
                Button {
                    monitor.runService("restart")
                } label: {
                    Label("Restart Service", systemImage: "arrow.triangle.2.circlepath")
                        .font(.system(size: 11.5))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(monitor.isServiceActionInFlight)

                Button {
                    monitor.runService(monitor.isOnline ? "stop" : "start")
                } label: {
                    Label(
                        monitor.isOnline ? "Stop Service" : "Start Service",
                        systemImage: monitor.isOnline ? "stop.circle" : "play.circle"
                    )
                    .font(.system(size: 11.5))
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(monitor.isServiceActionInFlight)
            }

            HStack(spacing: 12) {
                Button {
                    monitor.openConfig()
                } label: {
                    Label("Open Config", systemImage: "gearshape")
                        .font(.system(size: 11))
                }
                .buttonStyle(.borderless)

                Button {
                    monitor.openLogs()
                } label: {
                    Label("Open Logs", systemImage: "doc.text")
                        .font(.system(size: 11))
                }
                .buttonStyle(.borderless)

                Spacer()

                Button {
                    NSApp.terminate(nil)
                } label: {
                    Text("Quit HeavyMetalBar")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
            }
            .padding(.top, 2)
        }
    }
}

private struct MetricTile: View {
    let title: String
    let value: String
    let subtitle: String
    let accent: Color
    let progress: Double?

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 14, weight: .semibold, design: .monospaced))
                .foregroundStyle(accent)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            if let progress {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(Color.secondary.opacity(0.18))
                        Capsule()
                            .fill(accent.opacity(0.85))
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, max(0.0, progress)))))
                    }
                }
                .frame(height: 3)
                .padding(.vertical, 1)
            }
            Text(subtitle)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct ModelRowView: View {
    let model: HealthModelStatus
    let isBusy: Bool
    let onWake: () -> Void
    let onUnload: () -> Void

    private var badgeText: String {
        if model.active_slots > 0 { return "ACTIVE" }
        return model.loaded ? "LOADED" : "IDLE"
    }

    private var badgeColor: Color {
        if model.active_slots > 0 { return .orange }
        return model.loaded ? .green : .secondary
    }

    private var subline: String {
        var parts: [String] = []
        if let arch = model.arch, !arch.isEmpty {
            parts.append(arch)
        }
        if let aliases = model.aliases, !aliases.isEmpty {
            parts.append("+\(aliases.count) alias")
        }
        if model.loaded {
            if model.active_slots > 0 {
                parts.append("\(model.active_slots) slot\(model.active_slots == 1 ? "" : "s")")
            } else if model.idle_timeout_sec > 0 {
                parts.append("idle \(Int(model.idle_seconds))s/\(model.idle_timeout_sec)s")
            } else {
                parts.append("pinned")
            }
        }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(model.id)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .lineLimit(1)
                    Text(badgeText)
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(badgeColor)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(badgeColor.opacity(0.14), in: Capsule())
                }
                if !subline.isEmpty {
                    Text(subline)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 4)

            if isBusy {
                ProgressView()
                    .controlSize(.small)
                    .frame(width: 54)
            } else if model.loaded {
                Button("Unload", action: onUnload)
                    .font(.system(size: 11))
                    .controlSize(.small)
                    .buttonStyle(.bordered)
                    .disabled(model.active_slots > 0)
                    .help(model.active_slots > 0 ? "Cannot unload while generating" : "Unload \(model.id) from GPU RAM")
            } else {
                Button("Wake", action: onWake)
                    .font(.system(size: 11))
                    .controlSize(.small)
                    .buttonStyle(.bordered)
                    .help("Pre-load \(model.id) into GPU RAM")
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
    }
}

// MARK: - AppKit Menu Bar Controller & Entry Point

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let monitor = HeavyMetalMonitor()
    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private var cancellables: Set<AnyCancellable> = []
    private var outsideClickMonitor: Any?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            button.imagePosition = .imageLeading
            button.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium)
            button.target = self
            button.action = #selector(handleStatusItemClick(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }

        let hosting = NSHostingController(rootView: HeavyMetalPopoverView(monitor: monitor))
        hosting.sizingOptions = .preferredContentSize
        popover = NSPopover()
        popover.contentViewController = hosting
        popover.behavior = .transient
        popover.animates = true

        monitor.$visualState
            .receive(on: RunLoop.main)
            .sink { [weak self] state in
                self?.updateStatusButton(state)
            }
            .store(in: &cancellables)

        updateStatusButton(monitor.visualState)
        monitor.startPolling()
    }

    func applicationWillTerminate(_ notification: Notification) {
        monitor.stopPolling()
        removeOutsideClickMonitor()
    }

    private func updateStatusButton(_ state: ServerVisualState) {
        guard let button = statusItem.button else { return }
        let cfg = NSImage.SymbolConfiguration(pointSize: 13, weight: .medium)
        let img = NSImage(systemSymbolName: state.symbolName, accessibilityDescription: "HeavyMetal")?
            .withSymbolConfiguration(cfg)
        img?.isTemplate = true
        button.image = img
        button.title = " " + state.menuBarTitle
        button.toolTip = "HeavyMetal (\(monitor.config.displayEndpoint)) — \(state.statusLabel)"
    }

    @objc private func handleStatusItemClick(_ sender: NSStatusBarButton) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            showContextMenu(anchor: sender)
            return
        }
        togglePopover(anchor: sender)
    }

    private func togglePopover(anchor: NSStatusBarButton) {
        if popover.isShown {
            closePopover()
        } else {
            popover.show(relativeTo: anchor.bounds, of: anchor, preferredEdge: .minY)
            NSApp.activate()
            installOutsideClickMonitor()
            Task { await monitor.pollOnce() }
        }
    }

    private func closePopover() {
        popover.performClose(nil)
        removeOutsideClickMonitor()
    }

    private func installOutsideClickMonitor() {
        removeOutsideClickMonitor()
        outsideClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor in
                self?.closePopover()
            }
        }
    }

    private func removeOutsideClickMonitor() {
        if let monitorRef = outsideClickMonitor {
            NSEvent.removeMonitor(monitorRef)
            outsideClickMonitor = nil
        }
    }

    private func showContextMenu(anchor: NSStatusBarButton) {
        closePopover()
        let menu = NSMenu()

        let header = NSMenuItem(
            title: "HeavyMetal — \(monitor.visualState.statusLabel) (\(monitor.config.displayEndpoint))",
            action: nil,
            keyEquivalent: ""
        )
        header.isEnabled = false
        menu.addItem(header)
        menu.addItem(.separator())

        let unloadItem = NSMenuItem(title: "Unload All (Free GPU RAM)", action: #selector(menuUnloadAll), keyEquivalent: "")
        unloadItem.target = self
        unloadItem.isEnabled = monitor.isOnline && monitor.engineLoaded && monitor.activeSlots == 0
        menu.addItem(unloadItem)

        let restartItem = NSMenuItem(title: "Restart Service", action: #selector(menuRestartService), keyEquivalent: "")
        restartItem.target = self
        menu.addItem(restartItem)

        let toggleSvcItem = NSMenuItem(
            title: monitor.isOnline ? "Stop Service" : "Start Service",
            action: #selector(menuToggleService),
            keyEquivalent: ""
        )
        toggleSvcItem.target = self
        menu.addItem(toggleSvcItem)

        menu.addItem(.separator())

        let cfgItem = NSMenuItem(title: "Open Config", action: #selector(menuOpenConfig), keyEquivalent: "")
        cfgItem.target = self
        menu.addItem(cfgItem)

        let logItem = NSMenuItem(title: "Open Logs", action: #selector(menuOpenLogs), keyEquivalent: "")
        logItem.target = self
        menu.addItem(logItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "Quit HeavyMetalBar", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: anchor.bounds.height + 4), in: anchor)
    }

    @objc private func menuUnloadAll() { monitor.unloadAll() }
    @objc private func menuRestartService() { monitor.runService("restart") }
    @objc private func menuToggleService() { monitor.runService(monitor.isOnline ? "stop" : "start") }
    @objc private func menuOpenConfig() { monitor.openConfig() }
    @objc private func menuOpenLogs() { monitor.openLogs() }
    @objc private func menuQuit() { NSApp.terminate(nil) }
}

@main
struct HeavyMetalBarApp {
    @MainActor
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
