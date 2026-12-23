import AppKit
import AVFoundation
import Combine
import CoreAudio
import Foundation
import ServiceManagement
import SwiftUI

/// Values that change many times a second while audio runs. Kept out of AppController because
/// every change there also redraws the menu bar icon, which is expensive.
@MainActor
final class Meters: ObservableObject {
    @Published var inputLevel: Float = 0
    @Published var outputLevel: Float = 0
    @Published var cpuLoad: Double = 0
    @Published var latency = AppController.Latency()
    @Published var recordProgress: Double = 0
}

/// App state, settings and the glue between the UI and the audio pipeline.
@MainActor
final class AppController: ObservableObject {
    // Settings (persisted).
    @Published var isEnabled: Bool {
        didSet {
            save()
            // Apps already recording when the user turns this off are left alone: no prompt,
            // and an "Always" rule doesn't switch it straight back on.
            if !isEnabled {
                promptedApps.formUnion(AudioDevices.micUsers(virtualMic: AudioDevices.virtualMic()?.id).map(\.bundleID))
            }
            pushOptions()
            if hideWhenOff { restart() }
        }
    }
    @Published var removeNoise: Bool { didSet { save(); pushOptions() } }
    @Published var onlyMyVoice: Bool { didSet { save(); pushOptions() } }
    @Published var chunkMs: Int { didSet { save(); pushOptions() } }
    /// "auto" or a Quality raw value.
    @Published var qualityMode: String { didSet { save(); autoQuality = AutoQuality(); pushOptions() } }
    @Published var hideWhenOff: Bool { didSet { save(); restart() } }
    @Published var micPrompts: Bool { didSet { save() } }
    @Published var autoCheckUpdates: Bool { didSet { save() } }
    @Published private(set) var appRules: [String: String] { didSet { save() } }   // bundle ID -> AppRule
    @Published private(set) var knownApps: [String: String] { didSet { save() } }  // bundle ID -> name
    @Published var outputGainDB: Double { didSet { save(); pushOptions() } }
    @Published var selectedInputUID: String { didSet { save(); restart() } }

    // Live state.
    @Published private(set) var inputs: [AudioDevice] = []
    @Published private(set) var activeInputName = ""
    @Published private(set) var driverInstalled = false
    @Published private(set) var micAllowed = true
    @Published private(set) var modelsFound = true
    @Published private(set) var errorText: String?
    let meters = Meters()
    /// "Only my voice" is paused by Auto quality because the Mac is busy.
    @Published private(set) var voicePausedByAuto = false
    @Published private(set) var virtualMicHidden = AudioDevices.isVirtualMicHidden()

    // Maintenance.
    @Published private(set) var installedDriverVersion = DriverManager.installedVersion
    @Published private(set) var driverBusy = false
    @Published var maintenanceMessage: String?
    @Published private(set) var availableUpdate: UpdateChecker.Release?
    @Published private(set) var hasVoiceSample = false
    /// True while no call app is using the virtual mic: the real mic is closed.
    @Published private(set) var isIdle = false

    // Enrollment.
    @Published private(set) var isRecording = false
    @Published var enrollMessage: String?
    /// The last recording was saved; the training window shows a clear "done".
    @Published private(set) var enrollSucceeded = false
    /// macOS Mic Mode "Voice Isolation" is on for this app: Apple's filter then runs
    /// before ours and can cut the voice during noise.
    @Published private(set) var systemVoiceIsolationOn = false

    @Published var launchAtLogin: Bool = SMAppService.mainApp.status == .enabled {
        didSet { setLaunchAtLogin(launchAtLogin) }
    }

    static let enrollSeconds = 12.0

    private let pipeline = AudioPipeline()
    private(set) lazy var soundCheck = SoundCheck(tap: pipeline.clip)
    private let models = ModelFiles.inBundle()
    private var voiceSample: [Float]?
    private var watcher: AudioDeviceWatcher?
    private var meterTimer: Timer?
    private var restartWork: DispatchWorkItem?
    private var usageWatcher: VirtualMicUsageWatcher?
    private var usageWatcherDevice: AudioDeviceID = 0
    private var enrollmentWindowOpen = false
    private let defaults = UserDefaults.standard
    private var autoQuality = AutoQuality()
    private var cpuUsage = CPUUsage()
    private var meterTicks = 0
    private var micWatcher: MicWatcher?
    private var micUserFirstSeen: [String: Date] = [:]
    private var promptedApps: Set<String> = []

    struct Latency {
        var noiseMs: Double?
        var voiceMs: Double?
        var totalMs: Double = 0
        var quality: Quality?
        var workers = 0
    }

    static let bundledDriverVersion = DriverManager.bundledVersion
    var driverNeedsUpdate: Bool {
        guard let installed = installedDriverVersion, let bundled = Self.bundledDriverVersion else { return false }
        return bundled.compare(installed, options: .numeric) == .orderedDescending
    }

    var menuBarIcon: String {
        if !isEnabled { return "mic.slash" }
        if !driverInstalled && virtualMicHidden { return "mic.slash" }
        if errorText != nil || !driverInstalled { return "exclamationmark.triangle" }
        if isIdle { return "waveform.circle" }
        return onlyMyVoice && hasVoiceSample ? "person.wave.2.fill" : "waveform.circle.fill"
    }

    init() {
        let defaults = UserDefaults.standard
        defaults.register(defaults: [
            "isEnabled": true, "removeNoise": true, "onlyMyVoice": false,
            "chunkMs": 40, "outputGainDB": 0.0, "selectedInputUID": "",
            "qualityMode": "auto", "hideWhenOff": true, "micPrompts": true, "autoCheckUpdates": true,
        ])
        isEnabled = defaults.bool(forKey: "isEnabled")
        removeNoise = defaults.bool(forKey: "removeNoise")
        onlyMyVoice = defaults.bool(forKey: "onlyMyVoice")
        chunkMs = defaults.integer(forKey: "chunkMs")
        outputGainDB = defaults.double(forKey: "outputGainDB")
        selectedInputUID = defaults.string(forKey: "selectedInputUID") ?? ""
        qualityMode = defaults.string(forKey: "qualityMode") ?? "auto"
        hideWhenOff = defaults.bool(forKey: "hideWhenOff")
        micPrompts = defaults.bool(forKey: "micPrompts")
        autoCheckUpdates = defaults.bool(forKey: "autoCheckUpdates")
        appRules = defaults.dictionary(forKey: "appRules") as? [String: String] ?? [:]
        knownApps = defaults.dictionary(forKey: "knownApps") as? [String: String] ?? [:]

        modelsFound = models != nil
        voiceSample = VoiceSampleStore.load()
        hasVoiceSample = voiceSample != nil

        watcher = AudioDeviceWatcher { [weak self] in
            Task { @MainActor in self?.devicesChanged() }
        }

        micWatcher = MicWatcher { [weak self] users in self?.micUsersChanged(users) }
        soundCheck.micChanged = { [weak self] in self?.usageChanged() }

        Task { await requestMicAccess() }
        if autoCheckUpdates { Task { await checkForUpdates(quietly: true) } }
    }

    // MARK: - Mic permission

    private func requestMicAccess() async {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            micAllowed = true
        case .notDetermined:
            micAllowed = await AVCaptureDevice.requestAccess(for: .audio)
        default:
            micAllowed = false
        }
        restart()
    }

    func openMicPrivacySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    // MARK: - Pipeline

    private var isAuto: Bool { qualityMode == "auto" }

    private var currentOptions: ProcessingOptions {
        ProcessingOptions(
            enabled: isEnabled,
            removeNoise: removeNoise,
            quality: isAuto ? autoQuality.quality : Quality(rawValue: qualityMode) ?? .balanced,
            onlyMyVoice: onlyMyVoice && hasVoiceSample && (!isAuto || autoQuality.allowsVoice),
            chunkMs: chunkMs,
            outputGainDB: Float(outputGainDB))
    }

    private func pushOptions() {
        voicePausedByAuto = isAuto && onlyMyVoice && hasVoiceSample && !autoQuality.allowsVoice
        pipeline.processor?.update(options: currentOptions)
    }

    private func devicesChanged() {
        // Coalesce the bursts of notifications CoreAudio sends.
        restartWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            Task { @MainActor in self?.restartIfNeeded() }
        }
        restartWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3, execute: work)
    }

    private func restartIfNeeded() {
        inputs = AudioDevices.inputs()
        syncHidden()
        micWatcher?.watch(inputs: inputs.map(\.id), virtualMic: AudioDevices.virtualMic()?.id)
        let wanted = resolvedInput()
        let virtualPresent = AudioDevices.virtualMic() != nil
        let inputChanged = pipeline.isRunning && wanted?.id != pipeline.inputDevice?.id
        let presenceChanged = !virtualMicHidden && virtualPresent != driverInstalled
        if inputChanged || presenceChanged || (!pipeline.isRunning && micNeeded()) {
            restart()
        }
    }

    func restart() {
        inputs = AudioDevices.inputs()
        installedDriverVersion = DriverManager.installedVersion
        syncHidden()
        micWatcher?.watch(inputs: inputs.map(\.id), virtualMic: AudioDevices.virtualMic()?.id)
        let virtualMic = AudioDevices.virtualMic() // nil while hidden
        if virtualMic == nil, !virtualMicHidden {
            pipeline.stop()
            driverInstalled = false
            errorText = PipelineError.noVirtualMic.localizedDescription
            return
        }
        driverInstalled = true
        if let virtualMic { watchUsage(of: virtualMic.id) }

        guard micAllowed else {
            pipeline.stop()
            errorText = "Microphone access is off for Mac Voice Isolator."
            return
        }
        guard let input = resolvedInput() else {
            pipeline.stop()
            errorText = PipelineError.noMicrophone.localizedDescription
            return
        }

        activeInputName = input.name

        // Keep the real microphone closed until a call app listens to the
        // virtual mic (or voice training or the sound check needs it).
        guard micNeeded(virtualMic: virtualMic?.id) else {
            pipeline.stop()
            isIdle = true
            errorText = models == nil ? "AI models are missing from the app bundle." : nil
            return
        }
        isIdle = false

        autoQuality = AutoQuality() // each call starts at the best quality the Mac can afford
        voicePausedByAuto = false
        do {
            try pipeline.start(input: input, output: virtualMic, models: models,
                               options: currentOptions, voiceSample: voiceSample)
            startMeters()
            errorText = models == nil ? "AI models are missing from the app bundle." : nil
        } catch {
            errorText = error.localizedDescription
        }
    }

    /// The real mic to record from. While the virtual mic is the system default (the app
    /// may have made it so), "System default" means the default from before that.
    private func resolvedInput() -> AudioDevice? {
        AudioDevices.resolveInput(uid: selectedInputUID,
                                  whenDefaultIsVirtual: defaults.string(forKey: "previousDefaultInputUID") ?? "")
    }

    /// Reads the driver's state back (a coreaudiod restart shows the device again), then
    /// hides or shows the virtual mic to match the switch.
    private func syncHidden() {
        virtualMicHidden = AudioDevices.isVirtualMicHidden()
        setVirtualMicHidden(!isEnabled && hideWhenOff)
    }

    /// Hides or shows the virtual mic. Before hiding, gives the system default back to the
    /// real mic it replaced. Older drivers can't hide; then the mic stays and passes through.
    private func setVirtualMicHidden(_ hidden: Bool) {
        guard hidden != virtualMicHidden, AudioDevices.canHideVirtualMic() else { return }
        if hidden, let vm = AudioDevices.virtualMic(), AudioDevices.defaultInputID() == vm.id,
           let previous = resolvedInput() {
            AudioDevices.setDefaultInput(previous.id)
        }
        if hidden { pipeline.stop() } // stop writing to the device before it goes away
        guard AudioDevices.setVirtualMicHidden(hidden) else { return }
        virtualMicHidden = hidden
        // CoreAudio forgets listeners on a removed device; re-attach when it comes back.
        usageWatcher = nil
        usageWatcherDevice = 0
    }

    /// Whether the real mic should be open right now. Drivers from before this
    /// feature can't report listeners, so then the mic stays open as before.
    private func micNeeded(virtualMic: AudioDeviceID? = nil) -> Bool {
        if enrollmentWindowOpen || soundCheck.isRecording { return true }
        guard let id = virtualMic ?? AudioDevices.virtualMic()?.id else { return false }
        guard let users = AudioDevices.virtualMicUsers(id) else { return true }
        return users > 0
    }

    private func watchUsage(of device: AudioDeviceID) {
        guard usageWatcherDevice != device else { return }
        usageWatcherDevice = device
        usageWatcher = VirtualMicUsageWatcher(device: device) { [weak self] in
            Task { @MainActor in self?.usageChanged() }
        }
    }

    private func usageChanged() {
        let needed = micNeeded()
        if needed && !pipeline.isRunning {
            restart()
        } else if !needed && pipeline.isRunning && !isRecording {
            pipeline.stop()
            isIdle = true
        }
    }

    func startSoundCheck() {
        soundCheck.record()
        if !pipeline.isRunning { soundCheck.discard() } // it failed to start; the status says why
    }

    func enrollmentWindowOpened() {
        enrollmentWindowOpen = true
        if !isRecording { // a message from an earlier session would read as this one's result
            enrollMessage = nil
            enrollSucceeded = false
        }
        usageChanged()
    }

    func enrollmentWindowClosed() {
        if isRecording { cancelEnrollment() }
        enrollmentWindowOpen = false
        usageChanged()
    }

    private func startMeters() {
        guard meterTimer == nil else { return }
        meterTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 15, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tickMeters() }
        }
    }

    private func tickMeters() {
        guard pipeline.isRunning else { // stopped, from any path: no wakeups while idle
            meterTimer?.invalidate()
            meterTimer = nil
            meters.inputLevel = 0
            meters.outputLevel = 0
            meters.cpuLoad = 0
            meters.latency = Latency()
            systemVoiceIsolationOn = false
            soundCheck.stop() // keep what was recorded
            return
        }
        soundCheck.tick()
        let levels = pipeline.takeLevels()
        // Smooth falloff for the meters.
        meters.inputLevel = max(levels.input, meters.inputLevel * 0.8)
        meters.outputLevel = max(levels.output, meters.outputLevel * 0.8)
        if let stats = pipeline.processor?.currentStats() {
            meters.cpuLoad = stats.load
            if let modelError = stats.modelError, errorText == nil {
                errorText = modelError
            }
            meterTicks += 1
            if meterTicks % 15 == 0 { // once a second, and only while the pipeline runs
                // Only on change: every AppController publish redraws the menu bar icon.
                let appleFilter = AVCaptureDevice.activeMicrophoneMode == .voiceIsolation
                if appleFilter != systemVoiceIsolationOn { systemVoiceIsolationOn = appleFilter }
                meters.latency = Latency(noiseMs: stats.noiseMs, voiceMs: stats.voiceMs, totalMs: stats.totalMs,
                                         quality: stats.quality, workers: stats.workers)
                if isAuto, let cpu = cpuUsage.sample() {
                    let before = (autoQuality.quality, autoQuality.allowsVoice)
                    autoQuality.update(cpu: cpu, aiLoad: stats.load, thermal: ProcessInfo.processInfo.thermalState)
                    if before != (autoQuality.quality, autoQuality.allowsVoice) { pushOptions() }
                }
            }
        }
    }

    // MARK: - Apps using a mic without noise cancelling

    func rule(for bundleID: String) -> AppRule {
        appRules[bundleID].flatMap(AppRule.init) ?? (defaultIgnoredApps.contains(bundleID) ? .never : .ask)
    }

    func setRule(_ rule: AppRule, for bundleID: String) {
        appRules[bundleID] = rule.rawValue
    }

    private func micUsersChanged(_ users: [MicUser]) {
        let ids = Set(users.map(\.bundleID))
        promptedApps.formIntersection(ids) // an app that stopped may be offered again next time
        micUserFirstSeen = micUserFirstSeen.filter { ids.contains($0.key) }
        for user in users where knownApps[user.bundleID] == nil {
            knownApps[user.bundleID] = user.name
        }
        guard micPrompts else { return }
        for user in users where (!isEnabled || !user.usesVirtualMic) && !promptedApps.contains(user.bundleID) {
            // Recording for 2 s or more: skips dictation blips and Siri.
            let firstSeen = micUserFirstSeen[user.bundleID] ?? Date()
            micUserFirstSeen[user.bundleID] = firstSeen
            guard Date().timeIntervalSince(firstSeen) >= 2 else { continue }
            promptedApps.insert(user.bundleID)
            switch rule(for: user.bundleID) {
            case .never:
                break
            case .always:
                turnOnNoiseCancelling(for: user)
            case .ask:
                MicPrompt.show(app: user, noiseCancellingOn: isEnabled,
                               turnOn: { [weak self] in self?.turnOnNoiseCancelling(for: user) },
                               setRule: { [weak self] rule in self?.setRule(rule, for: user.bundleID) })
            }
        }
    }

    /// Turns processing on and makes the virtual mic the system default, which apps set to
    /// "System default" follow. Apps that picked a specific mic need it changed in their settings.
    func turnOnNoiseCancelling(for user: MicUser?) {
        if !isEnabled { isEnabled = true } // assigning true again would restart the audio
        guard user?.usesVirtualMic != true else { return }
        // The device appears a moment after it's un-hidden.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            guard let self, let vm = AudioDevices.virtualMic(),
                  let current = AudioDevices.defaultInputID(), current != vm.id else { return }
            if let uid = AudioDevices.all().first(where: { $0.id == current })?.uid {
                self.defaults.set(uid, forKey: "previousDefaultInputUID")
            }
            AudioDevices.setDefaultInput(vm.id)
        }
    }

    // MARK: - Driver and updates

    func installDriver() { runDriverTask("Driver installed.") { try await DriverManager.install() } }
    func uninstallDriver() { runDriverTask("Driver removed. The app stays installed.") { try await DriverManager.uninstall() } }

    private func runDriverTask(_ success: String, _ task: @escaping () async throws -> Void) {
        driverBusy = true
        maintenanceMessage = nil
        pipeline.stop()
        Task {
            do {
                try await task()
                maintenanceMessage = success
            } catch {
                maintenanceMessage = error.localizedDescription
            }
            driverBusy = false
            virtualMicHidden = false // coreaudiod restarted: the device is visible again
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            restart()
        }
    }

    func checkForUpdates(quietly: Bool = false) async {
        do {
            availableUpdate = try await UpdateChecker.newerRelease()
            if !quietly {
                maintenanceMessage = availableUpdate.map { "Version \($0.version) is available." }
                    ?? "You have the latest version (\(UpdateChecker.currentVersion))."
            }
        } catch {
            if !quietly { maintenanceMessage = "Couldn't check for updates: \(error.localizedDescription)" }
        }
    }

    // MARK: - Voice enrollment

    func startEnrollment() {
        guard pipeline.isRunning, let processor = pipeline.processor else {
            enrollMessage = "Audio isn't running yet. Check the status in the menu."
            return
        }
        isRecording = true
        meters.recordProgress = 0
        enrollMessage = nil
        enrollSucceeded = false
        processor.capture(seconds: Self.enrollSeconds) { [weak self] progress in
            Task { @MainActor in self?.meters.recordProgress = progress }
        } completion: { [weak self] samples in
            Task { @MainActor in self?.finishEnrollment(samples) }
        }
    }

    func cancelEnrollment() {
        pipeline.processor?.cancelCapture()
        isRecording = false
        meters.recordProgress = 0
    }

    private func finishEnrollment(_ samples: [Float]) {
        // Cancelled (or the window closed) while the result was on its way.
        guard isRecording else { return }
        isRecording = false
        let rms = sqrt(samples.reduce(0) { $0 + $1 * $1 } / Float(max(1, samples.count)))
        guard rms > 0.005 else {
            enrollMessage = "That was too quiet. Move closer to the mic and try again."
            return
        }
        do {
            try VoiceSampleStore.save(samples)
            voiceSample = samples
            hasVoiceSample = true
            pipeline.processor?.update(voiceSample: samples)
            onlyMyVoice = true
            enrollSucceeded = true
            enrollMessage = "Saved. \"Only my voice\" is now on."
        } catch {
            enrollMessage = "Couldn't save the voice sample: \(error.localizedDescription)"
        }
    }

    func deleteVoiceSample() {
        VoiceSampleStore.delete()
        voiceSample = nil
        hasVoiceSample = false
        onlyMyVoice = false
        pipeline.processor?.update(voiceSample: nil)
    }

    // MARK: - Settings

    private func save() {
        defaults.set(isEnabled, forKey: "isEnabled")
        defaults.set(removeNoise, forKey: "removeNoise")
        defaults.set(onlyMyVoice, forKey: "onlyMyVoice")
        defaults.set(chunkMs, forKey: "chunkMs")
        defaults.set(outputGainDB, forKey: "outputGainDB")
        defaults.set(selectedInputUID, forKey: "selectedInputUID")
        defaults.set(qualityMode, forKey: "qualityMode")
        defaults.set(hideWhenOff, forKey: "hideWhenOff")
        defaults.set(micPrompts, forKey: "micPrompts")
        defaults.set(autoCheckUpdates, forKey: "autoCheckUpdates")
        defaults.set(appRules, forKey: "appRules")
        defaults.set(knownApps, forKey: "knownApps")
    }

    private func setLaunchAtLogin(_ on: Bool) {
        do {
            if on {
                try SMAppService.mainApp.register()
            } else {
                try SMAppService.mainApp.unregister()
            }
        } catch {
            errorText = "Couldn't change Launch at Login: \(error.localizedDescription)"
        }
    }
}

/// The enrolled voice, kept locally as raw 48 kHz float samples.
enum VoiceSampleStore {
    static var url: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("VoiceIsolator", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("voice-sample-48k.f32")
    }

    static func load() -> [Float]? {
        guard let data = try? Data(contentsOf: url), data.count >= 4 * 48000 * 3 else { return nil }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    static func save(_ samples: [Float]) throws {
        let data = samples.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url, options: .atomic)
    }

    static func delete() {
        try? FileManager.default.removeItem(at: url)
    }
}
