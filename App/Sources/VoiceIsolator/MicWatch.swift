import AppKit
import CoreAudio
import SwiftUI

/// What to do when an app starts recording without noise cancelling.
enum AppRule: String, CaseIterable, Identifiable {
    case ask, always, never
    var id: String { rawValue }
    var title: String {
        switch self {
        case .ask: return "Ask"
        case .always: return "Always turn on"
        case .never: return "Ignore"
        }
    }
}

/// Apps that record for their own reasons (dictation, screen recording, AI assistants, ...),
/// ignored until the user picks another rule. From anarlog's default list.
let defaultIgnoredApps: Set<String> = [
    "com.electron.wispr-flow", "com.seewillow.WillowMac", "com.superduper.superwhisper",
    "com.prakashjoshipax.VoiceInk", "com.goodsnooze.macwhisper", "com.descript.beachcube",
    "com.apple.VoiceMemos", "com.electron.aqua-voice",
    "dev.warp.Warp-Stable", "com.exafunction.windsurf", "com.microsoft.VSCode", "com.todesktop.230313mzl4w4u92",
    "so.cap.desktop", "com.timpler.screenstudio", "com.loom.desktop", "com.obsproject.obs-studio",
    "pl.maketheweb.cleanshotx", "com.wulkano.kap", "net.telestream.screenflow10", "com.techsmith.camtasia2024",
    "com.apple.QuickTimePlayerX", "com.apple.screenshot.launcher",
    "com.openai.chat", "com.openai.codex", "com.anthropic.claudefordesktop",
    "com.raycast.macos", "com.apple.garageband10", "com.apple.Sound-Settings.extension",
    "com.hyprnote.stable", "com.hyprnote.nightly",
]

/// Reports the apps recording from a microphone. Polls every 2 s, and only while some
/// microphone is running; otherwise it just waits on CoreAudio notifications.
@MainActor
final class MicWatcher {
    private let onChange: ([MicUser]) -> Void
    private var watched: [AudioDeviceID: AudioObjectPropertyListenerBlock] = [:]
    private var timer: Timer?
    private var virtualMic: AudioDeviceID?

    init(onChange: @escaping ([MicUser]) -> Void) {
        self.onChange = onChange
    }

    /// Call when the device list changes. `inputs` are the real microphones.
    func watch(inputs: [AudioDeviceID], virtualMic: AudioDeviceID?) {
        self.virtualMic = virtualMic
        let wanted = Set(inputs + (virtualMic.map { [$0] } ?? []))
        for (device, block) in watched where !wanted.contains(device) {
            var address = Self.runningAddress
            AudioObjectRemovePropertyListenerBlock(device, &address, DispatchQueue.main, block)
            watched[device] = nil
        }
        for device in wanted where watched[device] == nil {
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                Task { @MainActor in self?.update() }
            }
            var address = Self.runningAddress
            if AudioObjectAddPropertyListenerBlock(device, &address, DispatchQueue.main, block) == noErr {
                watched[device] = block
            }
        }
        update()
    }

    private func update() {
        let anyRunning = watched.keys.contains { AudioDevices.isRunningSomewhere($0) }
        if anyRunning, timer == nil {
            timer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.poll() }
            }
        } else if !anyRunning {
            timer?.invalidate()
            timer = nil
        }
        poll()
    }

    private func poll() {
        let users = AudioDevices.micUsers(virtualMic: virtualMic)
        // Deliver later, so a prompt action can't re-enter AppController.restart() mid-call.
        DispatchQueue.main.async { [weak self] in self?.onChange(users) }
    }

    private static let runningAddress = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
}

// MARK: - The prompt

/// Small floating panel, like anarlog's: it doesn't take focus from the call app.
@MainActor
enum MicPrompt {
    private static var panel: NSPanel?
    private static var dismissWork: DispatchWorkItem?

    static func show(app: MicUser, noiseCancellingOn: Bool,
                     turnOn: @escaping () -> Void, setRule: @escaping (AppRule) -> Void) {
        close()
        let view = MicPromptView(
            app: app, noiseCancellingOn: noiseCancellingOn,
            turnOn: { turnOn(); close() },
            always: { setRule(.always); turnOn(); close() },
            ignore: { setRule(.never); close() },
            dismiss: { close() })
        let host = NSHostingView(rootView: view)
        let size = host.fittingSize
        let p = NSPanel(contentRect: NSRect(origin: .zero, size: size),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.contentView = host
        p.isFloatingPanel = true
        p.level = .statusBar
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        p.backgroundColor = .clear
        p.hasShadow = true
        if let screen = NSScreen.main?.visibleFrame {
            p.setFrameOrigin(NSPoint(x: screen.maxX - size.width - 16, y: screen.maxY - size.height - 16))
        }
        p.orderFrontRegardless()
        panel = p
        let work = DispatchWorkItem { close() }
        dismissWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 20, execute: work)
    }

    static func close() {
        dismissWork?.cancel()
        panel?.orderOut(nil)
        panel = nil
    }
}

private struct MicPromptView: View {
    let app: MicUser
    let noiseCancellingOn: Bool
    let turnOn: () -> Void
    let always: () -> Void
    let ignore: () -> Void
    let dismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "waveform.circle.fill").font(.title).foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 3) {
                    Text("\(app.name) is using your mic").font(.headline)
                    Text(noiseCancellingOn
                         ? "It isn't using Voice Isolator Microphone, so background noise gets through."
                         : "Noise cancelling is off.")
                        .font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack {
                Button("Not now", action: dismiss)
                Spacer()
                Button("Turn on noise cancelling", action: turnOn).keyboardShortcut(.defaultAction)
            }
            Divider()
            HStack(spacing: 14) {
                Button("Always for \(app.name)", action: always)
                Button("Ignore \(app.name)", action: ignore)
            }
            .buttonStyle(.link).font(.caption)
        }
        .padding(14)
        .frame(width: 340)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
    }
}
