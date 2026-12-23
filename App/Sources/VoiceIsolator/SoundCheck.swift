import AVFoundation
import SwiftUI

/// Record a short clip with the current settings and play it back. The clip is never written
/// to disk, and is dropped on delete or when the menu panel closes.
@MainActor
final class SoundCheck: NSObject, ObservableObject, AVAudioPlayerDelegate {
    enum Phase { case idle, preparing, recording, ready }

    @Published private(set) var phase = Phase.idle
    @Published private(set) var seconds = 0
    @Published private(set) var isPlaying = false
    private(set) var player: AVAudioPlayer?
    private let tap: ClipTap
    /// Tells the controller to open or close the real mic.
    var micChanged: () -> Void = {}

    init(tap: ClipTap) {
        self.tap = tap
    }

    var isRecording: Bool { phase == .preparing || phase == .recording }

    var progress: Double {
        guard let player, player.duration > 0 else { return 0 }
        return player.currentTime / player.duration
    }

    func record() {
        discard()
        tap.start()
        phase = .preparing
        micChanged()
    }

    /// Called about 15 times a second while audio runs.
    func tick() {
        guard isRecording else { return }
        let n = tap.count
        if n > 0, phase == .preparing { phase = .recording }
        if seconds != n / ClipTap.rate { seconds = n / ClipTap.rate } // publish only changes
        if n >= ClipTap.capacity { stop() }
    }

    func stop() {
        guard isRecording else { return }
        let clip = tap.finish()
        // Under a fifth of a second is a mis-click, not a clip.
        player = clip.count > ClipTap.rate / 5 ? try? AVAudioPlayer(data: ClipTap.wav(clip)) : nil
        player?.delegate = self
        seconds = Int((player?.duration ?? 0).rounded())
        phase = player == nil ? .idle : .ready
        micChanged()
    }

    func togglePlay() {
        guard let player else { return }
        if player.isPlaying {
            player.pause()
        } else {
            player.play()
        }
        isPlaying = player.isPlaying
    }

    func discard() {
        guard phase != .idle else { return }
        let wasRecording = isRecording
        _ = tap.finish()
        player?.stop()
        player = nil
        isPlaying = false
        seconds = 0
        phase = .idle
        if wasRecording { micChanged() }
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in self.isPlaying = false }
    }
}

/// One fixed-height row in the menu panel: record button, then a small player.
struct SoundCheckRow: View {
    @EnvironmentObject var c: AppController
    @ObservedObject var check: SoundCheck

    private var time: String { String(format: "0:%02d", check.seconds) }

    var body: some View {
        HStack(spacing: 8) {
            switch check.phase {
            case .idle:
                Button { c.startSoundCheck() } label: { Label("Sound check", systemImage: "mic.circle") }
                    .disabled(!c.micAllowed)
                    .help("Record yourself with the current settings and play it back. Nothing is saved.")
                Text("Hear how you sound").font(.caption).foregroundStyle(.secondary)
                Spacer()
            case .preparing, .recording:
                Button { check.stop() } label: { Label("Stop", systemImage: "stop.circle.fill") }
                    .foregroundStyle(.red)
                Text(check.phase == .preparing ? "Getting ready..." : "Talk now \(time)")
                    .font(.caption).monospacedDigit()
                Spacer()
            case .ready:
                Button { check.togglePlay() } label: {
                    Image(systemName: check.isPlaying ? "pause.fill" : "play.fill").frame(width: 14)
                }
                .accessibilityLabel(check.isPlaying ? "Pause" : "Play")
                TimelineView(.animation(minimumInterval: 0.05, paused: !check.isPlaying)) { _ in
                    ProgressView(value: check.progress)
                }
                Text(time).font(.caption).monospacedDigit()
                Button { check.discard() } label: { Image(systemName: "trash") }
                    .accessibilityLabel("Delete recording")
                    .help("Delete the recording. It is also deleted when you close this panel.")
            }
        }
        .frame(height: 24)
    }
}
