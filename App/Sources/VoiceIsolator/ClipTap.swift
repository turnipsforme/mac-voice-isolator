import Foundation

/// The sound check's recording: processed 48 kHz audio, held in memory only.
/// Filled by the voice thread, emptied by the main thread.
final class ClipTap {
    static let rate = 48000
    static let capacity = 30 * rate
    /// Dropped once the models are ready, while audio queued before them drains.
    static let warmUp = rate / 2

    private let lock = NSLock()
    private var samples: [Float] = []
    private var recording = false
    private var skip = 0

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return samples.count
    }

    func start() {
        lock.lock()
        defer { lock.unlock() }
        samples = []
        samples.reserveCapacity(Self.capacity)
        skip = Self.warmUp
        recording = true
    }

    /// The audio pipeline restarted: wait for its models again.
    func rearm() {
        lock.lock()
        skip = Self.warmUp
        lock.unlock()
    }

    /// `ready`: the chosen processing is running. Audio from before that is not kept.
    func append(_ x: [Float], ready: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard recording, ready || skip == 0 else { return }
        let drop = min(skip, x.count)
        skip -= drop
        samples.append(contentsOf: x.dropFirst(drop).prefix(Self.capacity - samples.count))
    }

    /// Stops recording and hands over the audio, keeping no copy.
    func finish() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let clip = samples
        samples = []
        recording = false
        return clip
    }

    /// 16-bit mono WAV in memory, for AVAudioPlayer.
    static func wav(_ samples: [Float]) -> Data {
        var data = Data(capacity: 44 + samples.count * 2)
        func text(_ s: String) { data.append(contentsOf: Array(s.utf8)) }
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        text("RIFF"); put(UInt32(36 + samples.count * 2)); text("WAVE")
        text("fmt "); put(UInt32(16)); put(UInt16(1)); put(UInt16(1))
        put(UInt32(rate)); put(UInt32(rate * 2)); put(UInt16(2)); put(UInt16(16))
        text("data"); put(UInt32(samples.count * 2))
        for s in samples { put(Int16(max(-1, min(1, s)) * 32767)) }
        return data
    }
}
