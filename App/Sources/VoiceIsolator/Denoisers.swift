import AVFoundation
import CReuse
import CSherpaOnnx
import Foundation

/// NVIDIA Real-time RE-USE (Engine/hush-core): removes background noise.
/// Not thread-safe: create it on any thread, then use it on one thread.
final class ReuseDenoiser {
    private let handle: OpaquePointer
    let quality: Quality
    var sampleRate: Int { quality.preset.rate }
    /// Current worker count. Call on the thread that runs `process`.
    var workerThreads: Int { Int(reuse_worker_threads(handle)) }

    /// Picks its worker-thread count by timing a few frames, so it takes up to ~1 s.
    init?(model: URL, quality: Quality) {
        let p = quality.preset
        guard let h = reuse_create(model.path, UInt32(p.layers), UInt32(p.rate), 0) else { return nil }
        handle = h
        self.quality = quality
    }

    deinit { reuse_destroy(handle) }

    /// Input and output at `sampleRate`. Returns [] while the first frame fills, or on error.
    func process(_ samples: [Float]) -> [Float] {
        var n = 0
        let out = samples.withUnsafeBufferPointer { reuse_process(handle, $0.baseAddress, $0.count, &n) }
        guard let out, n > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: out, count: n))
    }

    func reset() { reuse_reset(handle) }
}

/// Thin Swift wrapper over sherpa-onnx's streaming speech denoiser, used for
/// VoxLock (16 kHz): keeps one enrolled voice and removes other voices.
/// Not thread-safe: create and use each instance on one thread.
final class StreamingDenoiser {
    private let handle: OpaquePointer
    let modelSampleRate: Int

    private init?(configure: (inout SherpaOnnxOnlineSpeechDenoiserConfig, inout [UnsafeMutablePointer<CChar>]) -> Void) {
        var config = SherpaOnnxOnlineSpeechDenoiserConfig()
        var owned: [UnsafeMutablePointer<CChar>] = []
        defer { owned.forEach { free($0) } }

        func dup(_ s: String) -> UnsafeMutablePointer<CChar> {
            let p = strdup(s)!
            owned.append(p)
            return p
        }
        config.model.num_threads = 1
        config.model.debug = 0
        config.model.provider = UnsafePointer(dup("cpu"))
        configure(&config, &owned)

        guard let h = SherpaOnnxCreateOnlineSpeechDenoiser(&config) else { return nil }
        handle = h
        modelSampleRate = Int(SherpaOnnxOnlineSpeechDenoiserGetSampleRate(h))
    }

    static func voiceIsolator(enrollModel: URL, chunkModel: URL, threads: Int) -> StreamingDenoiser? {
        StreamingDenoiser { config, owned in
            let e = strdup(enrollModel.path)!
            let c = strdup(chunkModel.path)!
            owned.append(contentsOf: [e, c])
            config.model.num_threads = Int32(max(1, threads))
            config.model.voxlock.enroll_model = UnsafePointer(e)
            config.model.voxlock.chunk_model = UnsafePointer(c)
        }
    }

    deinit {
        SherpaOnnxDestroyOnlineSpeechDenoiser(handle)
    }

    /// Feeds one chunk. Output is at `modelSampleRate` and may be shorter or
    /// longer than the input while the model's internal buffers settle.
    func process(_ samples: [Float], sampleRate: Int) -> [Float] {
        let result = samples.withUnsafeBufferPointer { buf in
            SherpaOnnxOnlineSpeechDenoiserRun(handle, buf.baseAddress, Int32(buf.count), Int32(sampleRate))
        }
        guard let result else { return [] }
        defer { SherpaOnnxDestroyDenoisedAudio(result) }
        let n = Int(result.pointee.n)
        guard n > 0, let p = result.pointee.samples else { return [] }
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    /// VoxLock only: the voice to keep. Needs at least 3 s of speech.
    @discardableResult
    func setVoiceSample(_ samples: [Float], sampleRate: Int) -> Bool {
        samples.withUnsafeBufferPointer { buf in
            SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(
                handle, buf.baseAddress, Int32(buf.count), Int32(sampleRate)) == 0
        }
    }

    func reset() {
        SherpaOnnxOnlineSpeechDenoiserReset(handle)
    }
}

/// Streaming mono sample-rate converter that keeps its filter state between
/// calls, so consecutive chunks join without clicks.
final class StreamResampler {
    let inputRate: Double
    let outputRate: Double
    private let converter: AVAudioConverter
    private let inFormat: AVAudioFormat
    private let outFormat: AVAudioFormat

    init?(from inputRate: Double, to outputRate: Double) {
        guard
            let inF = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inputRate, channels: 1, interleaved: false),
            let outF = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: outputRate, channels: 1, interleaved: false),
            let conv = AVAudioConverter(from: inF, to: outF)
        else { return nil }
        conv.sampleRateConverterQuality = AVAudioQuality.high.rawValue
        self.inputRate = inputRate
        self.outputRate = outputRate
        self.inFormat = inF
        self.outFormat = outF
        self.converter = conv
    }

    func process(_ samples: [Float]) -> [Float] {
        guard !samples.isEmpty,
              let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(samples.count))
        else { return [] }
        inBuf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { src in
            inBuf.floatChannelData![0].update(from: src.baseAddress!, count: samples.count)
        }

        let capacity = AVAudioFrameCount(Double(samples.count) * outputRate / inputRate) + 64
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return [] }

        var supplied = false
        var error: NSError?
        let status = converter.convert(to: outBuf, error: &error) { _, outStatus in
            if supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return inBuf
        }
        guard status != .error, outBuf.frameLength > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: outBuf.floatChannelData![0], count: Int(outBuf.frameLength)))
    }

    func reset() {
        converter.reset()
    }
}
