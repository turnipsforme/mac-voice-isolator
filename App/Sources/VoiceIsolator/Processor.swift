import CAudioIO
import Foundation

/// RE-USE quality presets (sample rate, Mamba layers), the same as Hush AI's.
enum Quality: String, CaseIterable, Identifiable {
    case light, balanced, studio
    var id: String { rawValue }
    var preset: (rate: Int, layers: Int) {
        switch self {
        case .light: return (16000, 3)
        case .balanced: return (24000, 4)
        case .studio: return (48000, 3)
        }
    }
    var title: String { rawValue.capitalized }
}

/// What the processing thread should do. Copied under a lock by the thread.
struct ProcessingOptions: Equatable {
    var enabled = true          // false = plain pass-through
    var removeNoise = true      // RE-USE
    var quality = Quality.balanced  // AppController resolves "Auto" before it gets here
    var onlyMyVoice = false     // VoxLock, needs a voice sample
    var chunkMs = 40
    var outputGainDB: Float = 0
}

/// Model files shipped inside the app bundle.
struct ModelFiles {
    let reuse: URL
    let voxEnroll: URL
    let voxChunk: URL

    static func inBundle() -> ModelFiles? {
        guard let base = Bundle.main.resourceURL?.appendingPathComponent("Models") else { return nil }
        let files = ModelFiles(
            reuse: base.appendingPathComponent("reuse.safetensors"),
            voxEnroll: base.appendingPathComponent("voxlock/enroll.onnx"),
            voxChunk: base.appendingPathComponent("voxlock/chunk_int8.onnx"))
        let fm = FileManager.default
        guard fm.fileExists(atPath: files.reuse.path),
              fm.fileExists(atPath: files.voxEnroll.path),
              fm.fileExists(atPath: files.voxChunk.path)
        else { return nil }
        return files
    }
}

/// Delay one model adds: audio buffered inside it plus its compute time.
struct StageMeter {
    private var backlog = 0.0   // seconds in minus seconds out
    private var compute = 0.0   // EMA, seconds per block

    mutating func add(inSeconds: Double, outSeconds: Double, computeSeconds: Double) {
        backlog += inSeconds - outSeconds
        compute = compute == 0 ? computeSeconds : compute * 0.9 + computeSeconds * 0.1
    }

    var ms: Double { (max(0, backlog) + compute) * 1000 }

    mutating func reset() { self = StageMeter() }
}

/// Runs the AI models between the two realtime callbacks, as a two-thread pipeline so the
/// models work on different chunks at the same time:
///   noise thread: mic ring (device rate) -> 48 kHz -> [RE-USE at its preset rate] -> 48 kHz -> mid ring
///   voice thread: mid ring -> [16 kHz -> VoxLock -> 48 kHz] -> gain -> out ring
/// The voice thread is the only writer of the out ring, whether VoxLock is on or not.
final class Processor {
    static let rate = 48000

    /// Half the performance cores, 2 to 4: 4 on an M4 Pro, 2 on a base M1. On an M4 Pro,
    /// VoxLock takes 44 ms per 40 ms chunk with 1 thread, 26 ms with 2, 18 ms with 4.
    static let voiceThreads: Int = {
        var cores: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nil, 0) == 0 else { return 2 }
        return min(4, max(2, Int(cores) / 2))
    }()

    struct Stats {
        var load: Double = 0         // processing time / audio time of the slower thread
        var modelError: String?
        var noiseMs: Double?         // RE-USE delay, nil when off
        var voiceMs: Double?         // VoxLock delay, nil when off
        var totalMs: Double = 0      // chunking + models + output buffer (not device buffers)
        var quality: Quality?        // RE-USE preset running now
        var workers = 0              // RE-USE worker threads
    }

    private let io: UnsafeMutablePointer<vi_io>
    private let inputRate: Double
    private let models: ModelFiles?
    private let clip: ClipTap

    private let lock = NSLock()
    private var options = ProcessingOptions()
    private var optionsVersion = 0
    private var voiceSample: [Float]?    // 48 kHz
    private var voiceSampleVersion = 0
    private var running = false
    private var threads: [Thread] = []
    private let done = DispatchSemaphore(value: 0)
    /// Noise thread -> voice thread, 48 kHz.
    private let midRing = vi_ring_create(65536)!
    private let midWake = DispatchSemaphore(value: 0)
    private var noiseLoad = 0.0
    private var voiceLoad = 0.0
    /// RE-USE models finished loading on a background queue (nil model = failed). Keyed by
    /// preset, so a slow stale load never replaces the one the user picked last.
    private var loaded: [Quality: ReuseDenoiser?] = [:]

    private var stats = Stats()

    // Enrollment capture.
    private var captureTarget = 0
    private var captureBuffer: [Float] = []
    private var captureCompletion: (([Float]) -> Void)?
    private var captureProgress: ((Double) -> Void)?

    init(io: UnsafeMutablePointer<vi_io>, inputRate: Double, models: ModelFiles?, clip: ClipTap) {
        self.io = io
        self.inputRate = inputRate
        self.models = models
        self.clip = clip
    }

    deinit {
        vi_ring_destroy(midRing)
    }

    func update(options newValue: ProcessingOptions) {
        lock.lock()
        if newValue != options {
            options = newValue
            optionsVersion += 1
        }
        lock.unlock()
    }

    func update(voiceSample: [Float]?) {
        lock.lock()
        self.voiceSample = voiceSample
        voiceSampleVersion += 1
        lock.unlock()
    }

    func currentStats() -> Stats {
        lock.lock()
        defer { lock.unlock() }
        return stats
    }

    /// Records `seconds` of the (noise-reduced) mic signal for voice enrollment.
    func capture(seconds: Double, progress: @escaping (Double) -> Void, completion: @escaping ([Float]) -> Void) {
        lock.lock()
        captureTarget = Int(seconds * Double(Self.rate))
        captureBuffer = []
        captureBuffer.reserveCapacity(captureTarget)
        captureProgress = progress
        captureCompletion = completion
        lock.unlock()
    }

    func cancelCapture() {
        lock.lock()
        captureTarget = 0
        captureBuffer = []
        captureCompletion = nil
        captureProgress = nil
        lock.unlock()
    }

    func start() {
        lock.lock()
        running = true
        lock.unlock()
        for (name, body) in [("Noise", run), ("Voice", runVoice)] as [(String, () -> Void)] {
            let t = Thread {
                body()
                self.done.signal()
            }
            t.name = "VoiceIsolator.\(name)"
            t.qualityOfService = .userInteractive
            t.stackSize = 4 << 20
            threads.append(t)
            t.start()
        }
    }

    /// Stops both threads and waits for them. Call before releasing the processor.
    func stop() {
        lock.lock()
        let wasRunning = running
        running = false
        lock.unlock()
        if wasRunning {
            threads.forEach { _ in done.wait() }
        }
        threads = []
    }

    // MARK: - Processing thread

    /// Noise thread.
    private func run() {
        let inResampler: StreamResampler? =
            inputRate == Double(Self.rate) ? nil : StreamResampler(from: inputRate, to: Double(Self.rate))
        // Keyed by from * 100_000 + to; each one is a separate stream with its own state.
        var resamplers: [Int: StreamResampler] = [:]
        func resample(_ x: [Float], _ from: Int, _ to: Int) -> [Float] {
            let key = from * 100_000 + to
            if resamplers[key] == nil { resamplers[key] = StreamResampler(from: Double(from), to: Double(to)) }
            return resamplers[key]?.process(x) ?? []
        }
        var captureUpsampler: StreamResampler?

        var noise: ReuseDenoiser?
        var loadingQuality: Quality?
        var noiseMeter = StageMeter()

        var opts = ProcessingOptions()
        var seenOptions = -1

        let readCapacity = 16384
        var readBuffer = [Float](repeating: 0, count: readCapacity)
        var pending: [Float] = []
        pending.reserveCapacity(Self.rate)
        var loadEMA = 0.0

        func resetStreams() {
            resamplers.values.forEach { $0.reset() }
            captureUpsampler?.reset()
            noise?.reset()
            noiseMeter.reset()
        }

        while true {
            lock.lock()
            let keepGoing = running
            let o = options
            let ov = optionsVersion
            let justLoaded = loadingQuality.flatMap { loaded.removeValue(forKey: $0) }
            if justLoaded != nil { loaded.removeAll() }
            let capturing = captureTarget > 0
            lock.unlock()
            if !keepGoing { break }

            // A new RE-USE preset is ready: swap it in between blocks, no gap in the audio.
            if let justLoaded {
                loadingQuality = nil
                if let m = justLoaded, m.quality == opts.quality {
                    noise = m
                    resetStreams()
                }
                lock.lock()
                stats.modelError = justLoaded == nil ? "Noise model could not be loaded." : nil
                stats.quality = noise?.quality
                stats.workers = noise?.workerThreads ?? 0
                lock.unlock()
            }

            // Apply option changes.
            if ov != seenOptions {
                if o.chunkMs != opts.chunkMs || seenOptions == -1 {
                    applyPacing(chunkMs: o.chunkMs)
                }
                var error: String?
                // Back to the running preset: drop the load in flight.
                if noise?.quality == o.quality { loadingQuality = nil }
                // Load a different preset in the background; the old one keeps running meanwhile.
                if o.enabled, o.removeNoise, noise?.quality != o.quality, loadingQuality != o.quality {
                    if let m = models {
                        loadingQuality = o.quality
                        let q = o.quality
                        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                            let model = ReuseDenoiser(model: m.reuse, quality: q)
                            guard let self else { return }
                            self.lock.lock()
                            self.loaded[q] = .some(model)
                            self.lock.unlock()
                        }
                    } else {
                        error = "Noise model could not be loaded."
                    }
                }
                if o.removeNoise != opts.removeNoise {
                    resetStreams()
                }
                opts = o
                seenOptions = ov
                if let error {
                    lock.lock()
                    stats.modelError = error
                    lock.unlock()
                }
            }

            _ = vi_io_wait(io, 20)

            let n = vi_ring_read(io.pointee.in_ring, &readBuffer, readCapacity)
            if n == 0 { continue }

            let raw = Array(readBuffer[0..<n])
            if let inResampler {
                pending.append(contentsOf: inResampler.process(raw))
            } else {
                pending.append(contentsOf: raw)
            }

            let chunk = opts.chunkMs * Self.rate / 1000
            let useNoise = opts.enabled && opts.removeNoise && noise != nil
            while pending.count >= chunk {
                let block = Array(pending[0..<chunk])
                pending.removeFirst(chunk)

                let started = DispatchTime.now().uptimeNanoseconds
                var out = block
                var rate = Self.rate

                if opts.enabled {
                    if useNoise, let noise {
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        let input = noise.sampleRate == rate ? out : resample(out, rate, noise.sampleRate)
                        out = noise.process(input)
                        rate = noise.sampleRate
                        noiseMeter.add(inSeconds: Double(block.count) / Double(Self.rate),
                                       outSeconds: Double(out.count) / Double(rate),
                                       computeSeconds: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)
                    }
                    if capturing {
                        if rate == Self.rate {
                            feedCapture(out)
                        } else {
                            if captureUpsampler?.inputRate != Double(rate) {
                                captureUpsampler = StreamResampler(from: Double(rate), to: Double(Self.rate))
                            }
                            feedCapture(captureUpsampler?.process(out) ?? [])
                        }
                    }
                    if rate != Self.rate, !out.isEmpty {
                        out = resample(out, rate, Self.rate)
                    }
                } else if capturing {
                    feedCapture(out)
                }

                if !out.isEmpty {
                    _ = out.withUnsafeBufferPointer { vi_ring_write(midRing, $0.baseAddress, $0.count) }
                    midWake.signal()
                }

                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
                let load = elapsed / (Double(chunk) / Double(Self.rate))
                loadEMA = loadEMA * 0.9 + load * 0.1
            }

            let noiseMs = useNoise ? noiseMeter.ms : nil
            let workers = noise?.workerThreads ?? 0 // automatic mode adds and drops workers
            lock.lock()
            stats.workers = workers
            noiseLoad = loadEMA
            stats.load = max(noiseLoad, voiceLoad)
            stats.noiseMs = noiseMs
            lock.unlock()
        }
        midWake.signal() // let the voice thread see `running` is false
    }

    /// Voice thread: VoxLock when on, then gain, into the out ring.
    private func runVoice() {
        var down: StreamResampler?   // 48 -> 16 kHz
        var up: StreamResampler?     // 16 -> 48 kHz
        var voice: StreamingDenoiser?
        var voiceReady = false
        var meter = StageMeter()
        var opts = ProcessingOptions()
        var seenOptions = -1
        var seenVoice = -1
        var loadEMA = 0.0
        let capacity = 16384
        var buffer = [Float](repeating: 0, count: capacity)

        while true {
            lock.lock()
            let keepGoing = running
            let o = options
            let ov = optionsVersion
            let vs = voiceSample
            let vv = voiceSampleVersion
            lock.unlock()
            if !keepGoing { break }

            if ov != seenOptions || vv != seenVoice {
                if o.enabled, o.onlyMyVoice, voice == nil {
                    if let m = models,
                       let d = StreamingDenoiser.voiceIsolator(
                           enrollModel: m.voxEnroll, chunkModel: m.voxChunk, threads: Self.voiceThreads) {
                        voice = d
                        down = StreamResampler(from: Double(Self.rate), to: Double(d.modelSampleRate))
                        up = StreamResampler(from: Double(d.modelSampleRate), to: Double(Self.rate))
                        seenVoice = -1 // force sample upload below
                    } else {
                        lock.lock()
                        stats.modelError = "Voice model could not be loaded."
                        lock.unlock()
                    }
                }
                if vv != seenVoice || o.onlyMyVoice != opts.onlyMyVoice, let v = voice {
                    if vv != seenVoice {
                        voiceReady = vs.map { v.setVoiceSample($0, sampleRate: Self.rate) } ?? false
                    }
                    v.reset()
                    down?.reset()
                    up?.reset()
                    meter.reset()
                }
                opts = o
                seenOptions = ov
                seenVoice = vv
            }

            _ = midWake.wait(timeout: .now() + .milliseconds(20))
            let n = vi_ring_read(midRing, &buffer, capacity)
            if n == 0 { continue }

            let started = DispatchTime.now().uptimeNanoseconds
            var out = Array(buffer[0..<n])
            let useVoice = opts.enabled && opts.onlyMyVoice && voiceReady
            if useVoice, let voice, let down, let up {
                let small = down.process(out)
                let isolated = small.isEmpty ? [] : voice.process(small, sampleRate: voice.modelSampleRate)
                out = isolated.isEmpty ? [] : up.process(isolated)
                meter.add(inSeconds: Double(n) / Double(Self.rate), outSeconds: Double(out.count) / Double(Self.rate),
                          computeSeconds: Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9)
            }
            if opts.enabled, opts.outputGainDB != 0 {
                let g = powf(10, opts.outputGainDB / 20)
                for i in out.indices { out[i] = max(-1, min(1, out[i] * g)) }
            }
            if !out.isEmpty {
                _ = out.withUnsafeBufferPointer { vi_ring_write(io.pointee.out_ring, $0.baseAddress, $0.count) }
            }

            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
            loadEMA = loadEMA * 0.9 + elapsed / (Double(n) / Double(Self.rate)) * 0.1
            let voiceMs = useVoice ? meter.ms : nil
            let queuedMs = Double(vi_ring_available(midRing) + vi_ring_available(io.pointee.out_ring))
                * 1000 / Double(Self.rate)
            lock.lock()
            voiceLoad = loadEMA
            stats.load = max(noiseLoad, voiceLoad)
            stats.voiceMs = voiceMs
            stats.totalMs = Double(opts.chunkMs) + (stats.noiseMs ?? 0) + (voiceMs ?? 0) + queuedMs
            let ready = !opts.enabled || stats.modelError != nil
                || (!opts.removeNoise || stats.quality == opts.quality) && (!opts.onlyMyVoice || voiceReady)
            lock.unlock()
            clip.append(out, ready: ready)
        }
    }

    private func applyPacing(chunkMs: Int) {
        let chunk = UInt32(chunkMs * Self.rate / 1000)
        let tenMs = UInt32(Self.rate / 100)
        io.pointee.prime_samples = chunk + tenMs
        io.pointee.target_samples = chunk * 2 + tenMs
        io.pointee.max_samples = chunk * 2 + tenMs * 12
    }

    private func feedCapture(_ samples: [Float]) {
        lock.lock()
        guard captureTarget > 0, !samples.isEmpty else {
            lock.unlock()
            return
        }
        let need = captureTarget - captureBuffer.count
        captureBuffer.append(contentsOf: samples.prefix(need))
        let progress = Double(captureBuffer.count) / Double(captureTarget)
        let progressHandler = captureProgress
        var finished: ([Float], ([Float]) -> Void)?
        if captureBuffer.count >= captureTarget, let completion = captureCompletion {
            finished = (captureBuffer, completion)
            captureTarget = 0
            captureBuffer = []
            captureCompletion = nil
            captureProgress = nil
        }
        lock.unlock()

        DispatchQueue.main.async {
            progressHandler?(min(1, progress))
            if let finished {
                finished.1(finished.0)
            }
        }
    }
}
