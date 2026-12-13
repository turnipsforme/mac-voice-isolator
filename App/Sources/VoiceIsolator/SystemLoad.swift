import Darwin
import Foundation

/// Whole-system CPU use, from the kernel's tick counters: one cheap call per sample.
/// The GPU is not sampled: no model in this app runs on it.
struct CPUUsage {
    private let host = mach_host_self()
    private var last: host_cpu_load_info?

    /// Share of all cores busy since the previous call (0...1), nil on the first call.
    mutating func sample() -> Double? {
        var info = host_cpu_load_info()
        var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics(host, HOST_CPU_LOAD_INFO, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        defer { last = info }
        guard let last else { return nil }
        let now = info.cpu_ticks, then = last.cpu_ticks // user, system, idle, nice
        let busy = Double(now.0 &- then.0) + Double(now.1 &- then.1) + Double(now.3 &- then.3)
        let total = busy + Double(now.2 &- then.2)
        return total > 0 ? busy / total : nil
    }
}

/// The "Auto" quality: the best level the Mac can afford right now. Levels, best first:
/// Studio, Balanced, Light, then Light with "Only my voice" paused.
struct AutoQuality {
    static let levels: [(quality: Quality, voice: Bool)] =
        [(.studio, true), (.balanced, true), (.light, true), (.light, false)]

    private(set) var level = 0
    private var busy = 0
    private var calm = 0

    var quality: Quality { Self.levels[level].quality }
    var allowsVoice: Bool { Self.levels[level].voice }

    /// Call once a second. `cpu`: whole-system use (0...1). `aiLoad`: the app's processing
    /// time over audio time (above 1 the audio breaks up). Steps down after 3 s under
    /// pressure, back up after 20 calm seconds, so it never flaps.
    mutating func update(cpu: Double, aiLoad: Double, thermal: ProcessInfo.ThermalState) {
        let pressured = cpu > 0.85 || aiLoad > 0.8 || thermal.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        let relaxed = cpu < 0.6 && aiLoad < 0.5 && thermal.rawValue <= ProcessInfo.ThermalState.fair.rawValue
        busy = pressured ? busy + 1 : 0
        calm = relaxed ? calm + 1 : 0
        if busy >= 3, level < Self.levels.count - 1 {
            level += 1
            busy = 0
            calm = 0
        } else if calm >= 20, level > 0 {
            level -= 1
            calm = 0
        }
    }
}
