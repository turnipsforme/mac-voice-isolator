// Self-check for the Auto quality policy and the CPU sampler. Declares the one type
// SystemLoad.swift uses from Processor.swift, so it compiles alone:
//   swiftc Tests/auto_quality/main.swift App/Sources/VoiceIsolator/SystemLoad.swift -o /tmp/auto_quality && /tmp/auto_quality
import Foundation

enum Quality { case light, balanced, studio }

var a = AutoQuality()
precondition(a.quality == .studio && a.allowsVoice, "starts at the best level")

// Two busy seconds are not enough; the third steps down.
a.update(cpu: 0.95, aiLoad: 0.3, thermal: .nominal)
a.update(cpu: 0.95, aiLoad: 0.3, thermal: .nominal)
precondition(a.quality == .studio)
a.update(cpu: 0.95, aiLoad: 0.3, thermal: .nominal)
precondition(a.quality == .balanced)

// Sustained pressure walks down to Light, then pauses VoxLock, then stays there.
for _ in 0..<30 { a.update(cpu: 0.5, aiLoad: 0.95, thermal: .nominal) }
precondition(a.quality == .light && !a.allowsVoice)

// A busy blip resets the calm streak; 20 calm seconds step up one level.
for _ in 0..<19 { a.update(cpu: 0.2, aiLoad: 0.2, thermal: .nominal) }
a.update(cpu: 0.7, aiLoad: 0.2, thermal: .nominal)
for _ in 0..<19 { a.update(cpu: 0.2, aiLoad: 0.2, thermal: .nominal) }
precondition(!a.allowsVoice, "the blip restarted the calm count")
a.update(cpu: 0.2, aiLoad: 0.2, thermal: .nominal)
precondition(a.quality == .light && a.allowsVoice)

// A hot Mac counts as pressure even when the CPU is idle.
var hot = AutoQuality()
for _ in 0..<3 { hot.update(cpu: 0.1, aiLoad: 0.1, thermal: .serious) }
precondition(hot.quality == .balanced)

var cpu = CPUUsage()
precondition(cpu.sample() == nil, "first sample has no baseline")
usleep(200_000)
let use = cpu.sample()
precondition(use != nil && (0...1).contains(use!), "CPU use in 0...1")
print("auto quality ok (cpu \(Int(use! * 100))%)")
