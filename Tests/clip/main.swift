// Self-check for the sound check's in-memory clip:
//   swiftc Tests/clip/main.swift App/Sources/VoiceIsolator/ClipTap.swift -o /tmp/clip && /tmp/clip
import AVFoundation

let tap = ClipTap()
let block = [Float](repeating: 0.5, count: ClipTap.warmUp)
tap.append(block, ready: true)
precondition(tap.count == 0, "nothing is kept before start")

tap.start()
tap.append(block, ready: false)
tap.append(block, ready: false)
tap.append(block, ready: true) // swallowed by the warm-up
precondition(tap.count == 0)
tap.append(block, ready: false) // latched: a later model swap leaves no hole
precondition(tap.count == ClipTap.warmUp)
tap.rearm() // a restarted pipeline waits for its models again
tap.append(block, ready: false)
precondition(tap.count == ClipTap.warmUp)

for _ in 0..<80 { tap.append(block, ready: true) }
precondition(tap.count == ClipTap.capacity, "capped at 30 s")

precondition(tap.finish().count == ClipTap.capacity)
tap.append(block, ready: true)
precondition(tap.count == 0 && tap.finish().isEmpty, "finish leaves nothing behind")

let player = try AVAudioPlayer(data: ClipTap.wav([Float](repeating: 2, count: ClipTap.rate)))
precondition(abs(player.duration - 1) < 0.001, "a one second clip decodes as one second")
print("clip ok")
