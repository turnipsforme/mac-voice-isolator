<p align="center">
  <img src="docs/icon.png" width="128" height="128" alt="Mac Voice Isolator icon">
</p>

<h1 align="center">Mac Voice Isolator</h1>

<p align="center">
  <a href="https://github.com/turnipsforme/mac-voice-isolator/actions/workflows/build.yml"><img src="https://github.com/turnipsforme/mac-voice-isolator/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="https://github.com/turnipsforme/mac-voice-isolator/releases/latest"><img src="https://img.shields.io/github/v/release/turnipsforme/mac-voice-isolator?label=download" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/macOS-13%2B%20%C2%B7%20Apple%20Silicon-black?logo=apple" alt="macOS 13+, Apple Silicon">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <a href="https://www.buymeacoffee.com/ilirhushi"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy me a coffee"></a>
</p>

<!-- Screenshot: save a capture of the menu bar panel as docs/screenshot.png, then uncomment:
<p align="center"><img src="docs/screenshot.png" width="360" alt="Mac Voice Isolator menu bar panel"></p>
-->

A local, offline Krisp-style voice filter for macOS (Apple Silicon). It adds a
virtual microphone called **Voice Isolator Microphone**. Pick it in Zoom, Google
Meet, Teams, Discord, OBS or any other app, and they hear only your voice:

- **Remove background noise**: keyboard, fans, traffic, dogs, music (NVIDIA Real-time RE-USE,
  run by the Rust engine from [Hush AI](https://github.com/alshell7/hush-ai)). Quality: Light
  (16 kHz), Balanced (24 kHz), Studio (48 kHz), or Auto, which picks the best your Mac can afford.
- **Only my voice**: mutes other people talking near you (VoxLock target-speaker isolation,
  trained on a 12 second sample of your voice).

Everything runs on your Mac. No account, no subscription. The only network request is an
optional check for a newer release on GitHub (Settings › Updates).

The real mic is only opened while a call app is recording from Voice Isolator Microphone. When
an app starts using a mic without noise cancelling, a small prompt offers to turn it on; you can
choose per app to always turn it on or to ignore that app.

## How it works

```
 your real mic ──► Mac Voice Isolator.app ──► Voice Isolator Microphone ──► Zoom / Meet / ...
                   (menu bar)               (virtual audio driver)
                   1. RE-USE: noise out
                   2. VoxLock: other voices out
```

| Part | What it is |
|---|---|
| `Driver/` | CoreAudio Audio Server Plug-In (C++, [libASPL](https://github.com/gavv/libASPL)). A loopback device: the app plays into its output side, call apps record from its input side. |
| `App/` | SwiftUI menu bar app. Two AUHAL units move audio through lock-free rings (`CAudioIO`, plain C so the realtime threads never touch Swift's allocator); a processing thread runs RE-USE (`Engine/`) and VoxLock (through the [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) C API with a statically linked ONNX Runtime). |
| `Engine/hush-core` | NVIDIA Real-time RE-USE (Mamba) in plain Rust, trimmed from Hush AI's `hush-core` (Apache-2.0). Matrix products run on Accelerate; each frame is spread over a small worker pool that grows when frames get slow. Linked as a static library. Only Rust source was taken from Hush AI. |
| Models | RE-USE `model.safetensors` (54 MB) for noise, VoxLock int8 (`enroll.onnx` + `chunk_int8.onnx`, 79 MB) for voice isolation. Bundled inside the app. |

The menu shows the delay each model adds and the total, measured on the live audio. With the
default 40 ms buffer it is roughly 80 to 120 ms.

## Install

**Download:** grab the latest zip from [Releases](https://github.com/turnipsforme/mac-voice-isolator/releases/latest),
unzip it, and run `./install.sh` in Terminal from that folder. It asks for your password once
to install the virtual microphone driver.

The app is free and open source but not notarized by Apple, so the script clears macOS's
download quarantine flag for it. If you prefer, build it yourself instead:

## Build from source

Requirements: macOS 13+, Apple Silicon, Xcode 15+ (or its Command Line Tools with Swift 5.9+), and Rust ([rustup.rs](https://rustup.rs)).
Per-app mic prompts need macOS 14+.

```bash
scripts/build.sh     # downloads dependencies once, builds driver + app into ./build
scripts/install.sh   # installs the driver (asks for your password) and the app
```

Then:

1. Click the menu bar icon. Allow microphone access when macOS asks.
2. Click **Train my voice...** and read the text for 12 seconds in a quiet room.
3. In your call app, choose **Voice Isolator Microphone** as the microphone.

To hear how you sound, click **Sound check** in the menu, talk, then press stop and play (30 s at
most). The clip uses your current settings, stays in memory only, and is deleted with the trash
button or when you close the menu.

To remove everything: `scripts/uninstall.sh`. To install, update or remove only the driver, use
**Settings › Driver** in the app.

## Settings

- **Microphone**: which real mic to clean up (default follows the system input, and never the virtual mic itself).
- **Quality**: Auto (default), Light, Balanced, Studio. Auto checks CPU use, the app's own load
  and the Mac's temperature once a second, only during calls. Under pressure it steps down to
  Light, then pauses "Only my voice"; after 20 calm seconds it steps back up.
- **Buffer**: 20 ms (snappiest, more CPU), 40 ms (default), 80 ms (lightest).
- **Apps**: hide the virtual mic while noise cancelling is off; per-app Ask / Always / Ignore.
- **Driver** and **Updates**.
- **Output gain**: boost or cut the cleaned signal.
- **Launch at login**.

The power switch at the top turns noise cancelling off and hides Voice Isolator Microphone from
every app's mic list; apps that used it fall back to another mic. With "Hide" turned off in
Settings, the virtual mic instead passes your real mic through unchanged.

## Limits

- macOS Mic Mode "Voice Isolation" stacks Apple's filter in front of this one and can cut your
  voice during noise. The menu warns when it is on; set Mic Mode to Standard.
- "Only my voice" works at 16 kHz (the VoxLock model's rate), which is the same as most call apps send. Noise removal alone keeps the band of the chosen quality.
- "Turn on noise cancelling" in the prompt makes Voice Isolator Microphone the system default mic. Apps set to a specific mic need it picked in their own settings.
- If you and someone else talk at exactly the same time, some of their voice can leak through.
- The driver and app are ad-hoc signed for your own Mac. To share the app with others you would need an Apple Developer ID and notarization.

## Releasing (maintainers)

Push a version tag and GitHub Actions builds and publishes the release zip:

```bash
git tag v1.0.0 && git push origin v1.0.0
```

## Contributing

Bug reports and pull requests are welcome. Please use the issue templates, and include
your macOS version, Mac model and microphone for audio problems.

## Support

Mac Voice Isolator is free and open source. If it saves you a Krisp subscription and you'd like
to say thanks, you can [buy me a coffee](https://www.buymeacoffee.com/ilirhushi).

## License

MIT, see [LICENSE](LICENSE). Third-party libraries and models (libASPL, sherpa-onnx,
ONNX Runtime, Hush AI's engine, VoxLock) are MIT or Apache-2.0; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**The NVIDIA RE-USE weights are not open source.** They are under the
[NVIDIA One-Way Noncommercial License](https://github.com/NVlabs/HMAR/blob/main/LICENSE):
non-commercial research and educational use only. `scripts/fetch-deps.sh` downloads them from
NVIDIA's Hugging Face page at build time; they are never committed to this repository. Builds
and release zips include them together with that license
([licenses/](licenses/NVIDIA-One-Way-Noncommercial-License.txt)), as it requires.
