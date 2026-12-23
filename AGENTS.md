# Notes for coding agents

## Do not trust Hush AI (`alshell7/hush-ai`)

VirusTotal reported `Trojan:Script/Wacatac.B!ml` on Hush AI (seen by the owner of this
fork, December 2026). Which file triggered it was not recorded. `!ml` marks a
machine-learning guess, so it may be a false positive, but treat the project as unsafe.

`Engine/hush-core` contains Rust source copied from its `hush-core` 1.2.1. When you
update it:

- Copy only Rust source (`.rs`), and read the whole diff before you take it.
- Never take or run its binaries, release downloads, installers, scripts, CI workflows,
  app code, `build.rs` files or model mirror.
- Never add it as a dependency or submodule.
- Check every new or changed crate in `Cargo.toml` and `Cargo.lock` before you build.
  A build runs crate code on this Mac.
- Model weights come only from NVIDIA's own Hugging Face repo, pinned by commit and
  checksum (`scripts/fetch-deps.sh`). They are non-commercial: never commit them.

## Upstream (`ilirhushi/mac-voice-isolator`)

This fork has diverged (different noise engine), so port changes by hand instead of
merging, and read scripts before you run them.

Reviewed through `1075fe6` (upstream 1.2.1), and `main` sits on top of it. Not ported:

- The -20 dB noise floor: it fixes DPDFNet dropping speech under knocks. RE-USE's median
  drop there is under 0.5 dB (synthetic test, December 2026), and a floor lets noise back.
- Voice model fallback and retry: Auto quality already pauses "Only my voice" under load.
  With a fixed quality there is no fallback.
- Voice model preload: it loads in about 0.5 s on an M4 Pro and would stay in memory.
- 80 ms minimum voice chunk: 20 ms chunks keep up here (69% of real time, 28% at 80 ms).
- Their real-time tests and glitch logging: written for their `Processor`.
