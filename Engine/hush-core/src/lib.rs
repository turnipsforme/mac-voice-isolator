//! NVIDIA Real-time RE-USE (Mamba) speech enhancement in plain Rust, from Hush AI's hush-core.
//! The model runs on the CPU: matrix products go through Accelerate (Apple's AMX units) and
//! each frame's work is spread over a small Rayon worker pool.

pub mod audio;
pub mod audio_thread;
mod denoiser;
pub mod ffi;
mod layers;
mod ops;
mod packed;
mod realtime;
mod weights;
mod workers;

pub use denoiser::{Config, Denoiser};
pub use realtime::Streaming;
pub use workers::{WorkerPlacement, WorkerScheduling, WorkerSchedulingGuard};
