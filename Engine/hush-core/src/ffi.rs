//! C API for the Swift app. Every call catches panics, so a model bug never unwinds into Swift.

use crate::{Config, Denoiser, WorkerPlacement, WorkerScheduling};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub struct ReuseEngine {
    denoiser: Denoiser,
    out: Vec<f32>,
}

/// Loads `model.safetensors`. `threads` 0 picks the worker count automatically and adapts it
/// to load. Returns null on any error.
#[no_mangle]
pub unsafe extern "C" fn reuse_create(
    path: *const c_char,
    layers: u32,
    sample_rate: u32,
    threads: u32,
) -> *mut ReuseEngine {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    let built = catch_unwind(|| -> eyre::Result<ReuseEngine> {
        let config = Config { layers: layers as usize, sample_rate, look_ahead: 0 };
        let mut denoiser = Denoiser::with_config(path, config)?;
        if threads == 0 {
            denoiser.set_automatic_worker_threads(
                WorkerPlacement::Unrestricted,
                WorkerScheduling::OsDefault,
            )?;
        } else {
            denoiser.set_worker_threads(threads as usize)?;
        }
        denoiser.prepare()?;
        let out = Vec::with_capacity(sample_rate as usize);
        Ok(ReuseEngine { denoiser, out })
    });
    match built {
        Ok(Ok(engine)) => Box::into_raw(Box::new(engine)),
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn reuse_destroy(engine: *mut ReuseEngine) {
    if !engine.is_null() {
        let engine = Box::from_raw(engine);
        let _ = catch_unwind(AssertUnwindSafe(|| drop(engine)));
    }
}

/// Enhances `count` samples at the engine's rate. Returns a pointer to the finished output
/// samples (`*out_count` of them), valid until the next call; null on error.
#[no_mangle]
pub unsafe extern "C" fn reuse_process(
    engine: *mut ReuseEngine,
    input: *const f32,
    count: usize,
    out_count: *mut usize,
) -> *const f32 {
    *out_count = 0;
    let Some(engine) = engine.as_mut() else { return std::ptr::null() };
    if input.is_null() && count > 0 {
        return std::ptr::null();
    }
    let input = if count == 0 { &[][..] } else { std::slice::from_raw_parts(input, count) };
    engine.out.clear();
    let ok = catch_unwind(AssertUnwindSafe(|| engine.denoiser.process_into(input, &mut engine.out)));
    if !matches!(ok, Ok(Ok(()))) {
        let _ = catch_unwind(AssertUnwindSafe(|| engine.denoiser.reset()));
        return std::ptr::null();
    }
    *out_count = engine.out.len();
    engine.out.as_ptr()
}

/// Algorithmic delay in samples at the engine's rate.
#[no_mangle]
pub unsafe extern "C" fn reuse_latency(engine: *const ReuseEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.denoiser.latency() as u32)
}

#[no_mangle]
pub unsafe extern "C" fn reuse_worker_threads(engine: *const ReuseEngine) -> u32 {
    engine.as_ref().map_or(0, |e| e.denoiser.worker_threads() as u32)
}

#[no_mangle]
pub unsafe extern "C" fn reuse_reset(engine: *mut ReuseEngine) {
    if let Some(e) = engine.as_mut() {
        let _ = catch_unwind(AssertUnwindSafe(|| e.denoiser.reset()));
    }
}
