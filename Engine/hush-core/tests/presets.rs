//! Loads the real weights through the C API and runs each app preset on a noisy tone.
//! Prints per-frame compute time. Skipped when App/Vendor/models/reuse.safetensors is missing.
use reuse_engine::{Config, Denoiser};
use std::time::Instant;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../App/Vendor/models/reuse.safetensors");

#[test]
fn presets_run_in_real_time() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skipped: run scripts/fetch-deps.sh first");
        return;
    }
    // Light, Balanced, Studio: the same rates and layer counts as Hush AI.
    for (name, rate, layers) in [("light", 16000, 3), ("balanced", 24000, 4), ("studio", 48000, 3)] {
        let mut d = Denoiser::with_config(MODEL, Config { layers, sample_rate: rate, look_ahead: 0 }).unwrap();
        let threads = d
            .set_automatic_worker_threads(Default::default(), Default::default())
            .unwrap();
        let hop = d.frame();
        let mut seed = 1u32;
        let input: Vec<f32> = (0..rate as usize * 2)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.3 * (i as f32 * 0.05).sin() + ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1
            })
            .collect();
        let mut out = Vec::new();
        let start = Instant::now();
        for chunk in input.chunks(hop) {
            d.process_into(chunk, &mut out).unwrap();
        }
        let per_frame_ms = start.elapsed().as_secs_f64() * 1000.0 / (input.len() / hop) as f64;
        let latency_ms = d.latency() as f64 * 1000.0 / rate as f64;
        println!("{name}: {per_frame_ms:.2} ms compute per 20 ms frame, {latency_ms:.0} ms model delay, {threads} workers");
        assert_eq!(out.len(), input.len() - d.latency());
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(per_frame_ms < 20.0, "{name} is slower than real time");
    }
}

#[test]
fn c_api_round_trip() {
    if !std::path::Path::new(MODEL).exists() {
        return;
    }
    use reuse_engine::ffi::*;
    let path = std::ffi::CString::new(MODEL).unwrap();
    unsafe {
        assert!(reuse_create(std::ptr::null(), 3, 16000, 1).is_null());
        assert!(reuse_create(path.as_ptr(), 3, 12345, 1).is_null(), "bad rate must fail, not panic");
        let e = reuse_create(path.as_ptr(), 3, 16000, 1);
        assert!(!e.is_null());
        assert_eq!(reuse_latency(e), 320); // one 20 ms frame at 16 kHz
        let input = vec![0.01f32; 1600];
        let mut n = 0usize;
        let p = reuse_process(e, input.as_ptr(), input.len(), &mut n);
        assert!(!p.is_null());
        assert_eq!(n, 1600 - 320);
        reuse_destroy(e);
    }
}
