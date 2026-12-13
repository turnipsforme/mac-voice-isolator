//! Per-frame compute time for RE-USE configurations on this Mac:
//!   cargo run --release --example bench -- 48000:3 48000:6 24000:8
use reuse_engine::{Config, Denoiser};
use std::time::Instant;

fn main() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../App/Vendor/models/reuse.safetensors");
    for arg in std::env::args().skip(1) {
        let (rate, layers) = arg.split_once(':').expect("rate:layers");
        let (rate, layers): (u32, usize) = (rate.parse().unwrap(), layers.parse().unwrap());
        let mut d = Denoiser::with_config(model, Config { layers, sample_rate: rate, look_ahead: 0 }).unwrap();
        let workers = d.set_automatic_worker_threads(Default::default(), Default::default()).unwrap();
        let hop = d.frame();
        let input: Vec<f32> = (0..rate as usize * 3).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
        let mut out = Vec::new();
        let mut times: Vec<f64> = input
            .chunks_exact(hop)
            .map(|c| {
                let t = Instant::now();
                d.process_into(c, &mut out).unwrap();
                t.elapsed().as_secs_f64() * 1000.0
            })
            .skip(10)
            .collect();
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let p95 = times[times.len() * 95 / 100];
        println!("{rate}:{layers} workers={workers} p50={p50:.2}ms p95={p95:.2}ms (frame 20ms)");
    }
}
