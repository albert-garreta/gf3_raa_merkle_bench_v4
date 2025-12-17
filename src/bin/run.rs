use clap::Parser;
use raa_merkle_bench::pipeline::{
    build_permutations, encode_and_merkle_root_blake3, generate_messages_rowmajor,
};
use std::time::{Duration, Instant};

#[derive(Parser, Debug)]
#[command(name = "raa_merkle_bench")]
#[command(
    about = "Benchmark: repeat4-permute-accumulate-permute-accumulate over F3[X] (deg<=32) + Merkle root (BLAKE3)",
    long_about = None
)]
struct Args {
    /// Matrix dimension m: you have m vectors of length m.
    #[arg(long)]
    m: usize,

    /// RNG seed for generating coefficients in {0,1}.
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Seed for generating the two fixed permutations (setup-time).
    #[arg(long, default_value_t = 2)]
    perm_seed: u64,

    /// Number of warmup runs (not timed).
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Number of timed iterations.
    #[arg(long, default_value_t = 5)]
    iters: usize,

    /// Force a specific Rayon thread count (otherwise Rayon default / env var).
    #[arg(long)]
    threads: Option<usize>,
}

fn fmt_duration(d: Duration) -> String {
    let ns = d.as_nanos() as f64;
    if ns < 1e3 {
        format!("{ns:.0} ns")
    } else if ns < 1e6 {
        format!("{:.3} µs", ns / 1e3)
    } else if ns < 1e9 {
        format!("{:.3} ms", ns / 1e6)
    } else {
        format!("{:.3} s", ns / 1e9)
    }
}

fn main() {
    let args = Args::parse();

    if let Some(t) = args.threads {
        // Best-effort: ignore error if the global pool was already initialized.
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let m = args.m;
    if m == 0 {
        eprintln!("m must be > 0");
        std::process::exit(2);
    }

    println!("Generating input: m={m}, seed={}...", args.seed);
    let msgs = generate_messages_rowmajor(m, args.seed);
    println!("Input generated: {} polynomials", msgs.len());

    println!("Generating permutations (setup-time): perm_seed={}...", args.perm_seed);
    let perms = build_permutations(m, args.perm_seed);
    println!("Permutations generated: L = {}", perms.p1.len());

    for i in 0..args.warmup {
        let root = encode_and_merkle_root_blake3(&msgs, m, &perms);
        println!("Warmup {}/{} root = {}", i + 1, args.warmup, hex::encode(root));
    }

    let mut times = Vec::with_capacity(args.iters);
    let mut last_root = [0u8; 32];

    for i in 0..args.iters {
        let start = Instant::now();
        last_root = encode_and_merkle_root_blake3(&msgs, m, &perms);
        let elapsed = start.elapsed();
        times.push(elapsed);
        println!("Iter {}/{}: {}", i + 1, args.iters, fmt_duration(elapsed));
    }

    times.sort();
    let min = times.first().copied().unwrap();
    let max = times.last().copied().unwrap();
    let sum: Duration = times.iter().copied().fold(Duration::ZERO, |a, b| a + b);
    let avg = sum / (times.len() as u32);

    // Approximate bytes hashed at leaf level: (4m leaves) * (m polys/leaf) * 16 bytes/poly.
    let leaf_bytes = 4u128
        .saturating_mul(m as u128)
        .saturating_mul(m as u128)
        .saturating_mul(16);
    let avg_s = avg.as_secs_f64();
    let gib = leaf_bytes as f64 / (1024.0_f64 * 1024.0 * 1024.0);
    let gib_s = if avg_s > 0.0 { gib / avg_s } else { 0.0 };

    println!();
    println!("Root (last iter): {}", hex::encode(last_root));
    println!("min: {}", fmt_duration(min));
    println!("avg: {}", fmt_duration(avg));
    println!("max: {}", fmt_duration(max));
    println!("~leaf hashing throughput: {gib_s:.3} GiB/s (lower bound; excludes upper tree)");
}
