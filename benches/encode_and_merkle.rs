use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use raa_merkle_bench::pipeline::{
    build_permutations, encode_and_merkle_root_blake3, generate_messages_rowmajor,
};

fn bench_encode_and_merkle(c: &mut Criterion) {
    let mut group = c.benchmark_group("repeat4_perm_acc_perm_acc__f3x_deg32__merkle_blake3");

    // Increase/decrease these depending on your machine.
    let sizes: &[usize] = &[64, 128, 256, 512, 1024, 2048, 4096, 8192];

    for &m in sizes {
        let msgs = generate_messages_rowmajor(m, 123456);
        let perms = build_permutations(m, 424242);

        // Leaf hashing lower bound: (4m leaves) * (m polys/leaf) * 16 bytes/poly = 64*m^2 bytes.
        let leaf_bytes = 64u64.saturating_mul(m as u64).saturating_mul(m as u64);
        group.throughput(Throughput::Bytes(leaf_bytes));

        group.bench_with_input(BenchmarkId::from_parameter(m), &m, |b, &m| {
            b.iter(|| {
                let root = encode_and_merkle_root_blake3(&msgs, m, &perms);
                black_box(root);
            })
        });
    }

    group.finish();
}

criterion_group!(benches, bench_encode_and_merkle);
criterion_main!(benches);
