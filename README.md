# raa_merkle_bench

Benchmarking pipeline:

1. You have `m` vectors, each of length `m`, whose entries are polynomials over **F₃** of degree ≤ 32.
   The *input* polynomials have coefficients in `{0,1}`.
2. Each row is encoded with the **exact encoder you specified** (often called a turbo-like repeat/permute/accumulate construction) over **F₃[X]** with repetition factor `r=4`:

   1) Repeat each entry 4 times (conceptually length `L=4m`)
   2) Permute with a fixed random permutation `p1` (chosen once at setup time)
   3) Accumulate (prefix sum)
   4) Permute with a second fixed random permutation `p2` (chosen once at setup time)
   5) Accumulate again

3. We compute a **Merkle root** of the length `4m` vector whose `i`-th leaf is the vector
   `(u_{1,i}, …, u_{m,i})` (i.e., the columns of the encoded matrix), hashed with **BLAKE3**.

The implementation is optimized for throughput:
- Polynomials are stored in **two bit-planes** (`ones`, `twos`) so addition mod 3 is a handful of bitwise ops over 33 coefficients at once.
- Encoding runs in parallel over rows (Rayon). The per-row `accumulate` steps are inherently sequential, but rows are independent.
- The output is written in **column-major** order so each Merkle leaf is contiguous in memory.
- Leaf hashing is **zero-copy**: we hash the raw bytes of the column-major buffer via `bytemuck::cast_slice`.
- Merkle tree levels are computed in parallel.

> Note: peak memory is `~80*m^2` bytes (input `m^2` polys + output `4m*m` polys). For `m=1024` that's ~84 MiB; for `m=4096` that's ~1.3 GiB.

## Quick start

```bash
# Release build is strongly recommended
cargo build --release

# Run the end-to-end timed benchmark
cargo run --release --bin run -- --m 1024 --iters 5 --warmup 1

# Control threads (or use RAYON_NUM_THREADS)
cargo run --release --bin run -- --m 1024 --threads 16

# Fix permutation seeds (setup-time)
cargo run --release --bin run -- --m 1024 --seed 1 --perm-seed 2

# Criterion benchmark (produces an HTML report)
cargo bench
```

## What exactly is the encoder?

Given a message row `v[0..m)` (each entry is a polynomial in F₃[X]), define `L=4m`.
Let `p1, p2` be two fixed permutations over `[0, L)`.

- Repeat: `v'[t] = v[t/4]` for `t in [0, L)`
- Permute: `w[i] = v'[p1[i]]`
- Accumulate: `a[i] = a[i-1] + w[i]` (with `a[-1]=0`)
- Permute: `b[i] = a[p2[i]]`
- Accumulate: `u[i] = u[i-1] + b[i]` (with `u[-1]=0`)

The output codeword is `u[0..L)`.

Implementation detail: we fuse steps to avoid extra buffers:
- We never materialize `v'` (we use `v'[t] = v[t>>2]` since `r=4`).
- We compute the second permute+accumulate and write directly to the output column-major buffer.

## Files

- `src/poly.rs`: bit-plane polynomial representation and fast mod-3 addition
- `src/raa.rs`: permutation generation + encoder into a column-major buffer
- `src/pipeline.rs`: end-to-end encode → leaf hashes → Merkle root
- `src/merkle.rs`: parallel Merkle root (BLAKE3)
- `benches/encode_and_merkle.rs`: Criterion benchmark
