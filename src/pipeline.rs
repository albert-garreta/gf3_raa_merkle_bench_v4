use crate::{merkle::merkle_root_blake3, poly::Poly, raa};
use rand::{rngs::SmallRng, RngCore, SeedableRng};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// Generate `m` vectors of length `m` (row-major), where each entry is a polynomial over F_3
/// with coefficients in {0,1} and degree <= 32.
///
/// Layout: row-major: entry (row, col) at `msgs[row*m + col]`.
pub fn generate_messages_rowmajor(m: usize, seed: u64) -> Vec<Poly> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let total = m.checked_mul(m).expect("m^2 overflow");
    let mut msgs = Vec::with_capacity(total);
    for _ in 0..total {
        let bits = rng.next_u64();
        msgs.push(Poly::from_binary_bits(bits));
    }
    msgs
}

/// Build the two fixed random permutations used by the encoder.
///
/// These are intended to be generated once at setup time and reused across all timed iterations.
#[inline]
pub fn build_permutations(m: usize, seed: u64) -> raa::Permutations {
    raa::Permutations::new(raa::code_len(m), seed)
}

/// Encode all rows and write the full `m x (4m)` encoded matrix in **column-major** order.
///
/// Output layout: position i (0..L), row j (0..m): `code_cols[i*m + j]`.
pub fn encode_all_to_colmajor(
    msgs_rowmajor: &[Poly],
    m: usize,
    perms: &raa::Permutations,
) -> Vec<Poly> {
    let l = raa::code_len(m);
    assert_eq!(perms.p1.len(), l);
    assert_eq!(perms.p2.len(), l);

    let total = l.checked_mul(m).expect("L*m overflow");

    let mut out_uninit: Vec<MaybeUninit<Poly>> = Vec::with_capacity(total);
    unsafe { out_uninit.set_len(total) };

    // Rayon requires the `for_each` closure to be `Sync`, which means every captured value
    // must be `Sync`. Raw mutable pointers (`*mut T`) are *not* `Sync`.
    //
    // Store the pointer value as a plain integer so the closure environment is `Sync`,
    // and cast it back inside the closure.
    let out_addr = out_uninit.as_mut_ptr() as usize;

    // Per-thread scratch buffer for stage1 (length L).
    (0..m).into_par_iter().for_each_init(
        || vec![Poly::zero(); l],
        |scratch_stage1, row| {
            let start = row * m;
            let end = start + m;
            let msg_row = &msgs_rowmajor[start..end];
            unsafe {
                let out_ptr = out_addr as *mut MaybeUninit<Poly>;
                raa::encode_repeat4_perm_acc_perm_acc_row_to_colmajor(
                    msg_row,
                    m,
                    row,
                    perms,
                    scratch_stage1,
                    out_ptr,
                );
            }
        },
    );

    // Safety: every entry is written exactly once by the encoding loop.
    let len = out_uninit.len();
    let cap = out_uninit.capacity();
    let ptr = out_uninit.as_mut_ptr() as *mut Poly;
    std::mem::forget(out_uninit);
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

/// Hash each column (leaf) as the concatenation of the `m` polynomials at that position.
///
/// Each leaf is hashed as BLAKE3( bytes(code_cols[i*m .. (i+1)*m]) ), where each Poly is 16 bytes.
pub fn leaf_hashes_blake3_from_code_cols(code_cols: &[Poly], m: usize) -> Vec<[u8; 32]> {
    assert!(m > 0);
    assert_eq!(code_cols.len() % m, 0);
    let l = code_cols.len() / m;

    let mut leaves = vec![[0u8; 32]; l];
    leaves
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            let start = i * m;
            let end = start + m;
            let slice = &code_cols[start..end];
            let bytes: &[u8] = bytemuck::cast_slice(slice);
            *out = *blake3::hash(bytes).as_bytes();
        });

    leaves
}

/// Full pipeline:
/// 1) Encode each of the m rows with the (repeat4 -> permute -> accumulate -> permute -> accumulate) encoder
/// 2) Hash columns as leaves
/// 3) Merkle-root the leaves
pub fn encode_and_merkle_root_blake3(
    msgs_rowmajor: &[Poly],
    m: usize,
    perms: &raa::Permutations,
) -> [u8; 32] {
    let code_cols = encode_all_to_colmajor(msgs_rowmajor, m, perms);
    let leaves = leaf_hashes_blake3_from_code_cols(&code_cols, m);
    merkle_root_blake3(&leaves)
}
