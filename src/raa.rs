use crate::poly::Poly;
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use std::mem::MaybeUninit;

/// Repetition factor r.
pub const REPETITION: usize = 4;

#[inline(always)]
pub const fn code_len(m: usize) -> usize {
    REPETITION * m
}

/// Fixed random permutations for the RAA encoder.
///
/// We represent a permutation `p` in the *gather* form:
///   out[i] = in[p[i]]
///
/// This is convenient because both permutation steps in the user's definition are
/// "apply a permutation" operations.
#[derive(Clone, Debug)]
pub struct Permutations {
    /// First permutation over `[0, L)` where `L = 4*m`.
    pub p1: Vec<u32>,
    /// Second permutation over `[0, L)`.
    pub p2: Vec<u32>,
}

impl Permutations {
    /// Generate two random permutations of length `len`.
    ///
    /// The permutations are fixed for the whole benchmark run (setup-time randomness).
    #[inline]
    pub fn new(len: usize, seed: u64) -> Self {
        assert!(len <= (u32::MAX as usize));
        let mut rng = SmallRng::seed_from_u64(seed);

        let mut p1: Vec<u32> = (0..(len as u32)).collect();
        p1.shuffle(&mut rng);

        // Derive a second independent stream.
        let mut rng2 = SmallRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15u64);
        let mut p2: Vec<u32> = (0..(len as u32)).collect();
        p2.shuffle(&mut rng2);

        Self { p1, p2 }
    }
}

/// Encode a length-`m` message `v=(v_0,...,v_{m-1})` with the exact pipeline you specified:
///
/// 1) Repeat each entry 4 times to form a length-`L=4m` vector `v'`.
/// 2) Apply permutation `p1` to get `w[i] = v'[p1[i]]`.
/// 3) Accumulate: replace `w` by its prefix sums.
/// 4) Apply permutation `p2`.
/// 5) Accumulate again.
///
/// Output is written into a **column-major** buffer `out_cols` of shape `(L, m)`:
/// element (i, row) is stored at `out_cols[i*m + row]`.
///
/// To avoid materializing the repeated vector `v'`, step (2) uses the identity
/// `v'[t] = v[t/4]`.
///
/// # Safety
/// - `out_cols` must point to a valid allocation for at least `L*m` elements.
/// - `stage1` must have length at least `L`.
/// - Caller must ensure no two threads write the same `(i, row)`.
#[inline(always)]
pub unsafe fn encode_repeat4_perm_acc_perm_acc_row_to_colmajor(
    message_row: &[Poly],
    m: usize,
    row: usize,
    perms: &Permutations,
    stage1: &mut [Poly],
    out_cols: *mut MaybeUninit<Poly>,
) {
    debug_assert_eq!(message_row.len(), m);
    debug_assert!(row < m);

    let l = code_len(m);
    debug_assert_eq!(perms.p1.len(), l);
    debug_assert_eq!(perms.p2.len(), l);
    debug_assert!(stage1.len() >= l);
    debug_assert_eq!(l & 3, 0); // multiple of 4

    // Step 2 (combined with step 1): stage1[i] = v'[p1[i]] = v[p1[i]/4].
    // Use >>2 since REPETITION=4.
    let mut i = 0usize;
    while i < l {
        let a0 = (*perms.p1.get_unchecked(i) >> 2) as usize;
        let a1 = (*perms.p1.get_unchecked(i + 1) >> 2) as usize;
        let a2 = (*perms.p1.get_unchecked(i + 2) >> 2) as usize;
        let a3 = (*perms.p1.get_unchecked(i + 3) >> 2) as usize;

        *stage1.get_unchecked_mut(i) = *message_row.get_unchecked(a0);
        *stage1.get_unchecked_mut(i + 1) = *message_row.get_unchecked(a1);
        *stage1.get_unchecked_mut(i + 2) = *message_row.get_unchecked(a2);
        *stage1.get_unchecked_mut(i + 3) = *message_row.get_unchecked(a3);

        i += 4;
    }

    // Step 3: accumulate (prefix sums) in-place on stage1.
    let mut acc = Poly::zero();
    let mut i = 0usize;
    while i < l {
        acc = acc.add(*stage1.get_unchecked(i));
        *stage1.get_unchecked_mut(i) = acc;

        acc = acc.add(*stage1.get_unchecked(i + 1));
        *stage1.get_unchecked_mut(i + 1) = acc;

        acc = acc.add(*stage1.get_unchecked(i + 2));
        *stage1.get_unchecked_mut(i + 2) = acc;

        acc = acc.add(*stage1.get_unchecked(i + 3));
        *stage1.get_unchecked_mut(i + 3) = acc;

        i += 4;
    }

    // Step 4+5: apply p2 *as a gather*, and accumulate again.
    // We compute y[i] = stage1[p2[i]] on the fly and write prefix sums directly to output.
    let mut acc2 = Poly::zero();
    let mut i = 0usize;
    while i < l {
        let j0 = *perms.p2.get_unchecked(i) as usize;
        acc2 = acc2.add(*stage1.get_unchecked(j0));
        out_cols.add(i * m + row).write(MaybeUninit::new(acc2));

        let j1 = *perms.p2.get_unchecked(i + 1) as usize;
        acc2 = acc2.add(*stage1.get_unchecked(j1));
        out_cols.add((i + 1) * m + row).write(MaybeUninit::new(acc2));

        let j2 = *perms.p2.get_unchecked(i + 2) as usize;
        acc2 = acc2.add(*stage1.get_unchecked(j2));
        out_cols.add((i + 2) * m + row).write(MaybeUninit::new(acc2));

        let j3 = *perms.p2.get_unchecked(i + 3) as usize;
        acc2 = acc2.add(*stage1.get_unchecked(j3));
        out_cols.add((i + 3) * m + row).write(MaybeUninit::new(acc2));

        i += 4;
    }
}
