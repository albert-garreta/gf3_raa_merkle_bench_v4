use rayon::prelude::*;

/// Compute a binary Merkle root from leaf hashes using BLAKE3 as the compression.
///
/// Parent = BLAKE3(left || right), where left/right are 32-byte child hashes.
/// If a level has an odd number of nodes, the last node is duplicated.
pub fn merkle_root_blake3(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        return *blake3::hash(&[]).as_bytes();
    }

    let mut level: Vec<[u8; 32]> = leaves.to_vec();

    while level.len() > 1 {
        let n = level.len();
        let parent_len = (n + 1) / 2;
        let mut next = vec![[0u8; 32]; parent_len];

        next.par_iter_mut().enumerate().for_each(|(i, out)| {
            let left = &level[2 * i];
            let right = if 2 * i + 1 < n {
                &level[2 * i + 1]
            } else {
                left
            };
            let mut buf = [0u8; 64];
            buf[..32].copy_from_slice(left);
            buf[32..].copy_from_slice(right);
            *out = *blake3::hash(&buf).as_bytes();
        });

        level = next;
    }

    level[0]
}
