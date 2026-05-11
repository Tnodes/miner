//! CPU-side construction of the serialised GPU BLAKE2b base state.
//!
//! Both CUDA and OpenCL backends upload the same 208-byte blob to the GPU.
//! This module builds that blob once, matching the `GpuBlake2bState` struct
//! layout expected by the kernels.

use blake2b_simd::Params as Blake2bParams;
use blake2b_simd::PERSONALBYTES;

/// Total serialised size (padded for alignment).  Must match
/// `GPU_STATE_SIZE` in both cuda.rs and opencl.rs.
pub const GPU_STATE_SIZE: usize = 208;

/// BLAKE2b initialization vector.
const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x9c0b02313c6ef372,
    0x54ff53a5f1d36f1d,
    0x10e527fade682d10,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// Build the serialised `GpuBlake2bState` that the GPU kernel expects.
///
/// Replicates `BaseState::new(n, k, input)` from equihash-core, extracting
/// the raw chaining-value (`h`), byte counter (`t`), buffer position (`pos`),
/// and partial block buffer (`buf`).
///
/// Layout (must match the CUDA / OpenCL `GpuBlake2bState` struct):
///   h[8]:  64 bytes  (u64 LE × 8)
///   t:      8 bytes  (u64 LE)
///   pos:    4 bytes  (u32 LE)
///   buf:  128 bytes
///   ─────────────────
///   total: 204 bytes → padded to 208
pub fn build_gpu_base_state(n: u32, k: u32, input: &[u8; 81]) -> Vec<u8> {
    let hash_output = {
        let indices_per_hash = (512 / n) as usize;
        indices_per_hash * (n as usize) / 8
    };

    let mut personalization = Vec::with_capacity(PERSONALBYTES);
    personalization.extend_from_slice(b"ZcashPoW");
    personalization.extend_from_slice(&n.to_le_bytes());
    personalization.extend_from_slice(&k.to_le_bytes());

    // Build parameter block (64 bytes, matching BLAKE2b spec).
    let mut param = [0u8; 64];
    param[0] = hash_output as u8; // digest_length
    param[1] = 1; // fanout
    param[2] = 1; // depth
    param[32..32 + personalization.len()].copy_from_slice(&personalization);

    // Initial chaining value = IV XOR parameter block.
    let mut h = IV;
    for i in 0..8 {
        h[i] ^= u64::from_le_bytes(param[i * 8..(i + 1) * 8].try_into().unwrap());
    }

    // Buffer = input (81 bytes) + zero padding to 128 bytes.
    // After absorbing 81 bytes (all < 128), no compression has happened yet,
    // so t = 0, pos = 81, and the buffer holds the raw input bytes.
    let mut buf = [0u8; 128];
    buf[..81].copy_from_slice(input);

    // Serialise into the GPU state layout.
    let mut out = Vec::with_capacity(GPU_STATE_SIZE);
    for &hi in &h {
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes()); // t = 0
    out.extend_from_slice(&81u32.to_le_bytes()); // pos = 81
    out.extend_from_slice(&buf); // buf[128]
    out.resize(GPU_STATE_SIZE, 0);

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_state_size() {
        let input = [0u8; 81];
        let state = build_gpu_base_state(96, 5, &input);
        assert_eq!(state.len(), GPU_STATE_SIZE);
    }

    #[test]
    fn base_state_deterministic() {
        let input = [42u8; 81];
        let a = build_gpu_base_state(96, 5, &input);
        let b = build_gpu_base_state(96, 5, &input);
        assert_eq!(a, b);
    }

    #[test]
    fn base_state_changes_with_input() {
        let a = build_gpu_base_state(96, 5, &[0u8; 81]);
        let b = build_gpu_base_state(96, 5, &[1u8; 81]);
        assert_ne!(a, b);
    }
}
