//! Shared types for the GPU solver.

/// Configuration for the GPU solver.
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Equihash `n` parameter (default: 96).
    pub n: u32,
    /// Equihash `k` parameter (default: 5).
    pub k: u32,
    /// Number of nonces to process in a single GPU batch.
    /// Larger batches increase throughput but require more GPU memory.
    /// Recommended: 256–2048 depending on GPU VRAM.
    pub batch_size: usize,
    /// GPU device index (0 = first device).
    pub device_index: usize,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            n: 96,
            k: 5,
            batch_size: 512,
            device_index: 0,
        }
    }
}

/// A valid Equihash solution found by the GPU solver.
#[derive(Debug, Clone)]
pub struct GpuSolution {
    /// The 32-byte nonce that produced this solution.
    pub nonce: [u8; 32],
    /// Compressed Equihash solution indices (canonical encoding).
    pub soln_indices: Vec<u8>,
    /// SHA256(soln_indices || input_block) — pre-computed for target check.
    pub solution_hash: [u8; 32],
}

/// Constants derived from Equihash (96, 5).
pub const HASH_LEN: usize = 12; // n / 8
pub const CBITS: usize = 16; // n / (k+1)
pub const CBYTES: usize = 2; // ceil(cbits / 8)
pub const INIT_ROWS: usize = 131072; // 2^(cbits + 1)
pub const HASH_OUT_LEN: usize = 60; // (512/n) * (n/8)
pub const MAX_INDICES: usize = 32; // 2^k
pub const SOLN_INDICES: usize = 32; // 2^k
