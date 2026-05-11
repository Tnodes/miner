//! CUDA backend for GPU-accelerated leaf hash generation.
//!
//! Uses `cudarc` for safe CUDA driver API access.  The BLAKE2b leaf hash
//! kernel is either loaded from a pre-compiled PTX blob (built by `build.rs`)
//! or compiled at runtime via NVRTC.

use std::sync::Arc;

use cudarc::driver::*;
use cudarc::nvrtc::compile_ptx;

use crate::blake2b_state::{self, GPU_STATE_SIZE};
use crate::error::GpuError;
use crate::types::{HASH_LEN, INIT_ROWS};
use crate::{GpuSolver, LeafHashBatch, SolverConfig};

/// Kernel entry point names (must match `extern "C"` names in equihash.cu).
const KERNEL_LEAF_HASHES: &str = "kernel_leaf_hashes";
const _KERNEL_WAGNER_ROUND: &str = "kernel_wagner_round";
const _KERNEL_CHECK_SOLUTIONS: &str = "kernel_check_solutions";
const PTX_MODULE: &str = "equihash";

/// CUDA-accelerated Equihash leaf hash generator.
pub struct CudaSolver {
    dev: Arc<CudaDevice>,
    cfg: SolverConfig,
}

impl CudaSolver {
    /// Initialise a CUDA solver on device `cfg.device_index`.
    pub fn new(cfg: SolverConfig) -> Result<Self, GpuError> {
        if cfg.n != 96 || cfg.k != 5 {
            return Err(GpuError::InvalidConfig(format!(
                "only (n=96, k=5) supported, got ({}, {})",
                cfg.n, cfg.k
            )));
        }

        let dev =
            CudaDevice::new(cfg.device_index).map_err(|e| GpuError::DeviceInit(format!("{e}")))?;

        // Load PTX.  Prefer pre-compiled blob from build.rs; fall back to
        // NVRTC runtime compilation from the .cu source.
        #[cfg(precompiled_ptx)]
        let ptx = {
            let ptx_src = include_str!(concat!(env!("OUT_DIR"), "/equihash.ptx"));
            Ptx::from_src(ptx_src)
        };
        #[cfg(not(precompiled_ptx))]
        let ptx = {
            compile_ptx(include_str!("../kernels/equihash.cu"))
                .map_err(|e| GpuError::KernelCompile(format!("NVRTC: {e}")))?
        };

        dev.load_ptx(
            ptx,
            PTX_MODULE,
            &[
                KERNEL_LEAF_HASHES,
                KERNEL_WAGNER_ROUND,
                KERNEL_CHECK_SOLUTIONS,
            ],
        )
        .map_err(|e| GpuError::KernelCompile(format!("{e}")))?;

        log::info!(
            "CUDA solver initialized: {} — batch_size={}",
            dev.name().unwrap_or_default(),
            cfg.batch_size
        );

        Ok(Self { dev, cfg })
    }
}

impl GpuSolver for CudaSolver {
    fn generate_leaves(
        &mut self,
        nonces: &[[u8; 32]],
        input: &[u8; 81],
    ) -> Result<LeafHashBatch, GpuError> {
        let batch_size = nonces.len();
        if batch_size == 0 {
            return Ok(LeafHashBatch {
                data: Vec::new(),
                batch_size: 0,
            });
        }
        if batch_size > self.cfg.batch_size {
            return Err(GpuError::InvalidConfig(format!(
                "batch_size {} exceeds configured max {}",
                batch_size, self.cfg.batch_size
            )));
        }

        let dev = &self.dev;

        // ── Build GPU-side BLAKE2b base state ──────────────────────────
        // Mirrors `BaseState::new(n, k, input)` from equihash-core.
        // We initialise the state on the CPU and upload it as a blob.
        let base_state = blake2b_state::build_gpu_base_state(self.cfg.n, self.cfg.k, input);
        let d_base = dev
            .htod_copy(base_state)
            .map_err(|e| GpuError::Transfer(format!("base state: {e}")))?;

        // ── Upload nonces ──────────────────────────────────────────────
        let nonce_flat: Vec<u8> = nonces.iter().flat_map(|n| n.iter().copied()).collect();
        let d_nonces = dev
            .htod_copy(nonce_flat)
            .map_err(|e| GpuError::Transfer(format!("nonces: {e}")))?;

        // ── Allocate output buffer ─────────────────────────────────────
        let leaf_bytes = batch_size * INIT_ROWS * HASH_LEN;
        let mut d_leaves = dev
            .alloc_zeros::<u8>(leaf_bytes)
            .map_err(|e| GpuError::Alloc(format!("leaf_hashes: {e}")))?;

        // ── Launch kernel ──────────────────────────────────────────────
        let kernel = dev
            .get_func(PTX_MODULE, KERNEL_LEAF_HASHES)
            .ok_or_else(|| GpuError::Launch("kernel_leaf_hashes not found".into()))?;

        // Grid: (ceil(INIT_ROWS / 256), batch_size, 1)
        let block_x: u32 = 256;
        let grid_x: u32 = ((INIT_ROWS as u32) + block_x - 1) / block_x;
        let grid_y: u32 = batch_size as u32;

        let launch_cfg = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            kernel
                .launch(
                    launch_cfg,
                    (&d_nonces, &d_base, &mut d_leaves, batch_size as u32),
                )
                .map_err(|e| GpuError::Launch(format!("{e}")))?;
        }

        dev.synchronize()
            .map_err(|e| GpuError::Launch(format!("sync: {e}")))?;

        // ── Read back leaf hashes ──────────────────────────────────────
        let data = dev
            .dtoh_sync_copy(&d_leaves)
            .map_err(|e| GpuError::Transfer(format!("read leaves: {e}")))?;

        Ok(LeafHashBatch { data, batch_size })
    }

    fn max_batch_size(&self) -> usize {
        self.cfg.batch_size
    }

    fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA device".into())
    }
}
