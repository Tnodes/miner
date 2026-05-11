//! OpenCL backend for GPU-accelerated leaf hash generation.
//!
//! Works with NVIDIA, AMD, and Intel GPUs.  Uses the `ocl` crate for
//! OpenCL 1.2+ driver access.

use ocl::{Buffer, Context, Device, Kernel, Platform, Program, Queue};

use crate::blake2b_state::{self, GPU_STATE_SIZE};
use crate::error::GpuError;
use crate::types::{INIT_ROWS, HASH_LEN};
use crate::{LeafHashBatch, SolverConfig, GpuSolver};

/// OpenCL kernel source (embedded at compile time).
const KERNEL_SRC: &str = include_str!("../kernels/equihash.cl");

/// OpenCL-accelerated Equihash leaf hash generator.
pub struct OpenClSolver {
    queue: Queue,
    program: Program,
    cfg: SolverConfig,
}

impl OpenClSolver {
    /// Initialise an OpenCL solver on the first available GPU device.
    pub fn new(cfg: SolverConfig) -> Result<Self, GpuError> {
        if cfg.n != 96 || cfg.k != 5 {
            return Err(GpuError::InvalidConfig(format!(
                "only (n=96, k=5) supported, got ({}, {})",
                cfg.n, cfg.k
            )));
        }

        let platform = Platform::default();
        let devices = Device::list_all(platform)
            .map_err(|e| GpuError::DeviceInit(format!("enumerate devices: {e}")))?;

        if devices.is_empty() {
            return Err(GpuError::DeviceInit("no OpenCL devices found".into()));
        }

        let device_idx = cfg.device_index.min(devices.len() - 1);
        let device = devices[device_idx];

        let device_name = device
            .name()
            .unwrap_or_else(|_| "unknown".to_string());
        log::info!("OpenCL solver: device={device_name}");

        let context = Context::builder()
            .platform(platform)
            .devices(device)
            .build()
            .map_err(|e| GpuError::DeviceInit(format!("context: {e}")))?;

        let queue = Queue::new(&context, device, None)
            .map_err(|e| GpuError::DeviceInit(format!("queue: {e}")))?;

        let program = Program::builder()
            .src(KERNEL_SRC)
            .devices(device)
            .build(&context)
            .map_err(|e| GpuError::KernelCompile(format!("{e}")))?;

        log::info!(
            "OpenCL solver initialized: {device_name} — batch_size={}",
            cfg.batch_size
        );

        Ok(Self {
            queue,
            program,
            cfg,
        })
    }
}

impl GpuSolver for OpenClSolver {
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

        // ── Build GPU-side BLAKE2b base state ──────────────────────────
        let base_state = blake2b_state::build_gpu_base_state(self.cfg.n, self.cfg.k, input);

        // ── Upload nonces ──────────────────────────────────────────────
        let nonce_flat: Vec<u8> = nonces.iter().flat_map(|n| n.iter().copied()).collect();

        let d_nonces = Buffer::<u8>::builder()
            .queue(self.queue.clone())
            .len(nonce_flat.len())
            .copy_host_slice(&nonce_flat)
            .build()
            .map_err(|e| GpuError::Transfer(format!("nonces: {e}")))?;

        let d_base = Buffer::<u8>::builder()
            .queue(self.queue.clone())
            .len(GPU_STATE_SIZE)
            .copy_host_slice(&base_state)
            .build()
            .map_err(|e| GpuError::Transfer(format!("base state: {e}")))?;

        let leaf_bytes = batch_size * INIT_ROWS * HASH_LEN;

        let d_leaves = Buffer::<u8>::builder()
            .queue(self.queue.clone())
            .len(leaf_bytes)
            .build()
            .map_err(|e| GpuError::Alloc(format!("leaf_hashes: {e}")))?;

        // ── Launch kernel ──────────────────────────────────────────────
        // Global size: (INIT_ROWS, batch_size), local size: (256, 1)
        let gws = [INIT_ROWS, batch_size, 1];
        let lws = [256, 1, 1];

        let kernel = Kernel::builder()
            .program(&self.program)
            .name("kernel_leaf_hashes")
            .queue(self.queue.clone())
            .global_work_size(gws)
            .local_work_size(lws)
            .arg(&d_nonces)
            .arg(&d_base)
            .arg(&d_leaves)
            .arg(batch_size as u32)
            .build()
            .map_err(|e| GpuError::Launch(format!("kernel build: {e}")))?;

        unsafe {
            kernel
                .enq()
                .map_err(|e| GpuError::Launch(format!("enqueue: {e}")))?;
        }

        self.queue
            .finish()
            .map_err(|e| GpuError::Launch(format!("finish: {e}")))?;

        // ── Read back leaf hashes ──────────────────────────────────────
        let mut data = vec![0u8; leaf_bytes];
        d_leaves
            .read(&mut data)
            .enq()
            .map_err(|e| GpuError::Transfer(format!("read leaves: {e}")))?;

        Ok(LeafHashBatch { data, batch_size })
    }

    fn max_batch_size(&self) -> usize {
        self.cfg.batch_size
    }

    fn device_name(&self) -> String {
        let devices = Device::list_all(Platform::default()).unwrap_or_default();
        let idx = self.cfg.device_index.min(devices.len().saturating_sub(1));
        devices
            .get(idx)
            .and_then(|d| d.name().ok())
            .unwrap_or_else(|| "OpenCL device".into())
    }
}
