//! Error types for the GPU solver.

use std::fmt;

/// Errors that can occur during GPU solver initialization or execution.
#[derive(Debug)]
pub enum GpuError {
    /// No GPU backend is available (neither CUDA nor OpenCL feature enabled,
    /// or no suitable device found).
    NoBackend,

    /// GPU device initialization failed.
    DeviceInit(String),

    /// Kernel compilation or loading failed.
    KernelCompile(String),

    /// GPU memory allocation failed.
    Alloc(String),

    /// Kernel launch or synchronization failed.
    Launch(String),

    /// Data transfer between host and device failed.
    Transfer(String),

    /// Invalid configuration parameter.
    InvalidConfig(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoBackend => write!(
                f,
                "no GPU backend available; compile with --features cuda or --features opencl"
            ),
            GpuError::DeviceInit(msg) => write!(f, "GPU device init failed: {msg}"),
            GpuError::KernelCompile(msg) => write!(f, "kernel compile failed: {msg}"),
            GpuError::Alloc(msg) => write!(f, "GPU alloc failed: {msg}"),
            GpuError::Launch(msg) => write!(f, "kernel launch failed: {msg}"),
            GpuError::Transfer(msg) => write!(f, "host↔device transfer failed: {msg}"),
            GpuError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}
