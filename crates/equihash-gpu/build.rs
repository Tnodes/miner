//! Build script for equihash-gpu.
//!
//! When the `cuda` feature is enabled, compiles `kernels/equihash.cu` to PTX
//! using nvcc (or NVRTC at runtime as fallback). The resulting PTX blob is
//! embedded directly in the binary via `include_str!` in `src/cuda.rs`.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    // Tell Cargo to re-run if the kernel source changes.
    println!("cargo:rerun-if-changed=kernels/equihash.cu");
    println!("cargo:rerun-if-changed=kernels/equihash.cl");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        compile_cuda_ptx();
    }
}

fn compile_cuda_ptx() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernel_src = PathBuf::from("kernels/equihash.cu");
    let ptx_out = out_dir.join("equihash.ptx");

    // Target architecture: sm_70 (Volta) is the minimum for 64-bit atomics
    // and covers all modern NVIDIA GPUs (Volta → Hopper).
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_70".to_string());

    // Try nvcc first; if not found, the PTX will be compiled at runtime via
    // NVRTC (see src/cuda.rs).
    let nvcc = env::var("NVCC_PATH").unwrap_or_else(|_| "nvcc".to_string());

    let status = Command::new(&nvcc)
        .args([
            "-ptx",
            "-arch",
            &arch,
            "-O3",
            "--use_fast_math",
            "-o",
            ptx_out.to_str().unwrap(),
            kernel_src.to_str().unwrap(),
        ])
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("cargo:warning=equihash-gpu: compiled CUDA kernels to PTX ({arch})");
            // Set a cfg flag so src/cuda.rs knows the PTX is pre-compiled.
            println!("cargo:rustc-cfg=precompiled_ptx");
        }
        Ok(s) => {
            println!(
                "cargo:warning=equihash-gpu: nvcc exited with status {s}; \
                 falling back to NVRTC runtime compilation"
            );
        }
        Err(e) => {
            println!(
                "cargo:warning=equihash-gpu: could not run nvcc ({e}); \
                 falling back to NVRTC runtime compilation"
            );
        }
    }
}
