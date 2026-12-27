//! What the on-hardware GPU tests share.

use yamc::gpu::GpuRunResult;
use yamc::model::{Model, TransportSettings};

/// Whether this machine has a GPU the kernels can run on.
pub fn gpu_available() -> bool {
    yamc_gpu::GpuContext::new().is_ok()
}

/// Run `model` on the GPU, trying again when the driver loses the buffer
/// readback, which happens now and then and says nothing about the physics.
pub fn run_gpu_retry(
    model: &mut Model,
    settings: &TransportSettings,
) -> Result<GpuRunResult, String> {
    let mut last = String::new();
    for attempt in 0..5 {
        match yamc::gpu::run_on_gpu(model, settings) {
            Ok(r) => return Ok(r),
            Err(e) => {
                last = e.to_string();
                if !(last.contains("BufferAsync") || last.contains("buffer async")) {
                    return Err(last);
                }
                eprintln!("GPU transient error (attempt {attempt}): {last}; retrying");
            }
        }
    }
    Err(last)
}
