//! Generates `packages/yamc/python/yamc/_core.pyi` from the PyO3 bindings' embedded type
//! metadata (registered by the `#[gen_stub_*]` macros). Run with:
//!
//!   cargo run --bin stub_gen --features "stub-gen,mesh,cad,gpu"
//!
//! Links libpython, as any plain cargo build of the bindings does (only a
//! maturin build leaves it out). The `stub-gen` feature gate keeps it out of
//! normal builds.

fn main() -> pyo3_stub_gen::Result<()> {
    let stub = yamc_python::gen_stub_info()?;
    stub.generate()?;
    Ok(())
}
