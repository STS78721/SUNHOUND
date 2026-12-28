//! `st-sm86` — 100% pure-Rust Switch 2 NVN2 Ampere SM86 → Maxwell SM53 shader lowerer.
//!
//! Zero C++, zero `cc`, zero `unsafe`. Byte-for-byte parity with the C++20 reference
//! lowerer (`geometry_exit.h`, `program_capture.h`, `lower_to_maxwell.h`, and
//! `nvn2_lower_bridge.cpp`).

#![forbid(unsafe_code)]

pub mod ampere;

pub use ampere::{
    CONTROL_SIZE, CaptureResult, GeometryExitEnvelope, GfxStage, Instruction, LoweredProgram,
    LoweringOptions, Nvn2LowerConfig, Nvn2Lowered, ProgramCaptureState, build_code_hash,
    lower_nvn2_shader, lower_nvn2_shaders_par, lower_to_maxwell,
};
