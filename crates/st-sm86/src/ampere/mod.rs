//! Ampere SM86 → Maxwell SM53 shader lowering and NVN2 control/code bridge.

pub mod bridge;
pub mod capture;
pub mod geometry_exit;
pub mod lower;
mod lower_alu;
mod lower_ctrl;
mod lower_mem;
mod lower_tex;
pub mod prefix;

pub use bridge::{
    CONTROL_SIZE, GFX_GEOMETRY_TRIANGLES, GfxStage, Nvn2LowerConfig, Nvn2Lowered, build_code_hash,
    lower_nvn2_shader, lower_nvn2_shaders_par,
};
pub use capture::{CaptureResult, ProgramCaptureState};
pub use geometry_exit::{
    GEOMETRY_EXIT_SETUP_INSTRUCTIONS, GeometryExit, GeometryExitEnvelope, analyze_geometry_exit,
};
pub use lower::lower_to_maxwell;
pub use prefix::{
    ClipExportRegion, constant_accepted_clip_prefix, frustum_export_region,
    passthrough_frustum_exports, single_invocation_root_input, static_atexit_target,
};

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// A single 128-bit Ampere SM86 instruction word (`[u32; 4]`, little-endian).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instruction {
    pub words: [u32; 4],
}

impl Instruction {
    /// Decodes a 128-bit instruction from 16 little-endian bytes.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; 16]) -> Self {
        Self {
            words: [
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
                u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            ],
        }
    }

    /// Encodes a 128-bit instruction into 16 little-endian bytes.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.words[0].to_le_bytes());
        out[4..8].copy_from_slice(&self.words[1].to_le_bytes());
        out[8..12].copy_from_slice(&self.words[2].to_le_bytes());
        out[12..16].copy_from_slice(&self.words[3].to_le_bytes());
        out
    }

    /// Extracts `count` bits starting at bit `offset` across the 128-bit instruction.
    #[inline]
    pub fn bits(&self, offset: u32, count: u32) -> u32 {
        let word_idx = (offset / 32) as usize;
        let mut val = self.words[word_idx] as u64;
        if word_idx + 1 < 4 {
            val |= (self.words[word_idx + 1] as u64) << 32;
        }
        let mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        ((val >> (offset % 32)) & mask) as u32
    }
}

/// Options controlling Ampere SM86 → Maxwell SM53 instruction lowering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoweringOptions {
    pub code_address: u64,
    pub single_invocation_geometry: bool,
    pub allow_rasterizer_clip: bool,
    pub geometry_stage: bool,
    pub support_cooperative_matrix: bool,
    /// Tessellation control or evaluation stage: per-vertex inputs are read through
    /// ISBERD-mapped vertex handles the same way geometry stages read them.
    pub tessellation_stage: bool,
    /// Task (`1`) or Mesh (`2`) shader stage: lowers `ISBERD` (0x923) and `ISBEWR` (0x927)
    /// to tagged Maxwell `ALD`/`AST` instructions for `SPV_EXT_mesh_shader` emission.
    pub task_mesh_stage: u8,
    /// When true, lowers Ampere `REDUX` (0x3c4) to a single synthetic Maxwell opcode (`0x50d0`)
    /// consumed directly by `st-sm86-spirv` as Vulkan `OpGroupNonUniform*` (20x smaller SPIR-V & 32x faster).
    pub native_redux: bool,
}

/// Result of lowering a captured Ampere SM86 instruction stream to Maxwell SM53.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoweredProgram {
    pub instructions: Vec<u64>,
    pub source_instruction_offsets: Vec<u32>,
    pub source_size: u32,
    pub required_texture_buffer: u32,
    /// The constant buffer the surface stores read their descriptors from, when it
    /// differs from the textures' one.
    pub required_surface_buffer: u32,
    pub error_offset: u32,
    pub error: Option<&'static str>,
    pub requires_rasterizer_clip: bool,
}

impl LoweredProgram {
    pub fn new() -> Self {
        Self {
            required_texture_buffer: u32::MAX,
            required_surface_buffer: u32::MAX,
            ..Self::default()
        }
    }

    #[inline]
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }
}

/// Checks whether a lowering group is disabled via `EDEN_NATIVE_LOWER_DISABLE=<g1>[,<g2>...]`.
/// Groups: `cube3d_lod`, `array2d_bias`, `tex_bindless`.
#[inline]
pub fn lower_group_disabled(group: &str) -> bool {
    static DISABLE_LIST: OnceLock<String> = OnceLock::new();
    let list = DISABLE_LIST.get_or_init(|| std::env::var("EDEN_NATIVE_LOWER_DISABLE").unwrap_or_default());
    if list.is_empty() {
        return false;
    }
    list.split(',').any(|item| item == group)
}
