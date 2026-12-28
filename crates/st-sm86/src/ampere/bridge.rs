//! Exact pure-Rust port of `nvn2_lower_bridge.cpp`:
//! NVN2 control parsing, SPH 0x80 -> Maxwell 0x50 SPH conversion, synthetic 0x880
//! control block + `DKC1` root layout + optional `separate_samplers`, scheduling word
//! insertion every 3 instructions, and BRX `c1` jump table rewriting.

use crate::ampere::{
    CaptureResult, Instruction, LoweringOptions, ProgramCaptureState, lower_to_maxwell,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CONTROL_SIZE: usize = 0x880;
const C0_LAYOUT: usize = 0x860;
const MAXWELL_NOP: u64 = 0x50b0_0000_0007_0f00;
const MAXWELL_EXIT: u64 = 0xe300_0000_0007_000f;

pub const GFX_GEOMETRY_TRIANGLES: u8 = 4;
const GFX_GEOMETRY_VERSION: u32 = 1;
const GFX_GEOMETRY_PASSTHROUGH_VERSION: u32 = 2;
const NVN_GEOMETRY_CONTROL_OFFSET: usize = 0x800;

/// Runtime `GFX_STAGE_*` enum (`0=VS, 1=TCS, 2=TES, 3=GS, 4=FS, 5=CS, 6=Task, 7=Mesh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
pub enum GfxStage {
    Vs = 0,
    Tcs = 1,
    Tes = 2,
    Gs = 3,
    Fs = 4,
    Cs = 5,
    Task = 6,
    Mesh = 7,
}

impl GfxStage {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Vs),
            1 => Some(Self::Tcs),
            2 => Some(Self::Tes),
            3 => Some(Self::Gs),
            4 => Some(Self::Fs),
            5 => Some(Self::Cs),
            6 => Some(Self::Task),
            7 => Some(Self::Mesh),
            _ => None,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Vs => "vs",
            Self::Tcs => "tcs",
            Self::Tes => "tes",
            Self::Gs => "gs",
            Self::Fs => "fs",
            Self::Cs => "cs",
            Self::Task => "task",
            Self::Mesh => "mesh",
        }
    }
}

/// Configuration for `lower_nvn2_shader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nvn2LowerConfig {
    /// When true (flags bit 0), writes `control[0xb4..0xb5]` separate texture/sampler
    /// counts into `DKC1+20..21` (used by Star Fox / newer runtimes; false for YATMB v0.1.2).
    pub include_separate_samplers: bool,
    /// When true, emits native 1-instruction `REDUX` (`0x50d0`) for `st-sm86-spirv`.
    pub native_redux: bool,
}

/// Output of `lower_nvn2_shader`, matching `StLowerResult` + `ProgramRecord` byte-for-byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nvn2Lowered {
    pub control: [u8; CONTROL_SIZE],
    pub code: Vec<u8>,
    pub c1_off: u32,
    pub c1: Vec<u8>,
    pub stage: GfxStage,
    pub is_passthrough_gs: bool,
    pub geometry_input: u8,
    pub code_hash: [u8; 32],
    /// Unique `(orig_ampere_c1_word, rewritten_maxwell_c1_word)` pairs for `BRX` shaders,
    /// needed when a host runtime binds the original NVN2 Ampere `c[1]` directly (e.g. MKW).
    pub brx_remap: Vec<(u32, u32)>,
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn put_u32_le(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Computes the exact runtime SHA-256 `code_hash` matching `runtime/gfx_shader.c::build_code_hash`.
pub fn build_code_hash(
    stage: GfxStage,
    control: &[u8; CONTROL_SIZE],
    code: &[u8],
    c1: &[u8],
    geometry_input: u8,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((stage as u32).to_le_bytes());
    h.update(control);
    h.update((code.len() as u64).to_le_bytes());
    h.update(code);
    h.update((c1.len() as u32).to_le_bytes());
    h.update(c1);
    if stage == GfxStage::Gs {
        h.update(b"TKGS");
        let is_passthrough =
            &control[NVN_GEOMETRY_CONTROL_OFFSET..NVN_GEOMETRY_CONTROL_OFFSET + 8] == b"TKGSMETA";
        let ver = if is_passthrough {
            GFX_GEOMETRY_PASSTHROUGH_VERSION
        } else {
            GFX_GEOMETRY_VERSION
        };
        h.update(ver.to_le_bytes());
        h.update((geometry_input as u32).to_le_bytes());
    }
    h.finalize().into()
}

/// Lowers an NVN2 Ampere SM86 stage (`control` + `code` blob) into the synthetic `0x880`
/// Maxwell control block and Maxwell instruction stream + inline `c1` constants, matching
/// `nvn2_lower_bridge.cpp::st_nvn2_lower` 100% byte-for-byte.
pub fn lower_nvn2_shader(
    control: &[u8],
    code: &[u8],
    config: Nvn2LowerConfig,
) -> Result<Nvn2Lowered> {
    if control.len() < 0x68 || code.len() < 16 {
        bail!("input buffer too small");
    }

    let magic = read_u32_le(control, 0);
    let ver = read_u32_le(control, 4);
    if magic != 0x9876_1234 || ver != 0xC9 {
        bail!("not NVN2 control header");
    }

    let code_blob_len = code.len() as u32;
    let mut code_len = read_u32_le(control, 0x38);
    let w0 = read_u32_le(code, 0);
    if code_len > code_blob_len {
        code_len = code_blob_len;
    }

    let gfx = ((w0 & 31) == 1 || (w0 & 31) == 2) && ((w0 >> 5) & 31) == 4; // SPH v4
    let hdr = if gfx { 0x80u32 } else { 0u32 };
    if code_len <= hdr {
        bail!("code_len {code_len:#x} <= hdr {hdr:#x}");
    }

    let mut native = Vec::with_capacity(((code_len - hdr) / 16) as usize);
    let mut capture = ProgramCaptureState::new();
    let mut at = hdr as usize;
    let code_len_usize = code_len as usize;
    while at + 16 <= code_len_usize {
        let chunk: &[u8; 16] = code[at..at + 16].try_into().unwrap();
        let insn = Instruction::from_le_bytes(chunk);
        let idx = native.len() as u32;
        native.push(insn);
        let r = capture.observe(insn, idx);
        if r != CaptureResult::Continue {
            break;
        }
        at += 16;
    }

    let sph_type = (w0 >> 10) & 15;
    let ctl_stage = u16::from_le_bytes([control[0x56], control[0x57]]);
    let task_mesh_stage: u8 = if gfx && ctl_stage == 6 {
        1
    } else if gfx && ctl_stage == 7 {
        2
    } else {
        0
    };
    let is_gs = gfx && task_mesh_stage == 0 && sph_type == 4;
    let pass_gs = is_gs && (w0 & (1u32 << 24)) != 0;
    let geom = is_gs && !pass_gs;
    let tess = gfx && task_mesh_stage == 0 && (sph_type == 2 || sph_type == 3);

    let lowered = lower_to_maxwell(
        &native,
        LoweringOptions {
            geometry_stage: geom,
            support_cooperative_matrix: true,
            tessellation_stage: tess,
            task_mesh_stage,
            native_redux: config.native_redux,
            ..LoweringOptions::default()
        },
    );
    if let Some(err) = lowered.error {
        bail!("lower failed @+{:#x}: {err}", lowered.error_offset);
    }

    let mut m: Vec<u64> = Vec::with_capacity(lowered.instructions.len() + 32);
    if gfx {
        m.resize(16, 0);
        // Copy first 0x50 bytes of code (10 u64s) into m[6..16].
        for i in 0..10 {
            let off = i * 8;
            m[6 + i] = u64::from_le_bytes(code[off..off + 8].try_into().unwrap());
        }
        if sph_type == 4 {
            let relabelled = (w0 & !0x3ffu32) | 1u32 | (3u32 << 5);
            m[6] = (m[6] & 0xffff_ffff_0000_0000) | (relabelled as u64);
        }
    }
    m.push(0);
    m.push(MAXWELL_NOP);
    let mut pos: usize = 0x10;
    for i in 0..(lowered.instructions.len() + 4) {
        if pos.is_multiple_of(32) {
            m.push(0);
            pos += 8;
        }
        let mut insn = if i < lowered.instructions.len() {
            lowered.instructions[i]
        } else {
            MAXWELL_EXIT
        };
        if (insn >> 52) == 0xe24
            && ((insn >> 20) & 0xff_ffff) == 0xff_fff8
            && ((insn >> 16) & 15) == 7
        {
            insn = MAXWELL_EXIT;
        }
        m.push(insn);
        pos += 8;
    }

    let c1_at = read_u32_le(control, 0x40);
    let c1_end = read_u32_le(control, 0x44);
    let c1_off = (m.len() * 8) as u32;
    let mut brx_remap: Vec<(u32, u32)> = Vec::new();
    if c1_end > c1_at && c1_end - c1_at <= 0x10000 && c1_end <= code_blob_len {
        let word_count = ((c1_end - c1_at) / 4) as usize;
        let mut c1_words: Vec<u32> = Vec::with_capacity((word_count + 1) & !1usize);
        let c1_base = c1_at as usize;
        for w_idx in 0..word_count {
            c1_words.push(read_u32_le(code, c1_base + w_idx * 4));
        }
        let brx = native.iter().any(|insn| {
            let op = insn.bits(0, 12);
            op == 0x949 || op == 0x958
        });
        if brx {
            let offsets = &lowered.source_instruction_offsets;
            for w in &mut c1_words {
                if *w % 16 == 0 && ((*w / 16) as usize) < offsets.len() {
                    let orig = *w;
                    let i = offsets[(orig / 16) as usize];
                    let new_w = 0x50 + i * 8 + ((i + 1) / 3) * 8;
                    *w = new_w;
                    // Byte offset 0 is the shader entry point, never a valid BRX jump-table target;
                    // omit 0 from brx_remap so zero sentinel/padding words in Ampere c[1] fall through
                    // to fallback_pc instead of creating an infinite loop back to PC=16.
                    if orig > 0 && !brx_remap.contains(&(orig, new_w)) {
                        brx_remap.push((orig, new_w));
                    }
                }
            }
        }
        let padded_words = (c1_words.len() + 1) & !1usize;
        c1_words.resize(padded_words, 0);
        for pair in c1_words.chunks_exact(2) {
            let packed = (pair[0] as u64) | ((pair[1] as u64) << 32);
            m.push(packed);
        }
    }

    let len = (m.len() * 8) as u32;
    let nvn_stage: u32 = if task_mesh_stage == 1 {
        6
    } else if task_mesh_stage == 2 {
        7
    } else if !gfx {
        5
    } else if sph_type == 5 {
        1
    } else if sph_type == 4 {
        2
    } else if sph_type == 2 {
        3
    } else if sph_type == 3 {
        4
    } else {
        0
    };
    let gfx_stage = if task_mesh_stage == 1 {
        GfxStage::Task
    } else if task_mesh_stage == 2 {
        GfxStage::Mesh
    } else if !gfx {
        GfxStage::Cs
    } else if sph_type == 5 {
        GfxStage::Fs
    } else if sph_type == 4 {
        GfxStage::Gs
    } else if sph_type == 2 {
        GfxStage::Tcs
    } else if sph_type == 3 {
        GfxStage::Tes
    } else {
        GfxStage::Vs
    };

    let mut out_control = [0u8; CONTROL_SIZE];
    put_u32_le(&mut out_control, 0x700, c1_off);
    put_u32_le(&mut out_control, 0x704, len);
    put_u32_le(&mut out_control, 0x714, nvn_stage);
    if !gfx {
        out_control[0x748..0x754].copy_from_slice(&control[0x58..0x64]);
        if control.len() >= 0xb7 {
            let lay = [
                b'D',
                b'K',
                b'C',
                b'1',
                control[0xb6],
                control[0xb1],
                control[0xb2],
                control[0xb3],
            ];
            out_control[C0_LAYOUT..C0_LAYOUT + 8].copy_from_slice(&lay);
            out_control[C0_LAYOUT + 8..C0_LAYOUT + 12].copy_from_slice(&control[0x64..0x68]);
            out_control[C0_LAYOUT + 12..C0_LAYOUT + 20].copy_from_slice(&control[0xa9..0xb1]);
            if config.include_separate_samplers {
                out_control[C0_LAYOUT + 20] = control[0xb4];
                out_control[C0_LAYOUT + 21] = control[0xb5];
            }
        }
    }

    let mut code_out = Vec::with_capacity(len as usize);
    for word in &m {
        code_out.extend_from_slice(&word.to_le_bytes());
    }

    let c1_start = (c1_off as usize).min(code_out.len());
    let c1 = code_out[c1_start..].to_vec();
    let geometry_input = if gfx_stage == GfxStage::Gs {
        GFX_GEOMETRY_TRIANGLES
    } else {
        0
    };
    let code_hash = build_code_hash(gfx_stage, &out_control, &code_out, &c1, geometry_input);

    Ok(Nvn2Lowered {
        control: out_control,
        code: code_out,
        c1_off,
        c1,
        stage: gfx_stage,
        is_passthrough_gs: pass_gs,
        geometry_input,
        code_hash,
        brx_remap,
    })
}

/// Lowers a slice of raw `(control, code)` NVN2 shader pairs in parallel using `rayon`.
pub fn lower_nvn2_shaders_par<C1, C2>(
    shaders: &[(C1, C2)],
    config: Nvn2LowerConfig,
) -> Vec<Result<Nvn2Lowered>>
where
    C1: AsRef<[u8]> + Sync,
    C2: AsRef<[u8]> + Sync,
{
    use rayon::prelude::*;
    shaders
        .par_iter()
        .map(|(ctl, code)| lower_nvn2_shader(ctl.as_ref(), code.as_ref(), config))
        .collect()
}
